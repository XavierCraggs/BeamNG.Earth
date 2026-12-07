//! Australian houses' near detail (buildings.py, earthfast 702): one call per house where the Python walked the wall
//! quads with numpy a few at a time. The arithmetic is the Python's, in its order (numpy's elementwise products and
//! sums, dnp.hypot = libm hypot, math.hypot = py_hypot, min / max as Python's builtins, _hash01 = blake2b of the repr).
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::dm::Dm;
use crate::{blake2b_8, py_hypot};

pub(crate) type P2 = [f64; 2];
pub(crate) type P3 = [f64; 3];
pub(crate) type Mesh<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>);

/// Python's min(a, b) / max(a, b) of two floats: the first unless the second is smaller / larger.
#[inline]
pub(crate) fn pmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
#[inline]
pub(crate) fn pmax(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// sorted((a, b)) of two floats.
#[inline]
fn sorted2(a: f64, b: f64) -> (f64, f64) {
    if b < a { (b, a) } else { (a, b) }
}

/// The repr of an ASCII str without quotes or backslashes in it (Python's single-quoted form).
#[inline]
fn srepr(s: &str) -> String {
    format!("'{s}'")
}

/// buildings._hash01(a, tag) for a value whose repr is a_repr and a str tag: blake2b of "(a_repr, 'tag')" / 2^64.
#[inline]
pub(crate) fn h2(a_repr: &str, tag: &str) -> f64 {
    blake2b_8(format!("({a_repr}, '{tag}')").as_bytes()) as f64 / 18446744073709551616.0
}

/// Quads in emission order: 12 position numbers, 8 uv numbers and the material slot of each.
#[derive(Default)]
pub(crate) struct Quads {
    pub p: Vec<f64>,
    pub uv: Vec<f64>,
    pub mid: Vec<i64>,
}

impl Quads {
    pub fn put(&mut self, q: &[P3; 4], uv: &[P2; 4], mat: i64) {
        for v in q {
            self.p.extend_from_slice(v);
        }
        for v in uv {
            self.uv.extend_from_slice(v);
        }
        self.mid.push(mat);
    }

    /// buildings._oquad: the quad facing hint (its corners and uvs reversed when they wind the other way).
    pub fn oquad(&mut self, q: [P3; 4], uv: [P2; 4], hint: P3, mat: i64) {
        let u = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
        let v = [q[3][0] - q[1][0], q[3][1] - q[1][1], q[3][2] - q[1][2]];
        if facing(u, v, hint) < 0.0 {
            self.put(&[q[3], q[2], q[1], q[0]], &[uv[3], uv[2], uv[1], uv[0]], mat);
        } else {
            self.put(&q, &uv, mat);
        }
    }

    /// buildings._oquads: as oquad, numpy's cross of the diagonals summed against the hint in its order.
    pub fn oquads_np(&mut self, q: [P3; 4], uv: [P2; 4], hint: P3, mat: i64) {
        let a = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
        let b = [q[3][0] - q[1][0], q[3][1] - q[1][1], q[3][2] - q[1][2]];
        let cr = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        if (cr[0] * hint[0] + cr[1] * hint[1]) + cr[2] * hint[2] < 0.0 {
            self.put(&[q[3], q[2], q[1], q[0]], &[uv[3], uv[2], uv[1], uv[0]], mat);
        } else {
            self.put(&q, &uv, mat);
        }
    }

    pub fn len(&self) -> usize {
        self.mid.len()
    }

    /// (P (q, 12), UV (q, 8), mid (q,)): the kernels' wall-quad layout (building_walls_np's).
    pub fn out12(self, py: Python<'_>) -> Mesh<'_> {
        let q = self.mid.len();
        (Array2::from_shape_vec((q, 12), self.p).unwrap().into_pyarray(py),
         Array2::from_shape_vec((q, 8), self.uv).unwrap().into_pyarray(py), self.mid.into_pyarray(py))
    }
}

/// buildings._facing: cross(u, v) . hint, the products summed in its order.
#[inline]
pub(crate) fn facing(u: P3, v: P3, h: P3) -> f64 {
    ((u[1] * v[2] - u[2] * v[1]) * h[0] + (u[2] * v[0] - u[0] * v[2]) * h[1]) + (u[0] * v[1] - u[1] * v[0]) * h[2]
}

// ------------------------------------------------------------------------------------------------- walls

/// One wall quad: its corners and uvs.
#[derive(Clone, Copy)]
struct WQ {
    p: [P3; 4],
    uv: [P2; 4],
    mid: i64,
}

fn wall_quads(p: &PyReadonlyArray2<'_, f64>, uv: &PyReadonlyArray2<'_, f64>, mid: &PyReadonlyArray1<'_, i64>)
              -> PyResult<Vec<WQ>> {
    let (p, uv, mid) = (p.as_array(), uv.as_array(), mid.as_array());
    let n = mid.len();
    if p.nrows() != n || uv.nrows() != n || p.ncols() != 12 || uv.ncols() != 8 {
        return Err(pyo3::exceptions::PyValueError::new_err("au_walls: P (n, 12), UV (n, 8), mid (n,)"));
    }
    Ok((0..n).map(|k| WQ {
        p: std::array::from_fn(|i| [p[[k, 3 * i]], p[[k, 3 * i + 1]], p[[k, 3 * i + 2]]]),
        uv: std::array::from_fn(|i| [uv[[k, 2 * i]], uv[[k, 2 * i + 1]]]),
        mid: mid[k],
    }).collect())
}

/// The first index of the best of 4 values (best(x, y): x beats y), as _au_garage_cut's _first.
#[inline]
fn first4(v: [f64; 4], best: impl Fn(f64, f64) -> bool) -> usize {
    let mut j = 0;
    for i in 1..4 {
        if best(v[i], v[j]) {
            j = i;
        }
    }
    j
}

/// numpy's max / min over 4 values (NaN-free here): a sequential reduce.
#[inline]
fn npmax4(v: [f64; 4]) -> f64 {
    v[1..].iter().fold(v[0], |a, &b| if b > a { b } else { a })
}
#[inline]
fn npmin4(v: [f64; 4]) -> f64 {
    v[1..].iter().fold(v[0], |a, &b| if b < a { b } else { a })
}

struct Garage {
    p0: P2,
    p1: P2,
    out: P2,
    zt: Option<f64>,
}

/// buildings._au_garage_cut (see there). Returns whether a quad was opened (Spec.qld["gdoor"]["open"]).
#[allow(clippy::too_many_arguments)]
fn garage_cut(q: Vec<WQ>, g: &Garage, bays: f64, k: &[f64], emit: &mut Quads, slot: i64) -> (Vec<WQ>, bool) {
    let (out_m, side_m, plane_m, door_h, clear_m, uvm) = (k[0], k[1], k[2], k[3], k[4], k[5]);
    let out = g.out;
    let p0 = [g.p0[0] - out[0] * out_m, g.p0[1] - out[1] * out_m];
    let p1 = [g.p1[0] - out[0] * out_m, g.p1[1] - out[1] * out_m];
    let w = py_hypot(p1[0] - p0[0], p1[1] - p0[1]);
    if w < 1.0 {
        return (q, false);
    }
    let dvec = [(p1[0] - p0[0]) / w, (p1[1] - p0[1]) / w];
    let (g_lo, g_hi) = (-side_m, w + side_m);
    let n = q.len();
    let mut sd = vec![[0.0; 4]; n];
    let mut od = vec![[0.0; 4]; n];
    let mut on = vec![false; n];
    for (j, x) in q.iter().enumerate() {
        for i in 0..4 {
            let r = [x.p[i][0] - p0[0], x.p[i][1] - p0[1]];
            sd[j][i] = r[0] * dvec[0] + r[1] * dvec[1];
            od[j][i] = r[0] * out[0] + r[1] * out[1];
        }
        on[j] = npmax4(od[j].map(f64::abs)) < plane_m && npmax4(sd[j]) > g_lo && npmin4(sd[j]) < g_hi;
    }
    let zt_ = match g.zt {
        Some(z) => z,
        None => q.iter().flat_map(|x| x.p.iter().map(|v| v[2])).fold(f64::INFINITY, |a, b| if b < a { b } else { a })
            + door_h,
    };
    if !on.iter().any(|&b| b) {
        return (q, false);
    }
    let nrm = [out[0], out[1], 0.0];
    let (px, py, dx_, dy_, ox, oy) = (p0[0], p0[1], dvec[0], dvec[1], out[0], out[1]);
    let odm: Vec<f64> = od.iter().map(|o| (((o[0] + o[1]) + o[2]) + o[3]) / 4.0).collect();
    let z: Vec<[f64; 4]> = q.iter().map(|x| x.p.map(|v| v[2])).collect();
    // piece(): quad k's part between along-wall a..b and heights za..zb, its uvs interpolated
    let piece = |kq: usize, a: f64, b: f64, za: f64, zb: f64| -> ([P3; 4], [P2; 4], (f64, f64)) {
        let (s_, z_, uv_) = (sd[kq], z[kq], q[kq].uv);
        let i0 = first4(std::array::from_fn(|i| s_[i] + z_[i] * 1e-6), |x, y| x < y);
        let i1 = first4(std::array::from_fn(|i| s_[i] - z_[i] * 1e-6), |x, y| x > y);
        let mx = z_[1..].iter().fold(z_[0], |a, &b| pmax(a, b));
        let mn = z_[1..].iter().fold(z_[0], |a, &b| pmin(a, b));
        let (ka, kb) = (s_[i1] - s_[i0], mx - mn);
        let su = if ka.abs() > 1e-9 { (uv_[i1][0] - uv_[i0][0]) / ka } else { 0.0 };
        let top = first4(z_, |x, y| x > y);
        let bot = first4(z_, |x, y| x < y);
        let sv = if kb > 1e-9 { (uv_[top][1] - uv_[bot][1]) / kb } else { 0.0 };
        let o_ = odm[kq];
        let corners = [(a, za), (b, za), (b, zb), (a, zb)];
        let mut op: [P3; 4] = std::array::from_fn(|i| {
            let (ss, zz) = corners[i];
            [px + dx_ * ss + ox * o_, py + dy_ * ss + oy * o_, zz]
        });
        let mut ou: [P2; 4] = std::array::from_fn(|i| {
            let (ss, zz) = corners[i];
            [uv_[i0][0] + su * (ss - s_[i0]), uv_[bot][1] + sv * (zz - z_[bot])]
        });
        let qp = &q[kq].p;
        let cross = |a: P3, b: P3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let sub = |a: P3, b: P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let n_old = cross(sub(qp[1], qp[0]), sub(qp[2], qp[0]));
        let n_new = cross(sub(op[1], op[0]), sub(op[2], op[0]));
        if n_old[0] * n_new[0] + n_old[1] * n_new[1] + n_old[2] * n_new[2] < 0.0 {
            op.reverse();
            ou.reverse();
        }
        (op, ou, (su, uv_[i0][0] - su * s_[i0]))
    };
    let mut keep: Vec<WQ> = Vec::with_capacity(n + 8);
    let mut opened = false;
    for kq in 0..n {
        if !on[kq] {
            keep.push(q[kq]);
            continue;
        }
        let (a, b) = (npmin4(sd[kq]), npmax4(sd[kq]));
        let (za, zb) = (npmin4(z[kq]), npmax4(z[kq]));
        let zc = pmin(zb, zt_ + clear_m);
        let m = q[kq].mid;
        if m == 2 && za < zt_ + clear_m {
            continue;       // (a laid-over window over the door: none)
        }
        if zc <= za + 0.05 {
            keep.push(q[kq]);
            continue;
        }
        let (mut c0, mut c1) = (pmax(a, g_lo), pmin(b, g_hi));
        if bays > 0.0 && m == 0 {
            let (_, _, (su, u0)) = piece(kq, a, b, za, zb);
            if su.abs() > 1e-9 {
                let (ua, ub) = sorted2(u0 + su * c0, u0 + su * c1);
                let (ua, ub) = ((ua * bays).floor() / bays, (ub * bays).ceil() / bays);
                let (ca, cb) = sorted2((ua - u0) / su, (ub - u0) / su);
                c0 = pmax(a, ca);
                c1 = pmin(b, cb);
            }
        }
        let mut parts = vec![(a, c0, za, zb), (c1, b, za, zb)];
        if zb > zc + 0.05 {
            parts.push((c0, c1, zc, zb));
        }
        for (pa, pb, qa, qb) in parts {
            if pb - pa > 0.02 {
                let (pp, uu, _) = piece(kq, pa, pb, qa, qb);
                keep.push(WQ { p: pp, uv: uu, mid: m });
            }
        }
        for (pa, pb, qa, qb) in [(c0, pmax(c0, 0.0), za, zc), (pmin(c1, w), c1, za, zc),
                                 (pmax(c0, 0.0), pmin(c1, w), pmax(za, zt_), zc)] {
            if pb - pa > 0.01 && qb - qa > 0.01 {
                let (pp, _, _) = piece(kq, pa, pb, qa, qb);
                emit.oquad(pp, [[pa / uvm, qa / uvm], [pb / uvm, qa / uvm], [pb / uvm, qb / uvm], [pa / uvm, qb / uvm]],
                           nrm, slot);
            }
        }
        opened = true;
    }
    (keep, opened)
}

/// buildings._au_party_cut: the quads on a party wall (segments party) redrawn plain (slot), the laid-over windows
/// there dropped; returns the rest.
fn party_cut(q: Vec<WQ>, party: &[(P2, P2)], tol: f64, uvm: f64, emit: &mut Quads, slot: i64) -> Vec<WQ> {
    let n = q.len();
    let mut on = vec![false; n];
    let mut dirs = vec![[0.0; 2]; n];
    for &(p, r) in party {
        let l = (r[0] - p[0]).dhypot(r[1] - p[1]);
        if l < 0.5 {
            continue;
        }
        let d = [(r[0] - p[0]) / l, (r[1] - p[1]) / l];
        for (j, x) in q.iter().enumerate() {
            let mut sd = [0.0; 4];
            let mut od = [0.0; 4];
            for i in 0..4 {
                let rel = [x.p[i][0] - p[0], x.p[i][1] - p[1]];
                sd[i] = rel[0] * d[0] + rel[1] * d[1];
                od[i] = rel[0] * -d[1] + rel[1] * d[0];
            }
            let hit = npmax4(od.map(f64::abs)) < tol && npmin4(sd) > -tol && npmax4(sd) < l + tol;
            if hit && !on[j] {
                dirs[j] = d;
            }
            on[j] |= hit;
        }
    }
    if !on.iter().any(|&b| b) {
        return q;
    }
    for j in 0..n {
        if on[j] && q[j].mid != 2 {
            let d = dirs[j];
            let x = &q[j];
            let uv: [P2; 4] = std::array::from_fn(|i| [(x.p[i][0] * d[0] + x.p[i][1] * d[1]) / uvm, x.p[i][2] / uvm]);
            emit.put(&x.p, &uv, slot);
        }
    }
    q.into_iter().zip(on).filter(|(_, o)| !o).map(|(x, _)| x).collect()
}

/// The window groups of a room kind: (sashes, sash width, height, sill).
type Kind = (i64, f64, f64, f64);
const LIVING: usize = 0;
const BED: usize = 1;
const WET: usize = 2;
const SLIDER: usize = 3;

/// buildings._au_room_plan: the window groups along a wall of role (0 front, 1 rear, 2 side), l m long, on floor
/// (seed_s: the str f"{seed}|{i}").
fn room_plan(role: usize, l: f64, floor: i64, seed_s: &str) -> Vec<usize> {
    let rname = ["front", "rear", "side"][role];
    let sr = srepr(seed_s);
    let h = |k: i64| h2(&sr, &format!("au room {rname} {floor} {k}"));
    let mut out = Vec::new();
    match role {
        0 => {
            out.push(if floor == 0 { LIVING } else { BED });
            if l >= 6.0 {
                out.push(BED);
            }
            if l >= 11.0 && h(0) < 0.6 {
                out.push(BED);
            }
        }
        1 => {
            out.push(if floor == 0 { SLIDER } else { BED });
            if l >= 7.0 {
                out.push(if h(0) < 0.5 { BED } else { WET });
            }
            if l >= 11.0 {
                out.push(WET);
            }
        }
        _ => {
            if l >= 4.0 && h(0) < 0.85 {
                out.push(WET);
            }
            if l >= 9.0 && h(1) < 0.55 {
                out.push(BED);
            }
            if l >= 14.0 && h(2) < 0.5 {
                out.push(WET);
            }
        }
    }
    out
}

struct Rooms<'a> {
    ring: Vec<P2>,
    z_eave: f64,
    floor_h: f64,
    floors: i64,
    front: Option<usize>,
    door: Option<(usize, f64)>,
    gdoor: Option<[f64; 4]>,
    party: &'a [(P2, P2)],
    seed_repr: &'a str,
    seed_str: &'a str,
    kinds: [Kind; 4],
    cells: &'a [P2],
    win_v: (f64, f64),
    k: &'a [f64],       // (party tol, corner m, gap m, door m, window out m)
    lite: bool,
}

/// buildings._au_room_windows: the window groups laid on each wall, floor by floor (white: slot).
fn room_windows(r: &Rooms, emit: &mut Quads, slot: i64) {
    let ring = &r.ring;
    let n = ring.len();
    if n < 3 {
        return;
    }
    let (tol, corner_m, gap_m, door_m, win_out) = (r.k[0], r.k[1], r.k[2], r.k[3], r.k[4]);
    let fh = r.floor_h;
    let nf = r.floors.max(1);
    let z_g = r.z_eave - nf as f64 * fh;
    let e: Vec<[f64; 7]> = (0..n).map(|i| {
        let ([ax, ay], [bx, by]) = (ring[i], ring[(i + 1) % n]);
        let l = py_hypot(bx - ax, by - ay);
        let (dx, dy) = if l > 1e-9 { ((bx - ax) / l, (by - ay) / l) } else { (1.0, 0.0) };
        [ax, ay, dx, dy, l, dy, -dx]
    }).collect();
    let front = r.front.filter(|&f| f < n).or_else(|| r.door.filter(|d| d.0 < n).map(|d| d.0));
    let door = r.door.filter(|d| d.0 < n);
    let (v0, v1) = r.win_v;
    for (i, &[ax, ay, dx, dy, l, ox, oy]) in e.iter().enumerate() {
        if l < 1.5 {
            continue;
        }
        let (mx, my) = (ax + dx * l / 2.0, ay + dy * l / 2.0);
        let mut on_party = false;
        for &([px, py], [rx, ry]) in r.party {
            let (ex, ey) = (rx - px, ry - py);
            let l2 = ex * ex + ey * ey;
            let t = if l2 > 1e-12 { pmin(pmax(((mx - px) * ex + (my - py) * ey) / l2, 0.0), 1.0) } else { 0.0 };
            if py_hypot(px + ex * t - mx, py + ey * t - my) < tol {
                on_party = true;
                break;
            }
        }
        if on_party {
            continue;
        }
        let role = if Some(i) == front {
            0
        } else if front.is_some_and(|f| ox * e[f][5] + oy * e[f][6] < -0.7) {
            1
        } else {
            2
        };
        let mut gspan: Option<(f64, f64)> = None;
        if let Some(g) = r.gdoor {
            let g0 = (g[0] - ax) * dx + (g[1] - ay) * dy;
            let g1 = (g[2] - ax) * dx + (g[3] - ay) * dy;
            let o0 = (g[0] - ax) * ox + (g[1] - ay) * oy;
            let o1 = (g[2] - ax) * ox + (g[3] - ay) * oy;
            if o0.abs() < 0.6 && o1.abs() < 0.6 && pmax(g0, g1) > 0.0 && pmin(g0, g1) < l {
                gspan = Some((pmin(g0, g1) - 0.3, pmax(g0, g1) + 0.3));
            }
        }
        let seed_i = format!("{}|{i}", r.seed_str);
        for f in 0..nf {
            let kinds = room_plan(role, l, f, &seed_i);
            if kinds.is_empty() {
                continue;
            }
            let mut blocked: Vec<(f64, f64)> = Vec::new();
            if f == 0 {
                if let Some((de, da)) = door {
                    if de == i {
                        blocked.push((da - door_m, da + door_m));
                    }
                }
                if let Some(gs) = gspan {
                    blocked.push(gs);
                }
            }
            let mut free = vec![(corner_m, l - corner_m)];
            for (b0, b1) in blocked {
                free = free.iter().flat_map(|&(f0, f1)| [(f0, pmin(f1, b0)), (pmax(f0, b1), f1)])
                    .filter(|x| x.1 - x.0 > 0.3).collect();
            }
            let zf = z_g + f as f64 * fh;
            for (j, &kd) in kinds.iter().enumerate() {
                let (ns, sw, sh, sill) = r.kinds[kd];
                let w = ns as f64 * sw;
                if free.is_empty() {
                    break;
                }
                let mut fi = 0;
                for x in 1..free.len() {
                    if free[x].1 - free[x].0 > free[fi].1 - free[fi].0 {
                        fi = x;
                    }
                }
                let (f0, f1) = free[fi];
                if f1 - f0 < w {
                    continue;
                }
                let s0 = f0 + (f1 - f0 - w) * (0.2 + 0.6 * h2(r.seed_repr, &format!("au room at {i} {f} {j}")));
                let rep: Vec<(f64, f64)> = [(f0, s0 - gap_m), (s0 + w + gap_m, f1)].into_iter()
                    .filter(|x| x.1 - x.0 > 0.3).collect();
                free.splice(fi..fi + 1, rep);
                if r.lite && kd == WET {
                    continue;
                }
                let zb = zf + sill;
                let zt = pmin(zb + sh, zf + fh - 0.25);
                if zt - zb < 0.4 {
                    continue;
                }
                let c = r.cells[(h2(r.seed_repr, &format!("au room lit {i} {f} {j}")) * r.cells.len() as f64) as usize];
                let (bx0, by0) = (ax + ox * win_out, ay + oy * win_out);
                let nt = if r.lite { 1 } else { ns };
                for t in 0..nt {
                    let (sa, sb) = if r.lite { (s0, s0 + w) } else { (s0 + t as f64 * sw, s0 + (t + 1) as f64 * sw) };
                    let (px, py, rx, ry) = (bx0 + dx * sa, by0 + dy * sa, bx0 + dx * sb, by0 + dy * sb);
                    emit.oquads_np([[px, py, zb], [rx, ry, zb], [rx, ry, zt], [px, py, zt]],
                                   [[c[0], v0], [c[1], v0], [c[1], v1], [c[0], v1]], [ox, oy, 0.0], slot);
                }
            }
        }
    }
}

/// buildings._walls' Australian passes on building_walls_np's quads (P (n, 12), UV (n, 8), mid (n,)), in its order:
/// the front garage's cut (gdoor: (p0x, p0y, p1x, p1y, outx, outy, zt or NaN), None without one), the party walls
/// made blind (party: (k, 4) segments, empty for none), the windows by room (rooms: on or off; sheet: the window
/// sheet's quads, slot 0, redrawn plain). The quads drawn on the way are returned first, each of slot 0 (the plain
/// look) or 1 (white: the windows), then what is left of the kernel's quads for the caller to draw, and whether the
/// garage's opening was cut. ring (k, 2): the walls' ring; spec: (z_eave, floor_h, floors, front or -1, door edge or
/// -1, door along, bays, lite); seed: (repr(seed), str(seed)); kinds (4, 4): living, bed, wet, slider (sashes, width,
/// height, sill); cells (c, 2) the night cells' u range; win_v (v0, v1); k: (garage out, side, plane, door height,
/// clear, plain uv m, party tol, corner m, gap m, door m, window out m).
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn au_walls<'py>(py: Python<'py>, p: PyReadonlyArray2<'py, f64>, uv: PyReadonlyArray2<'py, f64>,
                     mid: PyReadonlyArray1<'py, i64>, ring: PyReadonlyArray2<'py, f64>,
                     spec: (f64, f64, i64, i64, i64, f64, f64, bool), seed: (String, String),
                     gdoor: Option<(f64, f64, f64, f64, f64, f64, f64)>, party: PyReadonlyArray2<'py, f64>,
                     rooms: bool, sheet: bool, kinds: PyReadonlyArray2<'py, f64>, cells: PyReadonlyArray2<'py, f64>,
                     win_v: (f64, f64), k: Vec<f64>)
                     -> PyResult<(Mesh<'py>, Mesh<'py>, bool)> {
    if k.len() != 11 {
        return Err(pyo3::exceptions::PyValueError::new_err("au_walls: k has 11 numbers"));
    }
    let mut q = wall_quads(&p, &uv, &mid)?;
    let (z_eave, floor_h, floors, front, door_e, door_a, bays, lite) = spec;
    let mut emit = Quads::default();
    let mut opened = false;
    if let Some((a, b, c, d, ox, oy, zt)) = gdoor {
        if !q.is_empty() {
            let g = Garage { p0: [a, b], p1: [c, d], out: [ox, oy], zt: if zt.is_nan() { None } else { Some(zt) } };
            let (q2, o) = garage_cut(q, &g, bays, &k[..6], &mut emit, 0);
            q = q2;
            opened = o;
        }
    }
    let pa = party.as_array();
    let segs: Vec<(P2, P2)> = (0..pa.nrows()).map(|i| ([pa[[i, 0]], pa[[i, 1]]], [pa[[i, 2]], pa[[i, 3]]])).collect();
    if !segs.is_empty() && !q.is_empty() {
        q = party_cut(q, &segs, k[6], k[5], &mut emit, 0);
    }
    if rooms && !q.is_empty() {
        let uvm = k[5];
        if sheet {
            for x in q.iter().filter(|x| x.mid == 0) {
                let e = [x.p[1][0] - x.p[0][0], x.p[1][1] - x.p[0][1]];
                let el = e[0].dhypot(e[1]);
                let d = if el > 1e-6 { [e[0] / el, e[1] / el] } else { [1.0, 0.0] };
                let uvq: [P2; 4] = std::array::from_fn(|i| [(x.p[i][0] * d[0] + x.p[i][1] * d[1]) / uvm, x.p[i][2] / uvm]);
                emit.put(&x.p, &uvq, 0);
            }
        }
        let ra = ring.as_array();
        let ka = kinds.as_array();
        let ca = cells.as_array();
        let cells_v: Vec<P2> = (0..ca.nrows()).map(|i| [ca[[i, 0]], ca[[i, 1]]]).collect();
        let r = Rooms {
            ring: (0..ra.nrows()).map(|i| [ra[[i, 0]], ra[[i, 1]]]).collect(),
            z_eave, floor_h, floors,
            front: if front >= 0 { Some(front as usize) } else { None },
            door: if door_e >= 0 { Some((door_e as usize, door_a)) } else { None },
            gdoor: gdoor.map(|g| [g.0, g.1, g.2, g.3]),
            party: &segs,
            seed_repr: &seed.0,
            seed_str: &seed.1,
            kinds: std::array::from_fn(|i| (ka[[i, 0]] as i64, ka[[i, 1]], ka[[i, 2]], ka[[i, 3]])),
            cells: &cells_v,
            win_v,
            k: &k[6..],
            lite,
        };
        room_windows(&r, &mut emit, 1);
        q.retain(|x| !((sheet && x.mid == 0) || x.mid == 2));
    }
    let mut rest = Quads::default();
    for x in &q {
        rest.put(&x.p, &x.uv, x.mid);
    }
    let _ = emit.len();
    Ok((emit.out12(py), rest.out12(py), opened))
}

// ------------------------------------------------------------------------------------------------- roofs

/// buildings._ring_simplify: the ring without the vertices standing less than tol off the line through their
/// neighbours, at least 4 left and the area within 4 %.
fn ring_simplify(r0: &[P2], tol: f64) -> Vec<P2> {
    let mut r = r0.to_vec();
    let a0 = crate::bldmesh::area2(&r).abs();
    while r.len() > 4 {
        let n = r.len();
        let mut best = 0usize;
        let mut bv = f64::NAN;
        for i in 0..n {
            let (p, q) = (r[(i + n - 1) % n], r[(i + 1) % n]);
            let e = [q[0] - p[0], q[1] - p[1]];
            let l = e[0].dhypot(e[1]);
            let l = if l >= 1e-9 || l.is_nan() { l } else { 1e-9 };
            let off = (e[0] * (r[i][1] - p[1]) - e[1] * (r[i][0] - p[0])).abs() / l;
            if i == 0 || off < bv {
                best = i;
                bv = off;
            }
        }
        if bv >= tol {
            break;
        }
        let mut r2 = r.clone();
        r2.remove(best);
        if (crate::bldmesh::area2(&r2).abs() - a0).abs() > 0.04 * a0 {
            break;
        }
        r = r2;
    }
    r
}

/// buildings.offset_ring: each edge i pushed out by dist[i], the corners where the pushed lines meet; None where an edge
/// turns over, a mitre runs far out or the area does not grow.
pub(crate) fn offset_ring(r: &[P2], dist: &[f64]) -> Option<Vec<P2>> {
    let n = r.len();
    if n < 3 {
        return None;
    }
    let e: Vec<P2> = (0..n).map(|i| [r[(i + 1) % n][0] - r[i][0], r[(i + 1) % n][1] - r[i][1]]).collect();
    let l: Vec<f64> = e.iter().map(|v| v[0].dhypot(v[1])).collect();
    if l.iter().any(|&x| x < 1e-6) {
        return None;
    }
    let u: Vec<P2> = (0..n).map(|i| [e[i][0] / l[i], e[i][1] / l[i]]).collect();
    let nn: Vec<P2> = u.iter().map(|v| [v[1], -v[0]]).collect();
    let dmax = dist.iter().copied().fold(f64::NAN, |a, b| if a.is_nan() || b > a { b } else { a });
    let lim = 4.0 * pmax(dmax, 0.05);
    let mut out = vec![[0.0; 2]; n];
    for i in 0..n {
        let j = (i + n - 1) % n;
        let p1 = [r[j][0] + nn[j][0] * dist[j], r[j][1] + nn[j][1] * dist[j]];
        let d1 = u[j];
        let p2 = [r[i][0] + nn[i][0] * dist[i], r[i][1] + nn[i][1] * dist[i]];
        let d2 = u[i];
        let den = d1[0] * d2[1] - d1[1] * d2[0];
        if den.abs() < 1e-9 {
            out[i] = p2;
            continue;
        }
        let w = [p2[0] - p1[0], p2[1] - p1[1]];
        let t = (w[0] * d2[1] - w[1] * d2[0]) / den;
        out[i] = [p1[0] + d1[0] * t, p1[1] + d1[1] * t];
        if (out[i][0] - r[i][0]).dhypot(out[i][1] - r[i][1]) > lim {
            return None;
        }
    }
    for i in 0..n {
        let e2 = [out[(i + 1) % n][0] - out[i][0], out[(i + 1) % n][1] - out[i][1]];
        if e2[0] * e[i][0] + e2[1] * e[i][1] <= 0.0 {
            return None;
        }
    }
    if crate::bldmesh::area2(&out) < crate::bldmesh::area2(r) - 1e-9 {
        return None;
    }
    Some(out)
}

/// The two lowest corners of a gable triangle (argsort(z, stable)[:2]).
fn lowest2(t: &[P3; 3]) -> (usize, usize) {
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| t[a][2].partial_cmp(&t[b][2]).unwrap_or(std::cmp::Ordering::Equal));
    (idx[0], idx[1])
}

/// buildings._gable_edges: the edges of ring whose both ends a gable triangle stands on.
fn gable_edges(r: &[P2], gab: &[P3]) -> Vec<usize> {
    let n = r.len();
    let mut out: Vec<usize> = Vec::new();
    for t in 0..gab.len() / 3 {
        let tt: [P3; 3] = [gab[3 * t], gab[3 * t + 1], gab[3 * t + 2]];
        let (i0, i1) = lowest2(&tt);
        let lo = [[tt[i0][0], tt[i0][1]], [tt[i1][0], tt[i1][1]]];
        for i in 0..n {
            let (a, b) = (r[i], r[(i + 1) % n]);
            let ab = [b[0] - a[0], b[1] - a[1]];
            let l2 = ab[0] * ab[0] + ab[1] * ab[1];
            if l2 < 1e-9 {
                continue;
            }
            let ok = lo.iter().all(|p| {
                let s = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2;
                (-1e-3..=1.0 + 1e-3).contains(&s)
                    && (a[0] + ab[0] * s - p[0]).dhypot(a[1] + ab[1] * s - p[1]) <= 0.02
            });
            if ok {
                if !out.contains(&i) {
                    out.push(i);
                }
                break;
            }
        }
    }
    out
}

fn flat3(v: &[f64]) -> Vec<P3> {
    v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

fn arr2<'py>(py: Python<'py>, v: Vec<f64>, cols: usize) -> Bound<'py, PyArray2<f64>> {
    let n = v.len() / cols;
    Array2::from_shape_vec((n, cols), v).unwrap().into_pyarray(py)
}

fn ring_arr<'py>(py: Python<'py>, r: &[P2]) -> Bound<'py, PyArray2<f64>> {
    arr2(py, r.iter().flat_map(|p| [p[0], p[1]]).collect(), 2)
}

/// The roof an Australian house's skeleton roof drew (buildings._AuRoof's fields and what to draw).
type SkelOut<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>,
                     Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>,
                     Bound<'py, PyArray1<f64>>, f64, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>,
                     Bound<'py, PyArray2<f64>>);

/// buildings._au_skel_roof (see there) without the drawing: ring (n, 2) simplified (jog m), counter-clockwise, its
/// straight-skeleton roof at slope k from z_eave (cap: its rise at most, 0 none; gabled), the eave ring (each edge out
/// by ex, a gable's 0) and the roof again from it (dropped ex * k); lite: no eave ring. The gable triangles proud of
/// their wall by 2 cm, with uvs (guv m per repeat; 0: the plain cell). The roof's uvs: skeleton_roof_uv at uv_m, or at 1
/// divided by own (u m, v m) (_skel_uv). Returns
/// None when the skeleton failed, else (gable P (3g, 3), gable UV (3g, 2), roof P (3m, 3), roof UV (3m, 2), ring,
/// eave ring, dist (n,), ze, grad (m, 2), the gable triangles as the skeleton gave them (3g, 3), the gutter's ring:
/// the eave ring out by gutter_m on the edges with an overhang, or the eave ring).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn au_skel_roof<'py>(py: Python<'py>, ring: PyReadonlyArray2<'py, f64>, k: f64, z_eave: f64, cap: f64, gabled: bool,
                         ex: f64, jog: f64, lite: bool, guv: f64, uv_m: f64, own: Option<(f64, f64)>, gutter_m: f64)
                         -> Option<SkelOut<'py>> {
    let ra = ring.as_array();
    let r0: Vec<P2> = (0..ra.nrows()).map(|i| [ra[[i, 0]], ra[[i, 1]]]).collect();
    let mut r = ring_simplify(&r0, jog);
    if crate::bldmesh::area2(&r) < 0.0 {
        r.reverse();
    }
    let tp = |v: &[P2]| -> Vec<(f64, f64)> { v.iter().map(|p| (p[0], p[1])).collect() };
    let mut dist = vec![ex; r.len()];
    let (mut tri, mut grad, mut gab) = crate::roofs::skeleton_roof_core(tp(&r), Vec::new(), k, z_eave, cap, gabled);
    if grad.is_empty() {
        return None;
    }
    let mut eave: Option<Vec<P2>> = None;
    let mut ze = z_eave;
    if !lite {
        if gabled {
            for i in gable_edges(&r, &flat3(&gab)) {
                dist[i] = 0.0;
            }
        }
        eave = offset_ring(&r, &dist);
        if let Some(ev) = &eave {
            let drop = ex * k;
            let (t2, g2, b2) = crate::roofs::skeleton_roof_core(tp(ev), Vec::new(), k, z_eave - drop,
                                                               if cap != 0.0 { cap + drop } else { 0.0 }, gabled);
            if !g2.is_empty() && b2.len() == gab.len() {
                tri = t2;
                grad = g2;
                gab = b2;
                ze = z_eave - drop;
            } else {
                eave = None;
            }
        }
    }
    let eave = match eave {
        Some(e) => e,
        None => {
            dist = vec![0.0; r.len()];
            r.clone()
        }
    };
    // the gutter's ring (_au_ring_eaves): the eave ring pushed out gutter_m on the overhanging edges
    let gd: Vec<f64> = dist.iter().map(|&d| if d > 0.0 { gutter_m } else { 0.0 }).collect();
    let gut = offset_ring(&eave, &gd).unwrap_or_else(|| eave.clone());
    // the gables, proud of the wall under them
    let n = r.len();
    let rm = {
        let mut s = [0.0; 2];
        for p in &r {
            s[0] += p[0];
            s[1] += p[1];
        }
        [s[0] / n as f64, s[1] / n as f64]
    };
    let mut gp: Vec<f64> = Vec::new();
    let mut gu: Vec<f64> = Vec::new();
    let g3 = flat3(&gab);
    for t in 0..g3.len() / 3 {
        let mut tt: [P3; 3] = [g3[3 * t], g3[3 * t + 1], g3[3 * t + 2]];
        let (l0, l1) = lowest2(&tt);
        let base = [tt[l1][0] - tt[l0][0], tt[l1][1] - tt[l0][1]];
        let bl = pmax(base[0].dhypot(base[1]), 1e-9);
        let bd = [base[0] / bl, base[1] / bl];
        let mut nrm = [bd[1], -bd[0]];
        let tm = [((tt[0][0] + tt[1][0]) + tt[2][0]) / 3.0, ((tt[0][1] + tt[1][1]) + tt[2][1]) / 3.0];
        if (tm[0] - rm[0]) * nrm[0] + (tm[1] - rm[1]) * nrm[1] < 0.0 {
            nrm = [-nrm[0], -nrm[1]];
        }
        for q in tt.iter_mut() {
            q[0] += nrm[0] * 0.02;
            q[1] += nrm[1] * 0.02;
        }
        let mut uv: [P2; 3] = if guv > 0.0 {
            std::array::from_fn(|i| [(tt[i][0] * bd[0] + tt[i][1] * bd[1]) / guv, tt[i][2] / guv])
        } else {
            [[0.0, 0.995], [0.02, 0.995], [0.01, 0.999]]
        };
        let u = [tt[1][0] - tt[0][0], tt[1][1] - tt[0][1], tt[1][2] - tt[0][2]];
        let v = [tt[2][0] - tt[0][0], tt[2][1] - tt[0][1], tt[2][2] - tt[0][2]];
        if facing(u, v, [nrm[0], nrm[1], 0.0]) < 0.0 {
            tt.reverse();
            uv.reverse();
        }
        for i in 0..3 {
            gp.extend_from_slice(&tt[i]);
            gu.extend_from_slice(&uv[i]);
        }
    }
    let m = grad.len() / 2;
    tri.truncate(9 * m);
    let txy: Vec<[f64; 2]> = tri.chunks_exact(3).map(|c| [c[0], c[1]]).collect();
    let gxy: Vec<[f64; 2]> = grad.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let mut ruv = crate::roofs::skeleton_uv_core(&txy, &gxy, if own.is_some() { 1.0 } else { uv_m });
    if let Some((ou, ov)) = own {
        for c in ruv.chunks_exact_mut(2) {
            c[0] /= ou;
            c[1] /= ov;
        }
    }
    Some((arr2(py, gp, 3), arr2(py, gu, 2), arr2(py, tri, 3), arr2(py, ruv, 2), ring_arr(py, &r), ring_arr(py, &eave),
          dist.into_pyarray(py), ze, arr2(py, grad, 2), arr2(py, gab, 3), ring_arr(py, &gut)))
}

// ------------------------------------------------------------------------------------------------- terraces

use crate::bldmesh::{mat_of, BldMesh, Mat};

const FLAT_UV: [P2; 4] = [[0.002, 0.995], [0.012, 0.995], [0.012, 0.999], [0.002, 0.999]];
const FIRE_OVER: f64 = 0.3;
const FIRE_HALF: f64 = 0.12;
const TER_VER: f64 = 1.8;
const TER_HEAD: f64 = 2.5;
const TER_FRIEZE: f64 = 0.4;
const TER_RAIL: f64 = 1.0;
const LACE_REPEAT: f64 = 1.2;
const PORCH_SLAB: f64 = 0.12;
const FASCIA_H: f64 = 0.2;

#[inline]
fn ad2(a: P2, b: P2) -> P2 { [a[0] + b[0], a[1] + b[1]] }
#[inline]
fn sc2(a: P2, s: f64) -> P2 { [a[0] * s, a[1] * s] }
#[inline]
fn at(a: P2, z: f64) -> P3 { [a[0], a[1], z] }

/// buildings._oquad into the mesh: the quad facing hint (_facing's order).
fn oquad_m(m: &mut BldMesh, q: [P3; 4], hint: P3, uv: [P2; 4], mat: Mat) {
    let u = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
    let v = [q[3][0] - q[1][0], q[3][1] - q[1][1], q[3][2] - q[1][2]];
    if facing(u, v, hint) < 0.0 {
        m.put_quad([q[3], q[2], q[1], q[0]], [uv[3], uv[2], uv[1], uv[0]], mat);
    } else {
        m.put_quad(q, uv, mat);
    }
}

/// buildings._oquads into the mesh: numpy's cross of the diagonals summed against the hint.
fn oquad_np_m(m: &mut BldMesh, q: [P3; 4], uv: [P2; 4], hint: P3, mat: Mat) {
    let a = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
    let b = [q[3][0] - q[1][0], q[3][1] - q[1][1], q[3][2] - q[1][2]];
    let cr = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    if (cr[0] * hint[0] + cr[1] * hint[1]) + cr[2] * hint[2] < 0.0 {
        m.put_quad([q[3], q[2], q[1], q[0]], [uv[3], uv[2], uv[1], uv[0]], mat);
    } else {
        m.put_quad(q, uv, mat);
    }
}

/// buildings._au_lace: a lace panel p0 -> p1 between z0 and z1, texture rows v0..v1.
#[allow(clippy::too_many_arguments)]
fn lace_m(m: &mut BldMesh, p0: P2, p1: P2, z0: f64, z1: f64, v0: f64, v1: f64, n: P2, mat: Mat) {
    let u1 = (p1[0] - p0[0]).dhypot(p1[1] - p0[1]) / LACE_REPEAT;
    oquad_m(m, [at(p0, z0), at(p1, z0), at(p1, z1), at(p0, z1)], [n[0], n[1], 0.0],
            [[0.0, v1], [u1, v1], [u1, v0], [0.0, v0]], mat);
}

/// buildings._au_porch_roof: a verandah's Colorbond skillion from the wall (z_wall) down to the posts (z_front),
/// lined white under, white fascia round its open sides.
#[allow(clippy::too_many_arguments)]
fn porch_roof_m(m: &mut BldMesh, c: P2, d: P2, out: P2, w: f64, dd: f64, z_front: f64, z_wall: f64, ru: f64,
                rv: f64, roof: Mat, white: Mat) {
    let (hw, dp) = (w / 2.0 + 0.15, dd + 0.2);
    let th = PORCH_SLAB;
    let r = (z_wall - z_front) / dp;
    let f = (1.0 + r * r).sqrt();
    let p = |t: f64, s: f64| ad2(ad2(c, sc2(d, t)), sc2(out, s));
    let (w0, w1, f1, f0) = (p(-hw, 0.0), p(hw, 0.0), p(hw, dp), p(-hw, dp));
    let dz = z_wall - z_front;
    let up = [out[0] * dz / dp, out[1] * dz / dp, 1.0];
    let vv = dp * f / rv;
    oquad_m(m, [at(w0, z_wall + th), at(w1, z_wall + th), at(f1, z_front + th), at(f0, z_front + th)], up,
            [[-hw / ru, vv], [hw / ru, vv], [hw / ru, 0.0], [-hw / ru, 0.0]], roof);
    oquad_m(m, [at(w0, z_wall), at(w1, z_wall), at(f1, z_front), at(f0, z_front)], [-up[0], -up[1], -up[2]], FLAT_UV,
            white);
    for (a, b, za, zb, n) in [(f0, f1, z_front, z_front, out), (w0, f0, z_wall, z_front, [-d[0], -d[1]]),
                              (w1, f1, z_wall, z_front, d)] {
        oquad_m(m, [at(a, za - 0.04), at(b, zb - 0.04), at(b, zb + th + 0.02), at(a, za + th + 0.02)],
                [n[0], n[1], 0.0], FLAT_UV, white);
    }
}

/// buildings._au_on_party: whether pt lies within tol of one of the party walls (rows px, py, qx, qy).
fn on_party(party: &[[f64; 4]], pt: P2, tol: f64) -> bool {
    party.iter().any(|s| {
        let (p, d) = ([s[0], s[1]], [s[2] - s[0], s[3] - s[1]]);
        let l2 = d[0] * d[0] + d[1] * d[1];
        let t = if l2 > 1e-12 {
            pmin(pmax(((pt[0] - p[0]) * d[0] + (pt[1] - p[1]) * d[1]) / l2, 0.0), 1.0)
        } else {
            0.0
        };
        (p[0] + d[0] * t - pt[0]).dhypot(p[1] + d[1] * t - pt[1]) < tol
    })
}

fn segs4(a: &PyReadonlyArray2<'_, f64>) -> Vec<[f64; 4]> {
    a.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect()
}

/// buildings._au_on_party for Python callers (doors()).
#[pyfunction]
pub fn au_on_party(party: PyReadonlyArray2<'_, f64>, x: f64, y: f64, tol: f64) -> bool {
    on_party(&segs4(&party), [x, y], tol)
}

/// buildings._au_porch_roof for the porch / verandah callers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn au_porch_roof(m: &Bound<'_, BldMesh>, c: (f64, f64), d: (f64, f64), out: (f64, f64), w: f64, dd: f64,
                     z_front: f64, z_wall: f64, ru: f64, rv: f64, roof: &Bound<'_, PyAny>, white: &Bound<'_, PyAny>)
                     -> PyResult<()> {
    let (roof, white) = (mat_of(roof)?, mat_of(white)?);
    porch_roof_m(&mut m.borrow_mut(), [c.0, c.1], [d.0, d.1], [out.0, out.1], w, dd, z_front, z_wall, ru, rv, roof,
                 white);
    Ok(())
}

/// buildings._au_terrace: a Victorian terrace's fire walls (fire: the party walls that get one, None when its roof
/// is not one box gable across), front parapet, verandah (and balcony) and palisade fence.
/// mats: (wall, white, lace, verandah floor, verandah roof); k: uvm, c0x, c0y, rl c x/y, rl v x/y, rl ze, hw2, tn, zr,
/// z_eave, height, floor_h, parapet (0: none), g_front, tan(porch pitch), roof u/v m per repeat, party tolerance,
/// the palisade's plinth and whole height;
/// front: (ax, ay, dx, dy, L, outx, outy) of the front wall or None; fence: (sf, its ground) or None.
#[pyfunction]
#[pyo3(signature = (m, mats, k, two, party, fire=None, front=None, fence=None))]
#[allow(clippy::too_many_arguments)]
pub fn au_terrace(m: &Bound<'_, BldMesh>, mats: &Bound<'_, PyAny>, k: Vec<f64>, two: bool,
                  party: PyReadonlyArray2<'_, f64>, fire: Option<PyReadonlyArray2<'_, f64>>,
                  front: Option<Vec<f64>>, fence: Option<(f64, f64)>) -> PyResult<()> {
    let tok = |i: usize| -> PyResult<Mat> { mat_of(&mats.get_item(i)?) };
    let (wall, white, lace, conc, roof) = (tok(0)?, tok(1)?, tok(2)?, tok(3)?, tok(4)?);
    if k.len() != 22 {
        return Err(pyo3::exceptions::PyValueError::new_err("au_terrace: k takes 22 numbers"));
    }
    let uvm = k[0];
    let c0 = [k[1], k[2]];
    let (rc, rv_) = ([k[3], k[4]], [k[5], k[6]]);
    let (ze, hw2, tn, zr) = (k[7], k[8], k[9], k[10]);
    let (z_eave, height, floor_h, parapet, g_front, tanp, ru, rv) =
        (k[11], k[12], k[13], k[14], k[15], k[16], k[17], k[18]);
    let mut mm = m.borrow_mut();
    let m = &mut *mm;
    if let Some(fire) = fire {
        let mut wq: Vec<([P3; 4], [P2; 4], P3)> = Vec::new();
        let mut cq: Vec<[P3; 4]> = Vec::new();
        for s in segs4(&fire) {
            let (p, qq) = ([s[0], s[1]], [s[2], s[3]]);
            let l = (qq[0] - p[0]).dhypot(qq[1] - p[1]);
            if l < 1.5 {
                continue;
            }
            let d = [(qq[0] - p[0]) / l, (qq[1] - p[1]) / l];
            let mut n = [-d[1], d[0]];
            if (c0[0] - p[0]) * n[0] + (c0[1] - p[1]) * n[1] < 0.0 {
                n = [-n[0], -n[1]];
            }
            let tp = (p[0] - rc[0]) * rv_[0] + (p[1] - rc[1]) * rv_[1];
            let tq = (qq[0] - rc[0]) * rv_[0] + (qq[1] - rc[1]) * rv_[1];
            let mut ss = vec![0.0, l];
            if tp * tq < 0.0 {
                ss.insert(1, l * tp / (tp - tq));
            }
            let top = |s_: f64| {
                let t_ = tp + (tq - tp) * s_ / l;
                pmin(pmax(ze + (hw2 - t_.abs()) * tn, ze), zr) + FIRE_OVER
            };
            let zb = ze - 0.25;
            let tops: Vec<f64> = ss.iter().map(|&s_| top(s_)).collect();
            let nh = [FIRE_HALF * n[0], FIRE_HALF * n[1]];
            for (o_, hint) in [(0.0, [-n[0], -n[1]]), (FIRE_HALF, n)] {
                for j in 0..ss.len() - 1 {
                    let a_ = ad2(ad2(p, sc2(d, ss[j])), sc2(n, o_));
                    let b_ = ad2(ad2(p, sc2(d, ss[j + 1])), sc2(n, o_));
                    wq.push(([at(a_, zb), at(b_, zb), at(b_, tops[j + 1]), at(a_, tops[j])],
                             [[ss[j] / uvm, zb / uvm], [ss[j + 1] / uvm, zb / uvm],
                              [ss[j + 1] / uvm, tops[j + 1] / uvm], [ss[j] / uvm, tops[j] / uvm]],
                             [hint[0], hint[1], 0.0]));
                }
            }
            for j in 0..ss.len() - 1 {
                let a_ = ad2(p, sc2(d, ss[j]));
                let b_ = ad2(p, sc2(d, ss[j + 1]));
                cq.push([at(a_, tops[j]), at(b_, tops[j + 1]), [b_[0] + nh[0], b_[1] + nh[1], tops[j + 1]],
                         [a_[0] + nh[0], a_[1] + nh[1], tops[j]]]);
            }
            for (s_, z_, hint) in [(0.0, tops[0], [-d[0], -d[1]]), (l, tops[tops.len() - 1], d)] {
                let a_ = ad2(p, sc2(d, s_));
                let b_ = ad2(a_, nh);
                wq.push(([at(a_, zb), at(b_, zb), at(b_, z_), at(a_, z_)], FLAT_UV, [hint[0], hint[1], 0.0]));
            }
        }
        for (q, uv, h) in wq {
            oquad_np_m(m, q, uv, h, wall);
        }
        for q in cq {
            oquad_np_m(m, q, FLAT_UV, [0.0, 0.0, 1.0], white);
        }
    }
    let Some(fr) = front else { return Ok(()) };
    let (a, d, l, out) = ([fr[0], fr[1]], [fr[2], fr[3]], fr[4], [fr[5], fr[6]]);
    if l < 3.0 {
        return Ok(());
    }
    let c = ad2(a, sc2(d, l / 2.0));
    let fl = z_eave - height;
    if parapet != 0.0 {
        let z1 = z_eave + parapet;
        m.put_box_tiled(ad2(c, sc2(out, 0.02)), d, l / 2.0, 0.12, ze - 0.3, z1, wall, uvm);
        m.put_box(ad2(c, sc2(out, 0.06)), d, l / 2.0, 0.2, z1 - 0.12, z1, white);
        m.put_box(ad2(c, sc2(out, 0.04)), d, l / 2.0, 0.16, z1 - 0.42, z1 - 0.3, white);
    }
    let dv = TER_VER;
    let party = segs4(&party);
    let tol = k[19];
    let ends = [on_party(&party, a, tol), on_party(&party, ad2(a, sc2(d, l)), tol)];
    let z_up = fl + floor_h;
    let head = if two { z_up - 0.25 } else { fl + TER_HEAD };
    let gmin = pmin(g_front, fl);
    m.put_box_tiled(ad2(c, sc2(out, dv / 2.0)), d, l / 2.0, dv / 2.0, gmin - 0.3, fl + 0.02, conc, 1.0);
    let z_soff = ze - FASCIA_H - 0.05;
    let ae = ad2(a, sc2(d, l));
    let top;
    if two {
        m.put_box(ad2(c, sc2(out, dv / 2.0)), d, l / 2.0, dv / 2.0, head, z_up, white);
        lace_m(m, ad2(a, sc2(out, dv - 0.05)), ad2(ae, sc2(out, dv - 0.05)), head - TER_FRIEZE, head, 0.5, 1.0, out,
               lace);
        lace_m(m, ad2(a, sc2(out, dv - 0.08)), ad2(ae, sc2(out, dv - 0.08)), z_up, z_up + TER_RAIL, 0.0, 0.5, out,
               lace);
        m.put_box(ad2(c, sc2(out, dv - 0.08)), d, l / 2.0, 0.05, z_up + TER_RAIL, z_up + TER_RAIL + 0.06, white);
        top = z_up + 2.3;
    } else {
        top = head;
    }
    let z_wall = pmax(pmin(z_soff, top + 1.2), top + dv * tanp);
    porch_roof_m(m, c, d, out, l - 0.3, dv - 0.2, top, z_wall, ru, rv, roof, white);
    m.put_box(ad2(c, sc2(out, dv - 0.1)), d, l / 2.0, 0.06, top - 0.18, top, white);
    lace_m(m, ad2(a, sc2(out, dv - 0.05)), ad2(ae, sc2(out, dv - 0.05)), top - 0.18 - TER_FRIEZE, top - 0.18, 0.5,
           1.0, out, lace);
    for (kk, s_) in [(0usize, 0.0), (1, l)] {
        let sg = if kk == 0 { 1.0 } else { -1.0 };
        if ends[kk] {
            m.put_box_tiled(ad2(ad2(a, sc2(d, s_ + sg * FIRE_HALF / 2.0)), sc2(out, dv / 2.0)), out, dv / 2.0 + 0.05,
                            FIRE_HALF / 2.0, gmin - 0.3, top + 0.15, wall, uvm);
        } else {
            let pc = ad2(ad2(a, sc2(d, s_ + sg * 0.12)), sc2(out, dv - 0.12));
            m.put_box(pc, d, 0.05, 0.05, fl, top, white);
            if two {
                m.put_box(pc, d, 0.05, 0.05, z_up, top, white);
            }
        }
    }
    if let Some((sf, gz)) = fence {
        let (p0, psum) = (k[20], k[21]);
        m.put_box_tiled(ad2(c, sc2(out, sf)), d, l / 2.0, 0.15, gz - 0.3, gz + p0, wall, uvm);
        lace_m(m, ad2(a, sc2(out, sf)), ad2(ae, sc2(out, sf)), gz + p0, gz + psum, 0.04, 0.46, out, lace);
    }
    Ok(())
}

/// buildings._qld_eaves: soffit, fascia, gutters on a box roof's eaves (and rake boards up a gable's slopes), the
/// downpipes. mats: (fascia, gutter, soffit); k: hl, hw, hl2, hw2, ze, tn, and _Roofline._cuv (c, u, v);
/// pipes: (s, side, x, y, ground) of each downpipe.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn au_qld_eaves(m: &Bound<'_, BldMesh>, mats: &Bound<'_, PyAny>, k: [f64; 12], gabled: bool,
                    pipes: Vec<(f64, f64, f64, f64, f64)>) -> PyResult<()> {
    const GUTTER: f64 = 0.12;
    const PIPE_W: f64 = 0.09;
    let tok = |i: usize| -> PyResult<Mat> { mat_of(&mats.get_item(i)?) };
    let (fascia, gutter, soffit) = (tok(0)?, tok(1)?, tok(2)?);
    let [hl, hw, hl2, hw2, ze, tn, c0, c1, u0, u1, v0, v1] = k;
    let at3 = |s: f64, t: f64, z: f64| -> P3 { [c0 + u0 * s + v0 * t, c1 + u1 * s + v1 * t, z] };
    let mut mm = m.borrow_mut();
    let m = &mut *mm;
    let zf = ze - FASCIA_H + 0.02;
    let o = [[-hl2, -hw2], [hl2, -hw2], [hl2, hw2], [-hl2, hw2]];
    let ii = [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]];
    let nn = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    let (down, up) = ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
    let edges: &[usize] = if gabled { &[0, 2] } else { &[0, 1, 2, 3] };
    for &i in edges {
        let j = (i + 1) % 4;
        let (i0, i1) = if gabled { ([o[i][0], ii[i][1]], [o[j][0], ii[j][1]]) } else { (ii[i], ii[j]) };
        let a = |p: P2, z: f64| at3(p[0], p[1], z);
        oquad_m(m, [a(o[i], zf), a(i0, zf), a(i1, zf), a(o[j], zf)], down, FLAT_UV, soffit);
        let nrm = [u0 * nn[i][0] + v0 * nn[i][1], u1 * nn[i][0] + v1 * nn[i][1], 0.0];
        oquad_m(m, [a(o[i], zf), a(o[j], zf), a(o[j], ze + 0.02), a(o[i], ze + 0.02)], nrm, FLAT_UV, fascia);
        let n2 = [nn[i][0] * GUTTER, nn[i][1] * GUTTER];
        let (q0, q1) = ([o[i][0] + n2[0], o[i][1] + n2[1]], [o[j][0] + n2[0], o[j][1] + n2[1]]);
        let (z0, z1) = (ze - GUTTER, ze);
        oquad_m(m, [a(q0, z0), a(q1, z0), a(q1, z1), a(q0, z1)], nrm, FLAT_UV, gutter);
        oquad_m(m, [a(o[i], z1), a(q0, z1), a(q1, z1), a(o[j], z1)], up, FLAT_UV, gutter);
        oquad_m(m, [a(o[i], z0), a(q0, z0), a(q1, z0), a(o[j], z0)], down, FLAT_UV, gutter);
    }
    if gabled {
        for sg in [1.0, -1.0] {
            for (t0, t1) in [(-hw2, 0.0), (0.0, hw2)] {
                let (zt0, zt1) = (ze + (hw2 - f64::abs(t0)) * tn + 0.02, ze + (hw2 - f64::abs(t1)) * tn + 0.02);
                let x = sg * hl2;
                oquad_m(m, [at3(x, t0, zt0 - FASCIA_H), at3(x, t1, zt1 - FASCIA_H), at3(x, t1, zt1), at3(x, t0, zt0)],
                        [u0 * sg, u1 * sg, 0.0], FLAT_UV, fascia);
            }
        }
    }
    for (s, sig, px, py, g) in pipes {
        let (hx, z0) = (PIPE_W / 2.0, g - 0.05);
        let kk: Vec<P2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter()
            .map(|&(sx, sy): &(f64, f64)| [(px + u0 * sx * hx) + -u1 * sy * hx, (py + u1 * sx * hx) + u0 * sy * hx])
            .collect();
        for i in 0..4 {
            let (a, b) = (kk[i], kk[(i + 1) % 4]);
            m.put_quad([at(a, z0), at(b, z0), at(b, zf), at(a, zf)], FLAT_UV, gutter);
        }
        let (ta, tb) = (sig * hw, sig * (hw2 + 0.05));
        let zs = zf - PIPE_W;
        oquad_m(m, [at3(s - hx, ta, zs), at3(s + hx, ta, zs), at3(s + hx, tb, zs), at3(s - hx, tb, zs)], down, FLAT_UV,
                gutter);
        for sx in [-1.0, 1.0] {
            let x = s + sx * PIPE_W / 2.0;
            oquad_m(m, [at3(x, ta, zs), at3(x, tb, zs), at3(x, tb, zf), at3(x, ta, zf)], [u0 * sx, u1 * sx, 0.0],
                    FLAT_UV, gutter);
        }
    }
    Ok(())
}

/// buildings._seg_gaps: the least distance from each segment P[i]-Q[i] to the drive's centreline a-b, sampled at
/// nine points along the segment (numpy's arithmetic, elementwise).
#[pyfunction]
pub fn au_seg_gaps<'py>(py: Python<'py>, p: PyReadonlyArray2<'py, f64>, q: PyReadonlyArray2<'py, f64>, a: (f64, f64),
                        b: (f64, f64)) -> Bound<'py, PyArray1<f64>> {
    let (p, q) = (p.as_array(), q.as_array());
    let ab = [b.0 - a.0, b.1 - a.1];
    let l2 = pmax(ab[0] * ab[0] + ab[1] * ab[1], 1e-12);
    let out: Vec<f64> = (0..p.nrows()).map(|i| {
        let (p0, p1, q0, q1) = (p[[i, 0]], p[[i, 1]], q[[i, 0]], q[[i, 1]]);
        let mut best = 1e9_f64;
        for kk in 0..9 {
            let t = if kk == 8 { 1.0 } else { kk as f64 * 0.125 };
            let x = [p0 + (q0 - p0) * t, p1 + (q1 - p1) * t];
            let w = (((x[0] - a.0) * ab[0] + (x[1] - a.1) * ab[1]) / l2).clamp(0.0, 1.0);
            let g = (x[0] - (a.0 + ab[0] * w)).dhypot(x[1] - (a.1 + ab[1] * w));
            if g < best {
                best = g;
            }
        }
        best
    }).collect();
    out.into_pyarray(py)
}

/// buildings._prism into the mesh: the four sides of a thin upright box.
#[allow(clippy::too_many_arguments)]
fn prism_m(m: &mut BldMesh, c: P2, u: P2, hx: f64, hy: f64, z0: f64, z1: f64, mat: Mat) {
    let (v0, v1) = (-u[1], u[0]);
    let k: Vec<P2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter()
        .map(|&(sx, sy): &(f64, f64)| [(c[0] + u[0] * sx * hx) + v0 * sy * hy, (c[1] + u[1] * sx * hx) + v1 * sy * hy])
        .collect();
    for i in 0..4 {
        let (a, b) = (k[i], k[(i + 1) % 4]);
        m.put_quad([at(a, z0), at(b, z0), at(b, z1), at(a, z1)], FLAT_UV, mat);
    }
}

#[inline]
fn norm3(x: P3) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

/// buildings._beam: a square rail w thick from a to b (its four long faces).
fn beam_m(m: &mut BldMesh, a: P3, b: P3, w: f64, mat: Mat) {
    let ax = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l = norm3(ax);
    if l < 1e-6 {
        return;
    }
    let ax = [ax[0] / l, ax[1] / l, ax[2] / l];
    let mut h = [-ax[1], ax[0], 0.0];
    if norm3(h) < 1e-6 {
        h = [1.0, 0.0, 0.0];
    }
    let nh = norm3(h);
    let h = [h[0] / nh, h[1] / nh, h[2] / nh];
    let v = [ax[1] * h[2] - ax[2] * h[1], ax[2] * h[0] - ax[0] * h[2], ax[0] * h[1] - ax[1] * h[0]];
    let hp: P3 = std::array::from_fn(|i| h[i] * w / 2.0);
    let hn: P3 = std::array::from_fn(|i| -h[i] * w / 2.0);
    let vp: P3 = std::array::from_fn(|i| v[i] * w / 2.0);
    let c: [P3; 4] = [std::array::from_fn(|i| hp[i] + vp[i]), std::array::from_fn(|i| hn[i] + vp[i]),
                      std::array::from_fn(|i| hn[i] - vp[i]), std::array::from_fn(|i| hp[i] - vp[i])];
    for i in 0..4 {
        let (p, q) = (c[i], c[(i + 1) % 4]);
        let ad3 = |x: P3, y: P3| -> P3 { [x[0] + y[0], x[1] + y[1], x[2] + y[2]] };
        oquad_m(m, [ad3(a, p), ad3(b, p), ad3(b, q), ad3(a, q)], std::array::from_fn(|i| (p[i] + q[i]) / 2.0),
                FLAT_UV, mat);
    }
}

/// buildings._hs_stair's flight: one flight from top at o + f2 s0 down k steps to the ground g, its sides (timber
/// stringers, or solid sides in the base's look down to g0 / g1) and its handrails (rail: the straight flight's rail
/// on along the landing to the wall). mats: (stair, sides, rail); k_: w2, skin_uv, rail_min, rail_h, rail_w,
/// stair width.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn au_hs_flight(m: &Bound<'_, BldMesh>, mats: &Bound<'_, PyAny>, o: (f64, f64), f2: (f64, f64), s0: f64, k: i64,
                    top: f64, g: f64, tread: f64, timber: bool, rail_on: bool, g0: f64, g1: f64, k_: [f64; 6])
                    -> PyResult<()> {
    let tok = |i: usize| -> PyResult<Mat> { mat_of(&mats.get_item(i)?) };
    let (mat, skin, rail) = (tok(0)?, tok(1)?, tok(2)?);
    let [w2, skin_uv, rail_min, rail_h, rail_w, stair_w] = k_;
    let mut mm = m.borrow_mut();
    let m = &mut *mm;
    let kf = k as f64;
    let rise = (top - g) / kf;
    let (o0, o1, fx, fy) = (o.0, o.1, f2.0, f2.1);
    let (lx, ly) = (-fy, fx);
    let pp = |s: f64, z: f64, t: f64| -> P3 { [(o0 + fx * s) + lx * t, (o1 + fy * s) + ly * t, z] };
    for i in 1..=k {
        let s = s0 + (i - 1) as f64 * tread;
        let (zh, zl) = (top - (i - 1) as f64 * rise, top - i as f64 * rise);
        m.put_quad([pp(s, zl, -w2), pp(s, zl, w2), pp(s, zh, w2), pp(s, zh, -w2)],
                   [[0.0, zl], [stair_w, zl], [stair_w, zh], [0.0, zh]], mat);
        if i < k {
            m.put_quad([pp(s, zl, -w2), pp(s + tread, zl, -w2), pp(s + tread, zl, w2), pp(s, zl, w2)],
                       [[0.0, s], [tread, s], [tread, s + stair_w], [0.0, s + stair_w]], mat);
        }
    }
    let s1 = s0 + (k - 1) as f64 * tread;
    let zf = g + rise;
    if timber {
        m.put_quad([pp(s0, top - 0.3, w2), pp(s0, top, w2), pp(s1, zf, w2), pp(s1, g, w2)],
                   [[0.0, 0.0], [0.0, 0.3], [tread * kf, 0.3], [tread * kf, 0.0]], mat);
        m.put_quad([pp(s0, top - 0.3, -w2), pp(s1, g, -w2), pp(s1, zf, -w2), pp(s0, top, -w2)],
                   [[0.0, 0.0], [tread * kf, 0.0], [tread * kf, 0.3], [0.0, 0.3]], mat);
    } else {
        for (t, sg) in [(w2, 1.0), (-w2, -1.0)] {
            let q = [pp(s0, g0, t), pp(s0, top, t), pp(s1, zf, t), pp(s1, g1, t)];
            let uv = [[0.0, g0 / skin_uv], [0.0, top / skin_uv], [(s1 - s0) / skin_uv, zf / skin_uv],
                      [(s1 - s0) / skin_uv, g1 / skin_uv]];
            oquad_m(m, q, [lx * sg, ly * sg, 0.0], uv, skin);
        }
    }
    if top - g >= rail_min {
        for t in [w2 - 0.05, -(w2 - 0.05)] {
            let (a3, b3) = (pp(s0, top + rail_h, t), pp(s1, zf + rail_h, t));
            for (p3, zb) in [(a3, top), (b3, g)] {
                prism_m(m, [p3[0], p3[1]], [fx, fy], rail_w / 2.0, rail_w / 2.0, zb, p3[2], rail);
            }
            beam_m(m, a3, b3, rail_w, rail);
            if rail_on {
                beam_m(m, pp(0.05, top + rail_h, t), a3, rail_w, rail);
            }
        }
    }
    Ok(())
}

/// The skeleton roof's ring helpers for tests: (offset_ring(ring, dist) or None, ring_simplify(ring, tol)).
#[pyfunction]
pub fn au_ring_tools<'py>(py: Python<'py>, ring: PyReadonlyArray2<'py, f64>, dist: Vec<f64>, tol: f64)
                          -> (Option<Bound<'py, PyArray2<f64>>>, Bound<'py, PyArray2<f64>>) {
    let r: Vec<P2> = ring.as_array().rows().into_iter().map(|p| [p[0], p[1]]).collect();
    (offset_ring(&r, &dist).map(|o| ring_arr(py, &o)), ring_arr(py, &ring_simplify(&r, tol)))
}

/// buildings._au_fire_walls: of each party wall (rows: house, px, py, qx, qy, every house's in order), whether it
/// keeps its fire wall: its middle within match_m of no other house's party wall but those of houses whose roof is a
/// box gable across (across[house]). Only the rows of houses that are across matter.
#[pyfunction]
pub fn au_fire_walls(segs: PyReadonlyArray2<'_, f64>, across: Vec<bool>, match_m: f64) -> Vec<bool> {
    let s = segs.as_array();
    let n = s.nrows();
    let k: Vec<usize> = (0..n).map(|i| s[[i, 0]] as usize).collect();
    let pd: Vec<[f64; 5]> = (0..n).map(|i| {
        let (d0, d1) = (s[[i, 3]] - s[[i, 1]], s[[i, 4]] - s[[i, 2]]);
        let dd = d0 * d0 + d1 * d1;
        [s[[i, 1]], s[[i, 2]], d0, d1, if dd > 1e-12 { dd } else { 1e-12 }]
    }).collect();
    (0..n).map(|i| {
        if !across.get(k[i]).copied().unwrap_or(false) {
            return false;
        }
        let (mx, my) = ((s[[i, 1]] + s[[i, 3]]) / 2.0, (s[[i, 2]] + s[[i, 4]]) / 2.0);
        (0..n).all(|j| {
            if k[j] == k[i] {
                return true;
            }
            let [p0, p1, d0, d1, dd] = pd[j];
            let t = (((mx - p0) * d0 + (my - p1) * d1) / dd).clamp(0.0, 1.0);
            let dist = (p0 + d0 * t - mx).dhypot(p1 + d1 * t - my);
            !(dist < match_m) || across.get(k[j]).copied().unwrap_or(false)
        })
    }).collect()
}
