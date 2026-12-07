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
