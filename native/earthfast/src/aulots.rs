//! Australian houses v2 (buildings.py, earthfast 700): the lots' boundary fences (_au_lot_fences), an _AuRoof's trim
//! (_au_ring_eaves) and its solar array (_au_face_solar), each one call where the Python laid thousands of quads and
//! tests one at a time. The arithmetic is the Python's, in its order (dnp's products, numpy's linspace).
use numpy::ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::aubuild::FenceKeep;
use crate::dm::Dm;

type P2 = [f64; 2];
type P3 = [f64; 3];
type Mesh<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>);

#[inline]
fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn add(a: P2, b: P2) -> P2 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
fn mul(a: P2, k: f64) -> P2 {
    [a[0] * k, a[1] * k]
}
#[inline]
fn div(a: P2, k: f64) -> P2 {
    [a[0] / k, a[1] / k]
}
#[inline]
fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn len(a: P2) -> f64 {
    a[0].dhypot(a[1])
}

fn rows2(a: &ArrayView2<f64>) -> Vec<P2> {
    (0..a.nrows()).map(|i| [a[[i, 0]], a[[i, 1]]]).collect()
}

fn bad(what: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("{what}: mismatched lengths"))
}

// ------------------------------------------------------------------------------------------------- quads
const FLAT_UV: [P2; 4] = [[0.002, 0.995], [0.012, 0.995], [0.012, 0.999], [0.002, 0.999]];

#[derive(Default)]
struct Quads {
    p: Vec<f64>,
    uv: Vec<f64>,
    mid: Vec<i64>,
}

impl Quads {
    fn put(&mut self, q: [P3; 4], uv: [P2; 4], mat: i64) {
        for v in q {
            self.p.extend_from_slice(&v);
        }
        for v in uv {
            self.uv.extend_from_slice(&v);
        }
        self.mid.push(mat);
    }

    /// buildings._oquad: the corners (and their uvs) reversed when they wind away from hint.
    fn oquad(&mut self, q: [P3; 4], hint: P3, mat: i64) {
        let u = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
        let v = [q[3][0] - q[1][0], q[3][1] - q[1][1], q[3][2] - q[1][2]];
        let f = ((u[1] * v[2] - u[2] * v[1]) * hint[0] + (u[2] * v[0] - u[0] * v[2]) * hint[1])
            + (u[0] * v[1] - u[1] * v[0]) * hint[2];
        if f < 0.0 {
            self.put([q[3], q[2], q[1], q[0]], [FLAT_UV[3], FLAT_UV[2], FLAT_UV[1], FLAT_UV[0]], mat);
        } else {
            self.put(q, FLAT_UV, mat);
        }
    }

    /// buildings._prism: the four sides of a thin upright box.
    #[allow(clippy::too_many_arguments)]
    fn prism(&mut self, c: P2, u: P2, hx: f64, hy: f64, z0: f64, z1: f64, mat: i64) {
        let v = [-u[1], u[0]];
        let k: Vec<P2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter()
            .map(|&(sx, sy): &(f64, f64)| add(add(c, mul(u, sx * hx)), mul(v, sy * hy))).collect();
        for i in 0..4 {
            let (a, b) = (k[i], k[(i + 1) % 4]);
            self.put([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]], FLAT_UV, mat);
        }
    }

    fn out(self, py: Python<'_>) -> Mesh<'_> {
        let q = self.mid.len();
        (Array2::from_shape_vec((4 * q, 3), self.p).unwrap().into_pyarray(py),
         Array2::from_shape_vec((4 * q, 2), self.uv).unwrap().into_pyarray(py), self.mid.into_pyarray(py))
    }
}

/// An _AuRoof's trim (buildings._au_ring_eaves): along every edge i of the walls' ring that overhangs (dist[i] > 0)
/// the soffit under the eave ring at zf = ze - fascia_h + 0.02, the fascia up to ze + 0.02 and the gutter box between
/// the eave ring and gut (the eave ring pushed out by gutter_m on those edges), gutter_m tall under ze; up each gable
/// triangle's (gab (3t, 3)) two sloping edges a barge board fascia_h deep, 5 cm out of its plane (away from c0, the walls'
/// centre); the downpipes pipes (k, 7: the corner c, along the wall d, out of it n, the ground under the pipe): a pipe
/// beside the wall from the ground to the soffit, its elbow under the soffit out to dist[edge] + 5 cm (column 7: that).
/// dims: (fascia_h, gutter_m, pipe_w). Returns (P (4q, 3), UV (4q, 2), the material of each quad: 0 soffit, 1 fascia,
/// 2 gutter), the quads in the Python's order.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn au_trim<'py>(py: Python<'py>, ring: PyReadonlyArray2<'py, f64>, eave: PyReadonlyArray2<'py, f64>,
                    gut: PyReadonlyArray2<'py, f64>, dist: PyReadonlyArray1<'py, f64>, ze: f64, c0: (f64, f64),
                    gab: PyReadonlyArray2<'py, f64>, pipes: PyReadonlyArray2<'py, f64>, dims: (f64, f64, f64))
                    -> PyResult<Mesh<'py>> {
    let (r, e, g) = (rows2(&ring.as_array()), rows2(&eave.as_array()), rows2(&gut.as_array()));
    let dist = dist.as_array();
    let n = r.len();
    let (gab, pipes) = (gab.as_array(), pipes.as_array());
    if e.len() != n || g.len() != n || dist.len() != n || gab.ncols() < 3 || pipes.ncols() < 8 {
        return Err(bad("au_trim"));
    }
    let (fascia_h, gm, pw) = dims;
    let (soffit, fascia, gutter) = (0_i64, 1_i64, 2_i64);
    let zf = ze - fascia_h + 0.02;
    let (down, up) = ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
    let (z0, z1) = (ze - gm, ze);
    let at = |p: P2, z: f64| [p[0], p[1], z];
    let mut q = Quads::default();
    for i in 0..n {
        if dist[i] <= 0.0 {
            continue;
        }
        let j = (i + 1) % n;
        let ev = sub(e[j], e[i]);
        let le = len(ev);
        if le < 1e-6 {
            continue;
        }
        let nrm = [ev[1] / le, -ev[0] / le, 0.0];
        q.oquad([at(r[i], zf), at(r[j], zf), at(e[j], zf), at(e[i], zf)], down, soffit);
        q.oquad([at(e[i], zf), at(e[j], zf), at(e[j], ze + 0.02), at(e[i], ze + 0.02)], nrm, fascia);
        q.oquad([at(g[i], z0), at(g[j], z0), at(g[j], z1), at(g[i], z1)], nrm, gutter);
        q.oquad([at(e[i], z1), at(g[i], z1), at(g[j], z1), at(e[j], z1)], up, gutter);
        q.oquad([at(e[i], z0), at(g[i], z0), at(g[j], z0), at(e[j], z0)], down, gutter);
    }
    let c0 = [c0.0, c0.1];
    for t in 0..gab.nrows() / 3 {
        let tv: Vec<P3> = (0..3).map(|k| [gab[[3 * t + k, 0]], gab[[3 * t + k, 1]], gab[[3 * t + k, 2]]]).collect();
        let mut o3 = [0_usize, 1, 2];
        o3.sort_by(|&x, &y| tv[x][2].total_cmp(&tv[y][2]));      // (stable: argsort kind="stable")
        let (lo0, lo1, top) = (tv[o3[0]], tv[o3[1]], tv[o3[2]]);
        let base = [lo1[0] - lo0[0], lo1[1] - lo0[1]];
        let bl = len(base).max(1e-9);
        let mut nv = [base[1] / bl, -base[0] / bl];
        // numpy's mean of the three corners (pairwise sum: ((x0 + x1) + x2) / 3)
        let mid = [((tv[0][0] + tv[1][0]) + tv[2][0]) / 3.0, ((tv[0][1] + tv[1][1]) + tv[2][1]) / 3.0];
        if dot(sub(mid, c0), nv) < 0.0 {
            nv = [-nv[0], -nv[1]];
        }
        let o = mul(nv, 0.05);
        for lo in [lo0, lo1] {
            let a = [lo[0] + o[0], lo[1] + o[1], lo[2] + 0.02];
            let b = [top[0] + o[0], top[1] + o[1], top[2] + 0.02];
            q.oquad([a, b, [b[0], b[1], b[2] - fascia_h], [a[0], a[1], a[2] - fascia_h]], [nv[0], nv[1], 0.0], fascia);
        }
    }
    for k in 0..pipes.nrows() {
        let c = [pipes[[k, 0]], pipes[[k, 1]]];
        let d = [pipes[[k, 2]], pipes[[k, 3]]];
        let nv = [pipes[[k, 4]], pipes[[k, 5]]];
        let (ground, tb) = (pipes[[k, 6]], pipes[[k, 7]]);
        q.prism(add(c, mul(nv, 0.065)), d, pw / 2.0, pw / 2.0, ground - 0.05, zf, gutter);
        let (ta, zs) = (0.0, zf - pw);
        let (a0, a1) = (sub(c, mul(d, pw / 2.0)), add(c, mul(d, pw / 2.0)));
        q.oquad([at(add(a0, mul(nv, ta)), zs), at(add(a1, mul(nv, ta)), zs), at(add(a1, mul(nv, tb)), zs),
                 at(add(a0, mul(nv, tb)), zs)], down, gutter);
        for (a, sx) in [(a0, -1.0), (a1, 1.0)] {
            q.oquad([at(add(a, mul(nv, ta)), zs), at(add(a, mul(nv, tb)), zs), at(add(a, mul(nv, tb)), zf),
                     at(add(a, mul(nv, ta)), zf)], [d[0] * sx, d[1] * sx, 0.0], gutter);
        }
    }
    Ok(q.out(py))
}

// ------------------------------------------------------------------------------------------------- solar
fn in_tris(p: P2, tris: &[[P2; 3]]) -> bool {
    tris.iter().any(|t| {
        let cr = |u: P2, v: P2| (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]);
        let (d1, d2, d3) = (cr(t[0], t[1]), cr(t[1], t[2]), cr(t[2], t[0]));
        let neg = d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9;
        let pos = d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9;
        !(neg && pos)
    })
}

/// An _AuRoof's solar array (buildings._au_face_solar): of the slopes (the triangles tri (3k, 3), each with its up-slope
/// gradient grad (k, 2); one slope: the same gradient to 3 decimals) facing north by at least north_min, the one with the
/// most area times that; the array of rows x columns (at least n_min, at most n_max panels; nearest `target` first, then
/// the most columns) whose every corner, `setback` out, lies in that slope's triangles at the first of 20 spots that fits;
/// each panel a frame and its cell (4 cm in), `proud` off the slope. dims: (w, l, gap, proud, setback, north_min).
/// Returns (P, UV, per quad 0 frame / 1 cell), empty when nothing fits.
#[pyfunction]
pub fn au_solar<'py>(py: Python<'py>, tri: PyReadonlyArray2<'py, f64>, grad: PyReadonlyArray2<'py, f64>,
                     target_k: f64, n_lim: (i64, i64), dims: (f64, f64, f64, f64, f64, f64)) -> PyResult<Mesh<'py>> {
    let (w, l, gap, proud, setback, north_min) = dims;
    let (n_min, n_max) = n_lim;
    let (tri, grad) = (tri.as_array(), grad.as_array());
    let k = grad.nrows();
    if tri.nrows() != 3 * k || tri.ncols() < 3 || grad.ncols() < 2 {
        return Err(bad("au_solar"));
    }
    let mut q = Quads::default();
    // np.round(grad, 3): rint(x * 1000) / 1000
    let key: Vec<P2> = (0..k).map(|i| [(grad[[i, 0]] * 1000.0).round_ties_even() / 1000.0,
                                       (grad[[i, 1]] * 1000.0).round_ties_even() / 1000.0]).collect();
    let mut keys = key.clone();
    keys.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    keys.dedup();
    let mut best: Option<(f64, P2, f64, Vec<[P3; 3]>, f64)> = None;
    for g in keys {
        let gm = len(g);
        if gm < 1e-6 {
            continue;
        }
        let north = -g[1] / gm;
        if north < north_min {
            continue;
        }
        let t: Vec<[P3; 3]> = (0..k).filter(|&i| key[i] == g).map(|i| std::array::from_fn(|c| {
            [tri[[3 * i + c, 0]], tri[[3 * i + c, 1]], tri[[3 * i + c, 2]]]
        })).collect();
        // numpy's sum of the |cross| (pairwise: exact order for up to 8 terms, a fixed 8-way unroll past that)
        let ab: Vec<f64> = t.iter().map(|v| {
            let (e1, e2) = ([v[1][0] - v[0][0], v[1][1] - v[0][1]], [v[2][0] - v[0][0], v[2][1] - v[0][1]]);
            (e1[0] * e2[1] - e1[1] * e2[0]).abs()
        }).collect();
        let area = np_sum(&ab) / 2.0;
        if best.as_ref().is_none_or(|b| area * north > b.0) {
            best = Some((area * north, div(g, gm), gm, t, area));
        }
    }
    let Some((_, gd, gm, t, area)) = best else { return Ok(q.out(py)) };
    let cs = 1.0 / (1.0 + gm * gm).sqrt();
    let sn = gm * cs;
    let ac = [-gd[1], gd[0]];
    let t2: Vec<[P2; 3]> = t.iter().map(|v| std::array::from_fn(|c| [v[c][0], v[c][1]])).collect();
    let p0 = t[0][0];
    let target = ((area / cs / 4.4 * target_k).round_ties_even() as i64).clamp(n_min, n_max);
    let (mut smin, mut smax, mut ylo, mut yhi) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for v in &t2 {
        for p in v {
            let (s, y) = (dot(*p, ac), dot(*p, gd) / cs);
            smin = smin.min(s);
            smax = smax.max(s);
            ylo = ylo.min(y);
            yhi = yhi.max(y);
        }
    }
    let smid = (smin + smax) / 2.0;
    let (pw, pl) = (w + gap, l + gap);
    let mut sizes: Vec<(i64, i64)> = (1..6_i64).flat_map(|r| (1..=n_max / r).map(move |c| (r, c)))
        .filter(|&(r, c)| r * c >= n_min).collect();
    sizes.sort_by_key(|&(r, c)| ((r * c - target).abs(), -c));
    let mut spots = Vec::new();
    for fy in [0.35, 0.5, 0.25, 0.65] {
        for sc in [0.0, -1.5, 1.5, -3.0, 3.0] {
            spots.push((sc, fy));
        }
    }
    let xy = |s: f64, y: f64| add(mul(ac, s), mul(gd, y * cs));
    let mut pick = None;
    'sizes: for &(r, c) in &sizes {
        let (hw, hl) = (c as f64 * pw / 2.0 + setback, r as f64 * pl / 2.0 + setback);
        if 2.0 * hw > smax - smin || 2.0 * hl > yhi - ylo {
            continue;
        }
        for &(sc, fy) in &spots {
            let ok = [-1.0, 0.0, 1.0].iter().all(|&sx: &f64| [-1.0, 1.0].iter().all(|&sy: &f64| {
                in_tris(xy(smid + sc + sx * hw, ylo + (yhi - ylo) * fy + sy * hl), &t2)
            }));
            if ok {
                pick = Some((r, c, smid + sc, ylo + (yhi - ylo) * fy));
                break 'sizes;
            }
        }
    }
    let Some((rn, cn, s0, yc)) = pick else { return Ok(q.out(py)) };
    let nrm = [-gd[0] * sn, -gd[1] * sn, cs];
    let zp = p0[2] - gm * dot([p0[0], p0[1]], gd);
    let pt = |s: f64, y: f64, off: f64| {
        let p = xy(s, y);
        let z = zp + gm * dot(p, gd);
        [p[0] + nrm[0] * off, p[1] + nrm[1] * off, z + nrm[2] * off]
    };
    let (ins, pr) = (0.04, proud + 0.005);
    for rr in 0..rn {
        let ya = yc - rn as f64 * pl / 2.0 + rr as f64 * pl + gap / 2.0;
        let yb = ya + l;
        for j in 0..cn {
            let sa = s0 - cn as f64 * pw / 2.0 + j as f64 * pw + gap / 2.0;
            let sb = sa + w;
            q.oquad([pt(sa, ya, proud), pt(sb, ya, proud), pt(sb, yb, proud), pt(sa, yb, proud)], nrm, 0);
            q.oquad([pt(sa + ins, ya + ins, pr), pt(sb - ins, ya + ins, pr), pt(sb - ins, yb - ins, pr),
                     pt(sa + ins, yb - ins, pr)], nrm, 1);
        }
    }
    Ok(q.out(py))
}

/// numpy's float64 sum of a contiguous array (pairwise_sum: under 8 terms in order; else 8 running sums, combined
/// ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then the rest in order; blocks of 128 halved recursively).
pub(crate) fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(-0.0, |s, &x| s + x);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[i..] {
            s += x;
        }
        return s;
    }
    let n2 = (n / 2) - (n / 2) % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

// ------------------------------------------------------------------------------------------------- lot fences
fn bbox(p: P2, q: P2, pad: f64) -> [f64; 4] {
    [p[0].min(q[0]) - pad, p[1].min(q[1]) - pad, p[0].max(q[0]) + pad, p[1].max(q[1]) + pad]
}

fn overlaps(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

struct Lot {
    a: P2,
    d: P2,
    out: P2,
    back: P2,
    ring: Vec<P2>,
    road: f64,
    front: f64,
    drive: f64,
    wing: [bool; 2],
    ext: (f64, f64, f64, f64),
}

/// buildings._au_lot_extent: (along min, along max, back min, back max) of ring in lot's frame.
fn extent(l: &Lot, ring: &[P2]) -> (f64, f64, f64, f64) {
    let mut e = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &p in ring {
        let rel = sub(p, l.a);
        let (al, bk) = (dot(rel, l.d), -dot(rel, l.out));
        e = (e.0.min(al), e.1.max(al), e.2.min(bk), e.3.max(bk));
    }
    e
}

/// buildings._au_lot_lines: lot i's side, rear and wing lines (start, end, wing?), and its yard in its frame
/// (along min, along max, back min: the street's edge, back max: the rear line).
type Yard = (f64, f64, f64, f64);
const TALL: u8 = 0;
const WING: u8 = 1;
const LOW: u8 = 2;     // (the low front fence and the sides in front of the house: its shorter panels)
fn lot_lines(lots: &[Lot], i: usize, near: &[usize], prm: &[f64]) -> (Vec<(P2, P2, u8)>, Yard) {
    let (share_side, share_rear, par, side_gap, rear_m, side_max, wing_back) =
        (prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6]);
    let lt = &lots[i];
    let (a, d, out, back) = (lt.a, lt.d, lt.out, lt.back);
    let (lo, hi, bf, bb) = lt.ext;
    let rel: Vec<(f64, f64)> = lt.ring.iter().map(|&p| (dot(sub(p, a), d), dot(sub(p, a), back))).collect();
    let mut side_pos = [0.0; 2];
    let mut side_front = [0.0; 2];
    for (k, (sg, edge)) in [(-1.0_f64, lo), (1.0, hi)].into_iter().enumerate() {
        let nf = rel.iter().filter(|r| (r.0 - edge).abs() < 1.5).map(|r| r.1).fold(f64::INFINITY, f64::min);
        side_front[k] = if nf.is_finite() { nf } else { bf };
        let mut best: Option<(f64, f64)> = None;
        for &j in near {
            let m = &lots[j];
            if dot(m.d, d).abs() < par || dot(m.out, out) < par {
                continue;
            }
            let (lo2, hi2, bf2, bb2) = extent(lt, &m.ring);
            if bb.min(bb2) - bf.max(bf2) < 2.0 {
                continue;
            }
            let gap = if sg > 0.0 { lo2 - hi } else { lo - hi2 };
            if (-0.5..share_side).contains(&gap) && best.is_none_or(|b| gap < b.0) {
                best = Some((gap, bf2));
            }
        }
        match best {
            Some((gap, bf2)) => {
                side_pos[k] = edge + sg * gap.max(0.0) / 2.0;
                side_front[k] = side_front[k].max(bf2);
            }
            None => side_pos[k] = edge + sg * side_gap,
        }
    }
    let mut rear: Option<(f64, f64)> = None;
    for &j in near {
        let m = &lots[j];
        if dot(m.d, d).abs() < par {
            continue;
        }
        let (lo2, hi2, bf2, _) = extent(lt, &m.ring);
        if hi.min(hi2) - lo.max(lo2) < 2.0 || bf2 <= bb - 0.5 {
            continue;
        }
        let gap = bf2 - bb;
        if gap >= share_rear || rear.is_some_and(|r| gap >= r.0) {
            continue;
        }
        let mut line = (bb + bf2) / 2.0;
        if dot(m.out, out) < -par && !lt.road.is_nan() && !m.road.is_nan() {
            let mid = (-lt.road + dot(sub(m.a, a), back) + m.road) / 2.0;
            if bb + 1.0 < mid && mid < bf2 - 1.0 {
                line = mid;
            }
        }
        rear = Some((gap, line));
    }
    if !lt.front.is_nan() {     // a front fence: the sides run forward to it (the front yard closed)
        side_front = [lt.front, lt.front];
    }
    let depth = match rear {
        Some(r) => r.1,
        None => (bb + rear_m).min(bf.max(0.0) + side_max),
    };
    let p = |s: f64, t: f64| add(add(a, mul(d, s)), mul(back, t));
    let (s0, s1) = (side_pos[0], side_pos[1]);
    let mut lines = Vec::new();
    for (k, s) in [s0, s1].into_iter().enumerate() {
        if depth - side_front[k] >= 2.0 {
            if side_front[k] < 0.0 && depth > 0.0 {     // (in front of the house: low, as the front fence)
                lines.push((p(s, side_front[k]), p(s, 0.0), LOW));
                lines.push((p(s, 0.0), p(s, depth), TALL));
            } else {
                lines.push((p(s, side_front[k]), p(s, depth), TALL));
            }
        }
    }
    lines.push((p(s0, depth), p(s1, depth), TALL));
    if !lt.front.is_nan() {     // the low front fence, side to side, a 3.6 m gap at the driveway
        let (fa, fb) = (s0.min(s1), s0.max(s1));
        if lt.drive != 0.0 {
            let sd = lo + if lt.drive > 0.0 { 0.82 } else { 0.18 } * (hi - lo);
            lines.push((p(fa, lt.front), p((sd - 1.8).max(fa), lt.front), LOW));
            lines.push((p((sd + 1.8).min(fb), lt.front), p(fb, lt.front), LOW));
        } else {
            lines.push((p(fa, lt.front), p(fb, lt.front), LOW));
        }
    }
    let wb = wing_back.min((bb - bf).max(0.0) / 3.0);
    for (k, (sg, s, edge)) in [(-1.0_f64, s0, lo), (1.0, s1, hi)].into_iter().enumerate() {
        if lt.drive == sg || !lt.wing[k] || !lt.front.is_nan() {
            continue;
        }
        let t = side_front[k] + wb;
        lines.push((p(s, t), p(edge - sg * 3.0, t), WING));
    }
    let front = if !lt.front.is_nan() { lt.front } else if lt.road.is_nan() { bf.min(0.0) - 6.0 } else { -lt.road };
    (lines, (s0.min(s1), s0.max(s1), front.min(bf), depth))
}

/// The part (t0, t1) of the line p + u t (0 <= t <= ls) inside lot j's yard shrunk by `margin` (Liang-Barsky).
fn in_yard(l: &Lot, y: Yard, p: P2, u: P2, ls: f64, margin: f64) -> Option<(f64, f64)> {
    let rel = sub(p, l.a);
    let (s, t, ds, dt) = (dot(rel, l.d), dot(rel, l.back), dot(u, l.d), dot(u, l.back));
    let (mut t0, mut t1) = (0.0_f64, ls);
    for (x, dx, lo, hi) in [(s, ds, y.0 + margin, y.1 - margin), (t, dt, y.2 + margin, y.3 - margin)] {
        if lo >= hi {
            return None;
        }
        if dx.abs() < 1e-12 {
            if x <= lo || x >= hi {
                return None;
            }
            continue;
        }
        let (a, b) = ((lo - x) / dx, (hi - x) / dx);
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 >= t1 {
            return None;
        }
    }
    Some((t0, t1))
}

/// keep's intervals without (ta, tb).
fn cut(keep: Vec<(f64, f64)>, ta: f64, tb: f64) -> Vec<(f64, f64)> {
    let mut nk = Vec::new();
    for (k0, k1) in keep {
        if tb <= k0 || ta >= k1 {
            nk.push((k0, k1));
            continue;
        }
        if ta > k0 {
            nk.push((k0, ta));
        }
        if tb < k1 {
            nk.push((tb, k1));
        }
    }
    nk
}

/// Australia's lot fences (buildings._au_lot_fences). Per lot: its front wall's start a, along it d, out of it out
/// (n, 2); road (n,): the wall's distance to its street's edge (NaN: none); front (n,): its low front fence's line
/// (back coordinate, NaN: none: the sides then start at the house's front, else they run forward to it, no wings); drive (n,): the driveway's side along d
/// (+1 / -1, 0 none); wing (n, 2): a return fence on the -d / +d side (> 0); cen (n, 2) the rings' centres; rings.
/// The side, rear and wing lines, the later lots' cut to what the earlier ones leave (collinear within 0.6 m); each cut
/// where a piece of it (on `step` m) stands in a building (others, centres cents) or by a road (ra -> rb, keep-out hw:
/// aubuild::FenceKeep); every piece left at least min_len tiled with whole seg m panels end to end (staggered 2 cm).
/// A later lot's line stops where it enters an earlier lot's yard (from the street's edge to its rear line, between its
/// sides, yard_margin in) and is cut where an earlier line runs along it (within dup_m, |cos| >= dup_cos).
/// prm: share_side, share_rear, parallel, side_gap, rear_m, side_max, wing_back, step, min_len, seg, near_r, dup_m,
/// dup_cos, yard_margin, seg_low (a low panel's length: the model scales uniformly).
/// Returns (panel centres (k, 2), direction (k, 2), (lot, index in its piece, low?) (k, 3)).
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn au_lot_fences<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f64>, d: PyReadonlyArray2<'py, f64>,
                          out: PyReadonlyArray2<'py, f64>, road: PyReadonlyArray1<'py, f64>,
                          front: PyReadonlyArray1<'py, f64>,
                          drive: PyReadonlyArray1<'py, f64>, wing: PyReadonlyArray2<'py, f64>,
                          cen: PyReadonlyArray2<'py, f64>, rings: Vec<PyReadonlyArray2<'py, f64>>,
                          others: Vec<PyReadonlyArray2<'py, f64>>, cents: PyReadonlyArray2<'py, f64>,
                          ra: PyReadonlyArray2<'py, f64>, rb: PyReadonlyArray2<'py, f64>,
                          hw: PyReadonlyArray1<'py, f64>, prm: Vec<f64>)
                          -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>)> {
    let front = front.as_array();
    let (a, d, out, road, drive, wing, cen) = (a.as_array(), d.as_array(), out.as_array(), road.as_array(),
                                               drive.as_array(), wing.as_array(), cen.as_array());
    let n = a.nrows();
    let cents = cents.as_array();
    let (ra, rb, hw) = (ra.as_array(), rb.as_array(), hw.as_array());
    if prm.len() != 15 || d.nrows() != n || out.nrows() != n || road.len() != n || front.len() != n || drive.len() != n
        || wing.nrows() != n || cen.nrows() != n || rings.len() != n || cents.nrows() != others.len()
        || rb.nrows() != ra.nrows() || hw.len() != ra.nrows() {
        return Err(bad("au_lot_fences"));
    }
    let (step, min_len, seg, near_r) = (prm[7], prm[8], prm[9], prm[10]);
    let (dup_m, dup_cos, yard_margin, seg_low) = (prm[11], prm[12], prm[13], prm[14]);
    let mut lots: Vec<Lot> = (0..n).map(|i| Lot {
        a: [a[[i, 0]], a[[i, 1]]], d: [d[[i, 0]], d[[i, 1]]], out: [out[[i, 0]], out[[i, 1]]],
        back: [-out[[i, 0]], -out[[i, 1]]], ring: rows2(&rings[i].as_array()), road: road[i], front: front[i], drive: drive[i],
        wing: [wing[[i, 0]] > 0.0, wing[[i, 1]] > 0.0], ext: (0.0, 0.0, 0.0, 0.0),
    }).collect();
    for lot in lots.iter_mut() {
        lot.ext = extent(lot, &lot.ring);
    }
    // the lines, lot by lot, each cut to what the earlier ones leave (_au_cut_overlaps)
    let mut kept: Vec<(P2, P2, usize, u8)> = Vec::new();
    let mut yards: Vec<Yard> = Vec::with_capacity(n);
    for i in 0..n {
        let near: Vec<usize> = (0..n)
            .filter(|&j| j != i && (cen[[j, 0]] - cen[[i, 0]]).dhypot(cen[[j, 1]] - cen[[i, 1]]) < near_r).collect();
        let (lines, yard) = lot_lines(&lots, i, &near, &prm);
        yards.push(yard);
        for (p, qq, kind) in lines {
            let v = sub(qq, p);
            let ls = len(v);
            if ls < 1e-6 {
                continue;
            }
            let u = div(v, ls);
            let nn = [-u[1], u[0]];
            let mut keep = vec![(0.0, ls)];
            // an earlier lot's yard: the line stops at its fence (a T, not a cross; no second fence through its yard)
            for &j in near.iter().filter(|&&j| j < i) {
                if let Some((ta, tb)) = in_yard(&lots[j], yards[j], p, u, ls, yard_margin) {
                    keep = cut(keep, ta, tb);
                }
            }
            // an earlier line along it (one fence on a shared boundary, not two side by side; two lots' frames can
            // differ by tens of degrees): the stretches of this line within dup_m of it, on 0.25 m steps
            let bx = bbox(p, qq, dup_m);
            let ns = ((ls / 0.25).ceil() as usize).max(1);
            for o in &kept {
                if !overlaps(bx, bbox(o.0, o.1, 0.0)) {
                    continue;
                }
                let w = sub(o.1, o.0);
                let lo_ = len(w);
                if lo_ < 1e-6 || dot(div(w, lo_), u).abs() < dup_cos {
                    continue;
                }
                let near_o = |t: f64| {
                    let x = add(p, mul(u, t));
                    let k = (dot(sub(x, o.0), w) / (lo_ * lo_)).clamp(0.0, 1.0);
                    len(sub(x, add(o.0, mul(w, k)))) < dup_m
                };
                let mut run: Option<f64> = None;
                for k in 0..=ns {
                    let t = ls * k as f64 / ns as f64;
                    let hit = near_o(t);
                    if hit && run.is_none() {
                        run = Some(if k == 0 { 0.0 } else { t - ls / ns as f64 / 2.0 });
                    }
                    if let Some(t0) = run {
                        if !hit || k == ns {
                            let t1 = if hit { ls } else { t - ls / ns as f64 / 2.0 };
                            keep = cut(keep, t0, t1);
                            run = None;
                        }
                    }
                }
            }
            for (k0, k1) in keep {
                if k1 - k0 >= min_len {
                    kept.push((add(p, mul(u, k0)), add(p, mul(u, k1)), i, kind));
                }
            }
        }
    }
    // a line end left short of the fence it should meet (the lines cut above, two lots' lines up to dup_m apart): drawn on
    // to the first other line within reach ahead of it, so the corners close (a T)
    let reach = dup_m + 1.0;
    let ends: Vec<(P2, P2)> = kept.iter().map(|k| (k.0, k.1)).collect();
    for (ki, k) in kept.iter_mut().enumerate() {
        if k.3 == WING {
            continue;       // (a wing stops at its wall)
        }
        for front in [false, true] {
            let (e, other) = if front { (k.1, k.0) } else { (k.0, k.1) };
            let v = sub(e, other);
            let lv = len(v);
            if lv < 1e-6 {
                continue;
            }
            let u = div(v, lv);
            let seg_d = |x: P2, a: P2, b: P2| {
                let w = sub(b, a);
                let k2 = (dot(sub(x, a), w) / dot(w, w).max(1e-12)).clamp(0.0, 1.0);
                len(sub(x, add(a, mul(w, k2))))
            };
            if ends.iter().enumerate().any(|(j, o)| j != ki && seg_d(e, o.0, o.1) < 0.3) {
                continue;       // (it meets one already)
            }
            let mut best = reach;
            for (j, o) in ends.iter().enumerate() {
                if j == ki {
                    continue;
                }
                let w = sub(o.1, o.0);
                let den = u[0] * w[1] - u[1] * w[0];
                if den.abs() < 0.3 * len(w) {
                    continue;       // (near parallel: not a line to meet)
                }
                let r = sub(o.0, e);
                let tau = (r[0] * w[1] - r[1] * w[0]) / den;
                let sw = (r[0] * u[1] - r[1] * u[0]) / den;
                if tau > 0.0 && tau < best && (-0.02..=1.02).contains(&sw) {
                    best = tau;
                }
            }
            if best < reach {
                let x = add(e, mul(u, best));
                if front {
                    k.1 = x;
                } else {
                    k.0 = x;
                }
            }
        }
    }
    // the cuts at buildings and roads, then the panels
    let ov: Vec<ArrayView2<f64>> = others.iter().map(|r| r.as_array()).collect();
    let fk = FenceKeep::new(&ov, &cents, &ra, &rb, &hw);
    let obox: Vec<[f64; 4]> = ov.iter().map(|r| {
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for i in 0..r.nrows() {
            b = [b[0].min(r[[i, 0]]), b[1].min(r[[i, 1]]), b[2].max(r[[i, 0]]), b[3].max(r[[i, 1]])];
        }
        b
    }).collect();
    let (mut cc, mut dir, mut own) = (Vec::new(), Vec::new(), Vec::new());
    for (p, qq, i, kind) in kept {
        let seg = if kind == LOW { seg_low } else { seg };
        let v = sub(qq, p);
        let ls = len(v);
        let u = div(v, ls);
        let nn = [-u[1], u[0]];
        let mid = div(add(p, qq), 2.0);
        // the buildings whose outline comes near the line's box (a sample's 0.1 x 0.3 m box never leaves it by 0.5 m)
        let bx = bbox(p, qq, 0.5);
        let near: Vec<usize> = (0..ov.len())
            .filter(|&k| (cents[[k, 0]] - mid[0]).dhypot(cents[[k, 1]] - mid[1]) < ls / 2.0 + 40.0 && overlaps(bx, obox[k]))
            .collect();
        let ns = ((ls / step).ceil() as usize + 1).max(2);
        let dt = ls / (ns - 1) as f64;            // np.linspace(0, ls, ns): k * step, the last one ls
        let tk = |k: usize| if k == ns - 1 { ls } else { k as f64 * dt };
        let roads = fk.roads_near(bbox(p, qq, 0.06));   // (the samples' ends lie within 0.05 m of the line's box)
        let ok: Vec<bool> = (0..ns).map(|k| {
            let c = add(p, mul(u, tk(k)));
            fk.at_roads(c[0], c[1], u[0], u[1], 0.05, &near, &roads)
        }).collect();
        let mut runs: Vec<(f64, f64, bool, bool)> = Vec::new();
        let mut start: Option<usize> = None;
        for k in 0..ns {
            if ok[k] && start.is_none() {
                start = Some(k);
            }
            if let Some(s) = start {
                if !ok[k] || k == ns - 1 {
                    let e = if ok[k] { k } else { k - 1 };
                    runs.push((tk(s), tk(e), s == 0, e == ns - 1));
                    start = None;
                }
            }
        }
        if kind == WING {
            if runs.first().is_some_and(|r| r.2) {
                runs.truncate(1);
            } else {
                runs.clear();
            }
        }
        for (t0, t1, free0, free1) in runs {
            let lr = t1 - t0;
            if lr < min_len {
                continue;
            }
            let k = ((lr / seg - 1e-6).ceil() as i64).max(1) as usize;
            let cs: Vec<f64> = if k == 1 {
                vec![if free0 == free1 { lr / 2.0 } else if free0 { seg / 2.0 } else { lr - seg / 2.0 }]
            } else {
                let st = (lr - seg) / (k - 1) as f64;
                (0..k).map(|j| seg / 2.0 + st * j as f64).collect()
            };
            let p0 = add(p, mul(u, t0));
            for (j, c) in cs.into_iter().enumerate() {
                let x = add(add(p0, mul(u, c)), mul(nn, if j % 2 == 1 { 0.02 } else { 0.0 }));
                cc.extend_from_slice(&x);
                dir.extend_from_slice(&u);
                own.extend_from_slice(&[i as i64, j as i64, (kind == LOW) as i64]);
            }
        }
    }
    let k = own.len() / 3;
    Ok((Array2::from_shape_vec((k, 2), cc).unwrap().into_pyarray(py),
        Array2::from_shape_vec((k, 2), dir).unwrap().into_pyarray(py),
        Array2::from_shape_vec((k, 3), own).unwrap().into_pyarray(py)))
}
