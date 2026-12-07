//! The Australian era picker's per-cell signals (au_era.of_layer, earthfast 702): each house outline's area and
//! centre, the wall-to-wall gap to the nearest other outline, and the streets' bend and length per grid bin. The
//! arithmetic is the Python's (numpy's pairwise sums, dnp's libm hypot / atan2, numpy's remainder), the results the same
//! bits; the search for the nearest wall point is a grid of the same bins (a minimum does not depend on the order).
use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::aulots::np_sum;
use crate::dm::Dm;

/// numpy's remainder of floats (fmod, moved to the divisor's sign).
#[inline]
fn np_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 && ((b < 0.0) != (m < 0.0)) { m + b } else { m }
}

/// au_era's outline signals for buildings layer lonlat ll (N, 2), each feature's first ring [s, e) (s < 0: none):
/// for the features idx (the good ones), the area A and centre (cx, cy) of the ring in metres ((lon - lon0) kx,
/// (lat - lat0) ky; the closing vertex left out of the centre), and the gap (au_era._gaps over au_era._wall_points: a
/// point on every corner and every step m along each wall, the nearest point of another feature in the 3 x 3 bins of
/// bin_m around it, a feature's least; past search_m, or none: inf). Returns (A, cx, cy, gap), each (n,).
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn au_era_outlines<'py>(py: Python<'py>, ll: PyReadonlyArray2<'py, f64>, s: PyReadonlyArray1<'py, i64>,
                            e: PyReadonlyArray1<'py, i64>, idx: PyReadonlyArray1<'py, i64>, kx: f64, ky: f64, lon0: f64,
                            lat0: f64, step: f64, bin_m: f64, search_m: f64)
                            -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>,
                                         Bound<'py, PyArray1<f64>>)> {
    let (ll, s, e, idx) = (ll.as_array(), s.as_array(), e.as_array(), idx.as_array());
    let n = s.len();
    if e.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err("au_era_outlines: s and e differ in length"));
    }
    let mut a_ = vec![0.0; n];
    let mut cx = vec![0.0; n];
    let mut cy = vec![0.0; n];
    // the wall points, feature by feature in idx's order (their owners)
    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut own: Vec<usize> = Vec::new();
    for &i in idx.iter() {
        let i = i as usize;
        let (s0, e0) = (s[i] as usize, e[i] as usize);
        let x: Vec<f64> = (s0..e0).map(|k| (ll[[k, 0]] - lon0) * kx).collect();
        let y: Vec<f64> = (s0..e0).map(|k| (ll[[k, 1]] - lat0) * ky).collect();
        let m = x.len();
        let p1: Vec<f64> = (0..m - 1).map(|k| x[k] * y[k + 1]).collect();
        let p2: Vec<f64> = (0..m - 1).map(|k| x[k + 1] * y[k]).collect();
        a_[i] = (np_sum(&p1) - np_sum(&p2)).abs() / 2.0;
        cx[i] = np_sum(&x[..m - 1]) / (m - 1) as f64;
        cy[i] = np_sum(&y[..m - 1]) / (m - 1) as f64;
        // _wall_points: each segment (not from a ring's last vertex) cut in ceil(L / step) (at least 1) parts
        for k in 0..m - 1 {
            let (dx, dy) = (x[k + 1] - x[k], y[k + 1] - y[k]);
            let l = dx.dhypot(dy);
            let parts = ((l / step).ceil() as i64).max(1);
            for j in 0..parts {
                let t = j as f64 / parts as f64;
                pts.push([x[k] + t * dx, y[k] + t * dy]);
                own.push(i);
            }
        }
    }
    let mut gap = vec![f64::INFINITY; n];
    if !pts.is_empty() {
        let key = |p: &[f64; 2]| ((p[0] / bin_m).floor() as i64, (p[1] / bin_m).floor() as i64);
        let mut bins: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (k, p) in pts.iter().enumerate() {
            bins.entry(key(p)).or_default().push(k);
        }
        for (k, p) in pts.iter().enumerate() {
            let (bx, by) = key(p);
            let mut best = f64::INFINITY;
            // (its own bin first, then the 8 round it, each skipped when its box lies farther than the best so far)
            for (dx, dy) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                {
                    if best.is_finite() {
                        let (x0, y0) = ((bx + dx) as f64 * bin_m, (by + dy) as f64 * bin_m);
                        let ex = (x0 - p[0]).max(0.0).max(p[0] - (x0 + bin_m));
                        let ey = (y0 - p[1]).max(0.0).max(p[1] - (y0 + bin_m));
                        if ex * ex + ey * ey > best * best * (1.0 + 1e-6) + 1e-9 {
                            continue;
                        }
                    }
                    if let Some(v) = bins.get(&(bx + dx, by + dy)) {
                        for &j in v {
                            if own[j] != own[k] {
                                let (dx_, dy_) = (p[0] - pts[j][0], p[1] - pts[j][1]);
                                // (only a point that may be nearer costs a hypot: the least hypot is the same)
                                if best.is_finite() && dx_ * dx_ + dy_ * dy_ > best * best * (1.0 + 1e-9) {
                                    continue;
                                }
                                let d = dx_.dhypot(dy_);
                                if d < best {
                                    best = d;
                                }
                            }
                        }
                    }
                }
            }
            if best < gap[own[k]] {
                gap[own[k]] = best;
            }
        }
        for g in gap.iter_mut() {
            if *g > search_m {
                *g = f64::INFINITY;
            }
        }
    }
    Ok((a_.into_pyarray(py), cx.into_pyarray(py), cy.into_pyarray(py), gap.into_pyarray(py)))
}

/// au_era._bend_grid: (bend degrees, street m) per grid_m bin (origin bin (gx0, gy0), shape) of the street features
/// (street (F,) bools) of road layer lonlat ll, coord_off co, ring_off ro, part_off po: each segment's length in the
/// bin of its middle, each turn over min_turn (radians) at a vertex between two segments over 1 m, in degrees, in the bin
/// of that vertex (bins clipped to the grid).
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn au_era_bend<'py>(py: Python<'py>, ll: PyReadonlyArray2<'py, f64>, co: PyReadonlyArray1<'py, i64>,
                        ro: PyReadonlyArray1<'py, i64>, po: PyReadonlyArray1<'py, i64>,
                        street: PyReadonlyArray1<'py, bool>, kx: f64, ky: f64, lon0: f64, lat0: f64, grid_m: f64,
                        gx0: i64, gy0: i64, shape: (usize, usize), min_turn: f64)
                        -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
    let (ll, co, ro, po, street) = (ll.as_array(), co.as_array(), ro.as_array(), po.as_array(), street.as_array());
    let mut bend = numpy::ndarray::Array2::<f64>::zeros(shape);
    let mut length = numpy::ndarray::Array2::<f64>::zeros(shape);
    let clip = |v: f64, g0: i64, n: usize| -> usize { ((v / grid_m).floor() as i64 - g0).clamp(0, n as i64 - 1) as usize };
    let pi = std::f64::consts::PI;
    let deg = 180.0 / pi;
    for i in 0..po.len().saturating_sub(1) {
        if !street[i] {
            continue;
        }
        for r in ro[po[i] as usize]..ro[po[i + 1] as usize] {
            let (c0, c1) = (co[r as usize] as usize, co[r as usize + 1] as usize);
            if c1 - c0 < 2 {
                continue;
            }
            let x: Vec<f64> = (c0..c1).map(|k| (ll[[k, 0]] - lon0) * kx).collect();
            let y: Vec<f64> = (c0..c1).map(|k| (ll[[k, 1]] - lat0) * ky).collect();
            let m = x.len();
            let mut ok_h: Vec<f64> = Vec::new();
            let mut ok_v: Vec<(f64, f64)> = Vec::new();
            for k in 0..m - 1 {
                let (dx, dy) = (x[k + 1] - x[k], y[k + 1] - y[k]);
                let l = dx.dhypot(dy);
                let (mx, my) = ((x[k] + x[k + 1]) / 2.0, (y[k] + y[k + 1]) / 2.0);
                length[[clip(mx, gx0, shape.0), clip(my, gy0, shape.1)]] += l;
                if l > 1.0 {
                    ok_h.push(dy.datan2(dx));
                    ok_v.push((x[k + 1], y[k + 1]));
                }
            }
            if ok_h.len() >= 2 {
                for j in 0..ok_h.len() - 1 {
                    let t = (np_mod(ok_h[j + 1] - ok_h[j] + pi, 2.0 * pi) - pi).abs();
                    let t = if t > min_turn { t * deg } else { 0.0 };
                    let (vx, vy) = ok_v[j];
                    bend[[clip(vx, gx0, shape.0), clip(vy, gy0, shape.1)]] += t;
                }
            }
        }
    }
    (bend.into_pyarray(py), length.into_pyarray(py))
}
