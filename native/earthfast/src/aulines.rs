//! Australian road scenery's distance tests (auroadside.rs, kantstolpar): motesfri._distance's numpy
//! broadcast per point and segment (the squared length floored at 1e-12, the clipped projection, np.hypot of
//! p - (a + t ab)), bit for bit, in loops instead of one (points x segments) array per line.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use numpy::ndarray::ArrayView2;
use pyo3::prelude::*;

use crate::dm::Dm;

/// (distance, t, l2) of (px, py) to the segment a + t ab, numpy's order of operations.
#[inline]
pub(crate) fn seg(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> (f64, f64, f64) {
    let (dx, dy) = (bx - ax, by - ay);
    let l2 = (dx * dx + dy * dy).max(1e-12);
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    ((px - (ax + t * dx)).dhypot(py - (ay + t * dy)), t, l2)
}

/// motesfri._distance for one point: the least over the polyline's segments (inf for fewer than 2 points).
#[inline]
fn line_min(l: &ArrayView2<f64>, px: f64, py: f64) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..l.nrows().saturating_sub(1) {
        let d = seg(l[[i, 0]], l[[i, 1]], l[[i + 1, 0]], l[[i + 1, 1]], px, py).0;
        best = best.min(d);
    }
    best
}

/// motesfri._distance(points, line): each point's (n, 2) distance to the polyline line (k >= 2, 2).
#[pyfunction]
pub fn line_dists<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>, line: PyReadonlyArray2<'py, f64>)
                       -> Bound<'py, PyArray1<f64>> {
    let (p, l) = (points.as_array(), line.as_array());
    let v: Vec<f64> = (0..p.nrows()).map(|i| line_min(&l, p[[i, 0]], p[[i, 1]])).collect();
    v.into_pyarray(py)
}

/// Per point (n, 2): farther than reaches[j] from every polyline lines[j], and farther than rail_reach from every
/// segment of rails (m, 4: x1 y1 x2 y2), as kantstolpar's `motesfri._distance(q, line) > reach` tests.
#[pyfunction]
pub fn lines_clear<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>, lines: Vec<PyReadonlyArray2<'py, f64>>,
                        reaches: Vec<f64>, rails: PyReadonlyArray2<'py, f64>, rail_reach: f64)
                        -> PyResult<Bound<'py, PyArray1<bool>>> {
    if lines.len() != reaches.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("lines_clear: a reach per line"));
    }
    let (p, r) = (points.as_array(), rails.as_array());
    let lv: Vec<ArrayView2<f64>> = lines.iter().map(|l| l.as_array()).collect();
    let v: Vec<bool> = (0..p.nrows()).map(|i| {
        let (px, py) = (p[[i, 0]], p[[i, 1]]);
        lv.iter().zip(&reaches).all(|(l, &reach)| line_min(l, px, py) > reach)
            && (0..r.nrows()).all(|k| seg(r[[k, 0]], r[[k, 1]], r[[k, 2]], r[[k, 3]], px, py).0 > rail_reach)
    }).collect();
    Ok(v.into_pyarray(py))
}
