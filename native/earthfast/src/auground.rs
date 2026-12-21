//! Australia's ground rules on a block of samples (surface.classify, au_ground, lawns): red soil, sugarcane, the towns'
//! lawns and the vegetation palettes' ground cover. Every one of them is constant on the cells of a few coarse grids (the
//! palettes' 0.01 degree raster, the climate map's 0.1 degree one, the states' outlines), so nothing is looked up per
//! sample: AuPlan finds the cells a block meets from the least and greatest of its coordinates, looks each one up once,
//! and the callers read a sample's answer from its cell. A cell's edge is the first float past which the grid's own index
//! arithmetic changes (found by bisection: the index is monotone in the coordinate), so the split is exact.
use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::austates::AuStates;
use crate::dm::Dm;
use crate::landcover::koppen;

const NONE: u8 = 255;

/// dnp.interp of one point.
fn interp1(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    crate::dm::interp(&[x], xp, fp, None, None)[0]
}

/// (min, max) of the values (inf, -inf when there are none).
fn extent(v: &[f64]) -> (f64, f64) {
    const L: usize = 8;
    let (mut lo, mut hi) = ([f64::INFINITY; L], [f64::NEG_INFINITY; L]);
    let parts = v.chunks_exact(L);
    let rest = parts.remainder();
    for p in parts {
        for i in 0..L {
            lo[i] = if p[i] < lo[i] { p[i] } else { lo[i] };
            hi[i] = if p[i] > hi[i] { p[i] } else { hi[i] };
        }
    }
    for &x in rest {
        lo[0] = if x < lo[0] { x } else { lo[0] };
        hi[0] = if x > hi[0] { x } else { hi[0] };
    }
    (lo.iter().fold(f64::INFINITY, |m, &x| m.min(x)), hi.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x)))
}

/// The floats in (lo, hi] at which the monotone step function f takes a new value, ascending: f is constant from
/// each to the next.
fn steps(lo: f64, hi: f64, f: &dyn Fn(f64) -> i64, out: &mut Vec<f64>) {
    fn walk(lo: f64, flo: i64, hi: f64, fhi: i64, f: &dyn Fn(f64) -> i64, out: &mut Vec<f64>) {
        if flo == fhi {
            return;
        }
        let mid = lo + (hi - lo) / 2.0;
        if mid <= lo || mid >= hi {
            out.push(hi); // (neighbouring floats)
            return;
        }
        let fm = f(mid);
        walk(lo, flo, mid, fm, f, out);
        walk(mid, fm, hi, fhi, f, out);
    }
    walk(lo, f(lo), hi, f(hi), f, out);
}

/// The part of ascending edges t that x lies in.
#[inline(always)]
fn part(t: &[f64], x: f64) -> usize {
    t.iter().map(|&e| (x >= e) as usize).sum()
}

#[derive(Clone, Copy, PartialEq)]
pub enum Known {
    All,
    Nowhere,
    Mixed,
}

/// The sugarcane belt's numbers (surface.CANE_*): the coast's (lat, lon) knots, its latitudes, km inland, the north's corner.
#[derive(FromPyObject, Clone)]
pub struct Cane(Vec<f64>, Vec<f64>, (f64, f64), f64, (f64, f64));

impl Cane {
    /// surface.cane_belt at one point.
    fn at(&self, lat: f64, lon: f64) -> bool {
        if !(lat >= self.2 .0 && lat <= self.2 .1 && lon <= 154.0) {
            return false;
        }
        let km = (interp1(lat, &self.0, &self.1) - lon) * 111.32 * lat.to_radians().dcos();
        (km <= self.3 && km >= -10.0) || (lat > self.4 .0 && lon > self.4 .1)
    }

    /// Whether the whole box is cane country, none of it, or it takes a look at each sample (bounds with a margin).
    fn over(&self, la: (f64, f64), lo: (f64, f64)) -> Known {
        if la.1 < self.2 .0 || la.0 > self.2 .1 || lo.0 > 154.0 {
            return Known::Nowhere;
        }
        // (the coast's longitude falls all the way north, the cosine rises towards the equator)
        let (c0, c1) = (interp1(la.1, &self.0, &self.1), interp1(la.0, &self.0, &self.1));
        let (k0, k1) = (la.0.to_radians().dcos(), la.1.to_radians().dcos());
        let (d0, d1) = ((c0 - lo.1) * 111.32, (c1 - lo.0) * 111.32);
        let ends = [d0 * k0, d0 * k1, d1 * k0, d1 * k1];
        let (k_lo, k_hi) = extent(&ends);
        let e = 1e-6;
        let inside = la.0 >= self.2 .0 && la.1 <= self.2 .1 && lo.1 <= 154.0;
        if inside && ((k_hi < self.3 - e && k_lo > -10.0 + e) || (la.0 > self.4 .0 && lo.0 > self.4 .1)) {
            return Known::All;
        }
        let north = la.1 > self.4 .0 && lo.1 > self.4 .1;
        if !north && (k_lo > self.3 + e || k_hi < -10.0 - e) {
            return Known::Nowhere;
        }
        Known::Mixed
    }
}

/// A vegetation raster: grid, its north-west corner's lat and lon, its cell in degrees, and by class code the ground
/// material its palette asks for (255: none, the ground stays).
type Layer<'py> = (PyReadonlyArray2<'py, u8>, f64, f64, f64, Vec<u8>);

/// What Australia's ground rules say over the samples (lat, lon) it was made for.
#[pyclass(module = "earthfast", frozen)]
pub struct AuPlan {
    n: usize,
    lat_t: Vec<f64>,
    lon_t: Vec<f64>,
    cover: Vec<u8>,  // per cell: the palette's ground (NONE: as it is)
    green: Vec<bool>, // per cell: a climate with green lawns all year
    red: Vec<bool>,  // per cell: a red-soil climate
    pub states: Known,
    pub in_box: bool,
    pub cane: Known,
    belt: Cane,
    home: Py<AuStates>,
}

impl AuPlan {
    #[inline(always)]
    pub fn cell(&self, lat: f64, lon: f64) -> usize {
        if self.cover.len() == 1 {
            return 0;
        }
        part(&self.lat_t, lat) * (self.lon_t.len() + 1) + part(&self.lon_t, lon)
    }
    #[inline(always)]
    pub fn cover(&self, cell: usize) -> u8 {
        self.cover[cell]
    }
    #[inline(always)]
    pub fn green(&self, cell: usize) -> bool {
        self.green[cell]
    }
    pub fn cane_at(&self, lat: f64, lon: f64) -> bool {
        self.belt.at(lat, lon)
    }
    /// Per sample whether it lies in a state, asked only of those wanted; None where the plan knows it for all.
    pub fn state_mask(&self, py: Python<'_>, lat: &[f64], lon: &[f64], want: impl Fn(usize) -> bool + Send) -> Option<Vec<bool>> {
        if self.states != Known::Mixed {
            return None;
        }
        let home = self.home.get();
        Some(py.detach(|| home.inside_each(lat, lon, want)))
    }
}

#[pymethods]
impl AuPlan {
    /// The cells of the grids the samples meet: what was looked up, each once.
    #[getter]
    fn cells(&self) -> usize {
        self.cover.len()
    }
    /// The samples the plan was made for.
    #[getter]
    fn samples(&self) -> usize {
        self.n
    }
    /// "all" / "none": the outlines were settled for the whole block at once; "mixed": asked per sample.
    #[getter]
    fn states(&self) -> &'static str {
        match self.states {
            Known::All => "all",
            Known::Nowhere => "none",
            Known::Mixed => "mixed",
        }
    }
}

/// The plan of the samples lat, lon (any one shape), None where they lie wholly outside Australia's boxes. box_: (south,
/// west, north, east) climate.AU_BOX; climate, res: the climate map; green, red, savanna: surface's climates of green
/// lawns and of red soil, and the longitude its class 3 is red west of; layers: finest first; belt: surface's cane belt.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn au_plan(py: Python<'_>, states: Py<AuStates>, lat: PyReadonlyArrayDyn<f64>, lon: PyReadonlyArrayDyn<f64>,
               box_: (f64, f64, f64, f64), climate: PyReadonlyArray2<u8>, res: f64, green: Vec<u8>, red: Vec<u8>,
               savanna: f64, layers: Vec<Layer>, belt: Cane) -> PyResult<Option<AuPlan>> {
    let (Ok(la), Ok(lo)) = (lat.as_slice(), lon.as_slice()) else {
        return Err(PyValueError::new_err("au_plan: contiguous lat and lon"));
    };
    let climate = climate.as_array();
    if la.len() != lo.len() || climate.is_empty() || layers.iter().any(|l| l.4.len() != 256) {
        return Err(PyValueError::new_err("au_plan: lat and lon of one length, a climate map, 256 codes a layer"));
    }
    if la.is_empty() {
        return Ok(None);
    }
    let (y, x) = py.detach(|| (extent(la), extent(lo)));
    let home = states.get();
    let (sb, nb, wb, eb) = (box_.0.min(home.lat_box().0), box_.2.max(home.lat_box().1),
                            box_.1.min(home.lon_box().0), box_.3.max(home.lon_box().1));
    if y.1 < sb || y.0 > nb || x.1 < wb || x.0 > eb {
        return Ok(None);
    }
    let hit = |la: f64, lo: f64| la >= box_.0 && la <= box_.2 && lo >= box_.1 && lo <= box_.3;
    let in_box = (hit(y.0, x.0) && hit(y.1, x.1)) || la.iter().zip(lo).any(|(&a, &b)| hit(a, b));
    let (mut lat_t, mut lon_t) = (Vec::new(), Vec::new());
    steps(y.0, y.1, &|v| ((90.0 - v) / res) as i64, &mut lat_t);
    steps(x.0, x.1, &|v| ((v + 180.0) / res) as i64, &mut lon_t);
    steps(x.0, x.1, &|v| (v >= savanna) as i64, &mut lon_t);
    for l in &layers {
        steps(y.0, y.1, &|v| ((l.1 - v) / l.3).floor() as i64, &mut lat_t);
        steps(x.0, x.1, &|v| ((v - l.2) / l.3).floor() as i64, &mut lon_t);
    }
    for t in [&mut lat_t, &mut lon_t] {
        t.sort_unstable_by(f64::total_cmp);
        t.dedup();
    }
    let grids: Vec<ArrayView2<u8>> = layers.iter().map(|l| l.0.as_array()).collect();
    let n = (lat_t.len() + 1) * (lon_t.len() + 1);
    let (mut cover, mut gr, mut rd) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for &cy in std::iter::once(&y.0).chain(&lat_t) {
        for &cx in std::iter::once(&x.0).chain(&lon_t) {
            let k = koppen(climate, cy, cx, res);
            gr.push(green.contains(&k));
            rd.push(red.contains(&k) || (k == 3 && cx < savanna));
            let mut c = NONE;
            for (l, g) in layers.iter().zip(&grids) {
                let (j, i) = (((l.1 - cy) / l.3).floor(), ((cx - l.2) / l.3).floor());
                if j < 0.0 || i < 0.0 || j >= g.nrows() as f64 || i >= g.ncols() as f64 {
                    continue;
                }
                let code = g[[j as usize, i as usize]];
                if code > 0 {
                    c = l.4[code as usize]; // (a class with no palette, cleared land, still ends the search)
                    break;
                }
            }
            cover.push(c);
        }
    }
    let known = home.over(y, x);
    let cane = belt.over(y, x);
    Ok(Some(AuPlan { n: la.len(), lat_t, lon_t, cover, green: gr, red: rd, states: known, in_box, cane, belt, home: states }))
}

/// surface.au_ground: idx with its bare samples (the two materials bare) made red where the plan's climates and states say;
/// None where nothing changes. gate(): whether the block's middle lies in a state, asked only when a border crosses it.
#[pyfunction]
pub fn au_red_ground<'py>(py: Python<'py>, plan: &AuPlan, idx: PyReadonlyArray2<'py, u8>, lat: PyReadonlyArray2<'py, f64>,
                          lon: PyReadonlyArray2<'py, f64>, bare: (u8, u8), red: u8, gate: &Bound<'py, PyAny>)
                          -> PyResult<Option<Bound<'py, PyArray2<u8>>>> {
    let (Ok(la), Ok(lo), Ok(src)) = (lat.as_slice(), lon.as_slice(), idx.as_slice()) else {
        return Err(PyValueError::new_err("au_red_ground: contiguous arrays"));
    };
    if la.len() != src.len() || lo.len() != src.len() || plan.n != src.len() {
        return Err(PyValueError::new_err("au_red_ground: a position per sample, those the plan was made for"));
    }
    if plan.states == Known::Nowhere || !plan.red.iter().any(|&r| r)
        || (plan.states == Known::Mixed && !gate.call0()?.extract::<bool>()?) {
        return Ok(None);
    }
    let is_bare = |m: u8| (m == bare.0) | (m == bare.1);
    let home = plan.state_mask(py, la, lo, |k| is_bare(src[k]));
    let out = py.detach(|| {
        let mut any = false;
        let v: Vec<u8> = if home.is_none() && plan.red.len() == 1 {
            any = src.iter().any(|&m| is_bare(m));
            src.iter().map(|&m| if is_bare(m) { red } else { m }).collect()
        } else {
            src.iter().enumerate().map(|(k, &m)| {
                if is_bare(m) && plan.red[plan.cell(la[k], lo[k])] && home.as_ref().is_none_or(|h| h[k]) {
                    any = true;
                    red
                } else {
                    m
                }
            }).collect()
        };
        any.then_some(v)
    });
    let dim = idx.as_array().raw_dim();
    Ok(out.map(|v| numpy::ndarray::Array2::from_shape_vec(dim, v).expect("a value per sample").into_pyarray(py)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_the_exact_changes() {
        let f = |v: f64| ((-8.99 - v) / 0.01).floor() as i64;
        let (lo, hi) = (-27.4634, -27.4387);
        let mut t = Vec::new();
        steps(lo, hi, &f, &mut t);
        assert_eq!(t.len() as i64, f(lo) - f(hi));
        for e in t {
            assert_eq!(f(e.next_down()), f(e) + 1); // (the float before belongs to the next cell south)
        }
    }

    #[test]
    fn extent_reads_every_value() {
        for n in [1usize, 7, 8, 9, 31] {
            let v: Vec<f64> = (0..n).map(|i| ((i * 7) % n) as f64).collect();
            assert_eq!(extent(&v), (0.0, (0..n).map(|i| (i * 7) % n).max().unwrap() as f64));
        }
    }
}
