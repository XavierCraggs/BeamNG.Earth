//! Australian houses (server/buildings.py): what a detached house has besides its walls and roof (soffits, fascia,
//! gutters, downpipes, solar panels, whirlybirds, window hoods, a carport or a water tank), what is under a raised one
//! (AuRaised: stumps, battens, a masonry base, the front stair), a shop's footpath awning, and, once the tile's houses are placed, the side and rear fences and the carports' room (AuLots). Python decides
//! which a house has (Spec.qld, Spec.awn) and names the materials; a house is one call here, drawn straight into its mesh.
use numpy::ndarray::ArrayView2;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::aubuild::{py_floordiv, rect_hits_view};
use crate::bldmesh::{area2, flat_f64, h01, mat_of, rows, BldMesh, Mat};
use crate::dm::{lstsq, Dm};
use crate::roadnet::pyfloat::py_round;
use crate::{hash_text, oriented_box_pts, py_hypot};

type P2 = [f64; 2];
type P3 = [f64; 3];
type Uv = [[f64; 2]; 4];

const PI: f64 = std::f64::consts::PI;
const RAKE_M: f64 = 0.3; // a gable end's overhang
const FASCIA_H: f64 = 0.2;
const GUTTER_M: f64 = 0.12; // the gutter box: this wide and tall
const PIPE_W: f64 = 0.09;
const ROOF_M: f64 = 0.95; // m per repeat of the Colorbond sheet (buildings.ROOF_UV_M_OF)
const SIDING_M: f64 = 3.0;
const COLORBOND: &str = "bne_bld_roof_colorbond";
const WHITE: &str = "bne_bld_fac_white";
/// A plain texel of the facade sheet.
const FLAT: Uv = [[0.002, 0.995], [0.012, 0.995], [0.012, 0.999], [0.002, 0.999]];
const UP: P3 = [0.0, 0.0, 1.0];
const DOWN: P3 = [0.0, 0.0, -1.0];

// solar: a panel, the gap, standing off the roof, set back from its edges; panels per array (by the face's area); a face
// is a candidate if its normal's horizontal part points this far north (1 = due north)
const SOLAR_W: f64 = 1.0;
const SOLAR_L: f64 = 1.7;
const SOLAR_GAP: f64 = 0.04;
const SOLAR_PROUD: f64 = 0.04;
const SOLAR_SETBACK: f64 = 0.3;
const SOLAR_N: (i64, i64) = (6, 20);
const SOLAR_NORTH_MIN: f64 = 0.3;
const WHIRLY: (f64, f64, usize) = (0.15, 0.35, 8); // radius, height, sides
/// A carport: width, length, height, fall, the room it keeps from the neighbours.
const CARPORT: (f64, f64, f64, f64, f64) = (3.0, 6.0, 2.4, 0.2, 1.0);
const CARPORT_SHARE: f64 = 0.30; // of the houses with room
const CARPORT_ROAD_M: f64 = 1.0; // from a road's edge
// window hoods: projection, fall, the hood's top over the floor, most per house
const HOOD_OUT: f64 = 0.5;
const HOOD_DROP: f64 = 0.3;
const HOOD_Z: f64 = 2.65;
const HOOD_MAX: usize = 4;
const TANK_D: (f64, f64) = (2.5, 3.5);
const TANK_H: f64 = 2.0;
const TANK_SIDES: usize = 12;
// a footpath awning: over the ground, fall per m of depth, post spacing, its colours (buildings.QLD_METAL's)
const AWN_CLEAR: f64 = 3.0;
const AWN_FALL: f64 = 0.10;
const AWN_POST_M: f64 = 3.6;
const AWN_COLOURS: [i64; 5] = [0, 1, 2, 3, 7];
// fences: a panel, its height, clear of a road's edge; the side boundary from the walls, the back one behind the house, how
// far back a side fence runs from the front building line
const FENCE_SEG_M: f64 = 5.4;
const FENCE_H: f64 = 1.8;
const FENCE_CLEAR_M: f64 = 2.0;
const SIDE_GAP_M: f64 = 1.5;
const REAR_M: f64 = 6.0;
const SIDE_MAX_M: f64 = 24.0;
const NEAR_M: f64 = 40.0; // a building whose centre is farther than this from a piece is not in its way

/// p + v m
fn off(p: P2, v: P2, m: f64) -> P2 {
    [p[0] + v[0] * m, p[1] + v[1] * m]
}

fn neg(v: P2) -> P2 {
    [-v[0], -v[1]]
}

fn p3(p: P2, z: f64) -> P3 {
    [p[0], p[1], z]
}

fn flat(v: P2) -> P3 {
    [v[0], v[1], 0.0]
}

/// Whether the winding with these two diagonals (or edges) faces away from hint.
fn away(u: P3, v: P3, h: P3) -> bool {
    ((u[1] * v[2] - u[2] * v[1]) * h[0] + (u[2] * v[0] - u[0] * v[2]) * h[1]) + (u[0] * v[1] - u[1] * v[0]) * h[2] < 0.0
}

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// A quad facing hint (the corners reversed if they wind the other way).
fn quad(m: &mut BldMesh, mut p: [P3; 4], hint: P3, mut uv: Uv, mat: Mat) {
    if away(sub(p[2], p[0]), sub(p[3], p[1]), hint) {
        p.reverse();
        uv.reverse();
    }
    m.put_quad(p, uv, mat);
}

fn tri(m: &mut BldMesh, mut p: [P3; 3], hint: P3, mut uv: [[f64; 2]; 3], mat: Mat) {
    if away(sub(p[1], p[0]), sub(p[2], p[0]), hint) {
        p.reverse();
        uv.reverse();
    }
    m.put_tri(p, uv, mat);
}

/// The four sides of a thin upright box (a post, a pipe) in a plain texel.
fn prism(m: &mut BldMesh, c: P2, u: P2, h: f64, z0: f64, z1: f64, mat: Mat) {
    box_sides(m, c, u, h, z0, z1, FLAT, mat);
}

/// The ground near a house: a plane fitted to its corners', or level where that is not known.
struct Ground { coef: [f64; 3], c: P2, lo: f64, hi: f64 }

impl Ground {
    /// level: the height where the corners' ground (spec.gring) is not known.
    fn of(spec: &Bound<'_, PyAny>, gmin: f64, gmax: f64, level: f64) -> PyResult<Ground> {
        let (lo, hi) = (gmin - 1.5, gmax + 1.0);
        let level = Ground { coef: [level, 0.0, 0.0], c: [0.0; 2], lo: level, hi: level };
        let g = spec.getattr("gring")?;
        if g.is_none() {
            return Ok(level);
        }
        let (r, g) = (rows::<2>(&spec.getattr("ring")?)?, flat_f64(&g)?);
        if g.len() != r.len() || r.len() < 3 {
            return Ok(level);
        }
        let c = mean(&r);
        let a: Vec<[f64; 3]> = r.iter().map(|p| [1.0, p[0] - c[0], p[1] - c[1]]).collect();
        // (dnp.lstsq's: the columns scaled to unit length)
        let scale: [f64; 3] = std::array::from_fn(|k| {
            let s = a.iter().fold(0.0, |s, r| s + r[k] * r[k]).sqrt();
            if s > 0.0 { s } else { 1.0 }
        });
        let scaled = a.iter().flat_map(|r| [r[0] / scale[0], r[1] / scale[1], r[2] / scale[2]]).collect();
        let coef = match lstsq(scaled, r.len(), 3, g.clone(), 1, 1e-10) {
            Some(x) => [x[0] / scale[0], x[1] / scale[1], x[2] / scale[2]],
            None => { // (corners on one line: dnp's minimum-norm plane)
                let py = spec.py();
                let a: Vec<Vec<f64>> = a.iter().map(|r| r.to_vec()).collect();
                py.import("dnp")?.call_method1("lstsq", (a, g))?.get_item(0)?.extract()?
            }
        };
        Ok(Ground { coef, c, lo, hi })
    }
    fn at(&self, p: P2) -> f64 {
        let z = self.coef[0] + self.coef[1] * (p[0] - self.c[0]) + self.coef[2] * (p[1] - self.c[1]);
        let z = if self.lo > z { self.lo } else { z };
        if self.hi < z { self.hi } else { z }
    }
}

fn mean(r: &[P2]) -> P2 {
    let s = r[1..].iter().fold(r[0], |s, p| [s[0] + p[0], s[1] + p[1]]);
    [s[0] / r.len() as f64, s[1] / r.len() as f64]
}

/// buildings.oriented_box: (centre, axis along the long side, half length, half width).
fn oriented_box(ring: &[P2]) -> PyResult<(P2, P2, f64, f64)> {
    let pts: Vec<(f64, f64)> = ring.iter().map(|p| (p[0], p[1])).collect();
    let (ux, uy, vx, vy, amin, amax, bmin, bmax) = oriented_box_pts(&pts)
        .ok_or_else(|| PyValueError::new_err("oriented_box: a ring without an edge"))?;
    let (sa, sb) = (amax + amin, bmax + bmin);
    let c = [ux * sa / 2.0 + vx * sb / 2.0, uy * sa / 2.0 + vy * sb / 2.0];
    let (hl, hw) = ((amax - amin) / 2.0, (bmax - bmin) / 2.0);
    Ok(if hw > hl { (c, [vx, vy], hw, hl) } else { (c, [ux, uy], hl, hw) })
}

/// Corner names (c + u s) + v t at a height.
struct Roof {
    c: P2, u: P2, v: P2, hl: f64, hw: f64,
    th: f64, tn: f64,
    hl2: f64, hw2: f64, // the roof's half sizes: the walls' with its overhangs
    ze: f64, zr: f64,   // the eave edge's and the ridge's heights
    gabled: bool,
}

impl Roof {
    fn at(&self, s: f64, t: f64, z: f64) -> P3 {
        [self.c[0] + self.u[0] * s + self.v[0] * t, self.c[1] + self.u[1] * s + self.v[1] * t, z]
    }
}

/// One house as it is drawn: its mesh, seed and materials.
struct House<'a, 'py> { m: &'a mut BldMesh, seed: String, looks: &'a Bound<'py, PyAny>, tint: Option<i64> }

impl House<'_, '_> {
    fn hash(&self, tag: &str) -> f64 {
        h01(&self.seed, tag, None)
    }
    fn look(&self, name: &str) -> PyResult<Mat> {
        mat_of(&self.looks.get_item(name)?)
    }
    /// One of three quiet Colorbond colours (Surfmist, Shale Grey, Classic Cream) for the trim of a tiled roof.
    fn trim(&self) -> i64 {
        self.tint.unwrap_or_else(|| [1, 2, 7][(self.hash("qgut") * 3.0) as usize])
    }
    fn sheet(&self, colour: i64) -> PyResult<Mat> {
        self.look(&format!("{COLORBOND}|q{colour}"))
    }

    /// Soffit under the eaves, fascia on the eaves and the rakes, gutters on the eaves, the downpipes (sig: the long
    /// wall they run down, +1 / -1 along v; sites: where along it).
    fn eaves(&mut self, r: &Roof, g: &Ground, sig: f64, sites: &[f64]) -> PyResult<()> {
        let gutter = self.look(&format!("qtrim|{}", self.trim()))?;
        let fascia = match self.tint {
            Some(_) => gutter,
            None => self.look([WHITE, "bne_bld_fac_cream"][(self.hash("qfas") * 2.0) as usize])?,
        };
        let soffit = self.look([WHITE, "bne_bld_fac_cream", "bne_bld_fac_grey"][(self.hash("qsoff") * 3.0) as usize])?;
        let (hl, hw, hl2, hw2, ze) = (r.hl, r.hw, r.hl2, r.hw2, r.ze);
        let at = |p: P2, z: f64| r.at(p[0], p[1], z);
        let zf = ze - FASCIA_H + 0.02; // the fascia's foot, the soffit's height
        let outer = [[-hl2, -hw2], [hl2, -hw2], [hl2, hw2], [-hl2, hw2]];
        let inner = [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]];
        let normal = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
        let m = &mut *self.m;
        for i in (0..4).step_by(if r.gabled { 2 } else { 1 }) {
            let j = (i + 1) % 4;
            let (a, b, n) = (outer[i], outer[j], normal[i]);
            // (a gable's are rectangles to the rake's end: the soffit runs under the corner)
            let (ia, ib) = if r.gabled { ([a[0], inner[i][1]], [b[0], inner[j][1]]) } else { (inner[i], inner[j]) };
            quad(m, [at(a, zf), at(ia, zf), at(ib, zf), at(b, zf)], DOWN, FLAT, soffit);
            let nrm = [r.u[0] * n[0] + r.v[0] * n[1], r.u[1] * n[0] + r.v[1] * n[1], 0.0];
            quad(m, [at(a, zf), at(b, zf), at(b, ze + 0.02), at(a, ze + 0.02)], nrm, FLAT, fascia);
            let n2 = [n[0] * GUTTER_M, n[1] * GUTTER_M];
            let (qa, qb) = ([a[0] + n2[0], a[1] + n2[1]], [b[0] + n2[0], b[1] + n2[1]]);
            let (z0, z1) = (ze - GUTTER_M, ze);
            quad(m, [at(qa, z0), at(qb, z0), at(qb, z1), at(qa, z1)], nrm, FLAT, gutter);
            quad(m, [at(a, z1), at(qa, z1), at(qb, z1), at(b, z1)], UP, FLAT, gutter);
            quad(m, [at(a, z0), at(qa, z0), at(qb, z0), at(b, z0)], DOWN, FLAT, gutter);
        }
        if r.gabled { // the rake boards, up each slope of both gable ends
            for sg in [1.0, -1.0] {
                for (t0, t1) in [(-hw2, 0.0), (0.0, hw2)] {
                    let z = |t: f64| ze + (hw2 - t.abs()) * r.tn + 0.02;
                    let s = sg * hl2;
                    quad(m, [r.at(s, t0, z(t0) - FASCIA_H), r.at(s, t1, z(t1) - FASCIA_H), r.at(s, t1, z(t1)), r.at(s, t0, z(t0))],
                         flat([r.u[0] * sg, r.u[1] * sg]), FLAT, fascia);
                }
            }
        }
        for &s in sites {
            let d = hw + 0.065;
            let p: P2 = std::array::from_fn(|k| r.c[k] + r.u[k] * s + r.v[k] * sig * d);
            prism(m, p, r.u, PIPE_W / 2.0, g.at(p) - 0.05, zf, gutter);
            let (ta, tb) = (sig * hw, sig * (hw2 + 0.05)); // the offset under the soffit, wall to the gutter's outlet
            let zs = zf - PIPE_W;
            let (s0, s1) = (s - PIPE_W / 2.0, s + PIPE_W / 2.0);
            quad(m, [r.at(s0, ta, zs), r.at(s1, ta, zs), r.at(s1, tb, zs), r.at(s0, tb, zs)], DOWN, FLAT, gutter);
            for sx in [-1.0, 1.0] {
                let e = s + sx * PIPE_W / 2.0;
                quad(m, [r.at(e, ta, zs), r.at(e, tb, zs), r.at(e, tb, zf), r.at(e, ta, zf)],
                     flat([r.u[0] * sx, r.u[1] * sx]), FLAT, gutter);
            }
        }
        Ok(())
    }

    /// A rectangular array of panels on the long roof face closest to north (never one facing south).
    fn solar(&mut self, r: &Roof) -> PyResult<()> {
        let sg = if r.v[1] >= SOLAR_NORTH_MIN { 1.0 } else { -1.0 };
        if sg * r.v[1] < SOLAR_NORTH_MIN {
            return Ok(());
        }
        let (cs, sn) = (r.th.dcos(), r.th.dsin());
        let slope = r.hw2 / cs;
        let area = (if r.gabled { 2.0 * r.hl2 } else { r.hl2 + (r.hl2 - r.hw2).max(0.0) }) * slope;
        let target = ((area / 4.4 * (0.75 + 0.25 * self.hash("qsolarn"))).round_ties_even() as i64).clamp(SOLAR_N.0, SOLAR_N.1);
        // the rows that fit up the slope: (foot, head, panels that fit across)
        let (mut fit, mut y): (Vec<(f64, f64, i64)>, f64) = (vec![], SOLAR_SETBACK);
        while y + SOLAR_L <= slope - SOLAR_SETBACK + 1e-9 {
            let y1 = y + SOLAR_L;
            // (a hip's line limits the top row)
            let half = if r.gabled { r.hl2 - SOLAR_SETBACK } else { r.hl2 - y1 * cs - SOLAR_SETBACK * 1.42 };
            let n = if half > 0.0 { py_floordiv(2.0 * half + SOLAR_GAP, SOLAR_W + SOLAR_GAP) as i64 } else { 0 };
            fit.push((y, y1, n));
            y = y1 + SOLAR_GAP;
        }
        let (mut pick, mut across): (Option<(i64, i64)>, i64) = (None, i64::MAX);
        for (n, f) in (1..).zip(&fit) {
            across = across.min(f.2);
            let c = across.min(SOLAR_N.1 / n).min((target + n - 1) / n);
            if c >= 1 && pick.is_none_or(|p| ((n * c - target).abs(), -c) < ((p.0 * p.1 - target).abs(), -p.1)) {
                pick = Some((n, c));
            }
        }
        let Some((n, c)) = pick.filter(|p| p.0 * p.1 >= SOLAR_N.0) else { return Ok(()) };
        let nrm = [r.v[0] * sg * sn, r.v[1] * sg * sn, cs];
        let p = |s: f64, y: f64, off: f64| {
            let q = r.at(s, sg * (r.hw2 - y * cs), r.ze + y * sn);
            [q[0] + nrm[0] * off, q[1] + nrm[1] * off, q[2] + nrm[2] * off]
        };
        let (frame, cell) = (self.look("qsolar_frame")?, self.look("qsolar_cell")?);
        const INSET: f64 = 0.04;
        for &(y0, y1, _) in &fit[..n as usize] {
            for j in 0..c {
                let s0 = (j as f64 - c as f64 / 2.0) * (SOLAR_W + SOLAR_GAP) + SOLAR_GAP / 2.0;
                let s1 = s0 + SOLAR_W;
                let mut pane = |s0: f64, s1: f64, y0: f64, y1: f64, o: f64, mat: Mat|
                    quad(self.m, [p(s0, y0, o), p(s1, y0, o), p(s1, y1, o), p(s0, y1, o)], nrm, FLAT, mat);
                pane(s0, s1, y0, y1, SOLAR_PROUD, frame);
                pane(s0 + INSET, s1 - INSET, y0 + INSET, y1 - INSET, SOLAR_PROUD + 0.005, cell);
            }
        }
        Ok(())
    }

    /// 1-2 turbine vents on the ridge: an 8-sided silver cylinder and its lid.
    fn whirly(&mut self, r: &Roof, n: i64) -> PyResult<()> {
        let (rad, high, sides) = WHIRLY;
        let room = ((if r.gabled { r.hl2 } else { (r.hl2 - r.hw2).max(0.0) }) - 0.6).max(0.0);
        let w1 = self.hash("qw1");
        let pos = if n >= 2 && room >= 1.3 {
            vec![-(0.4 + 0.2 * w1) * room, (0.4 + 0.2 * self.hash("qw2")) * room]
        } else {
            vec![(w1 - 0.5) * room]
        };
        let mat = self.look("qwhirly")?;
        let z0 = r.zr - 0.07;
        let z1 = z0 + high;
        let arc = 2.0 * PI * rad / sides as f64;
        for s in pos {
            let pts: Vec<P2> = (0..=sides).map(|k| {
                let a = 2.0 * PI * k as f64 / sides as f64;
                [s + rad * a.dcos(), rad * a.dsin()]
            }).collect();
            for k in 0..sides {
                let (a, b) = (pts[k], pts[k + 1]);
                let (ua, ub) = (k as f64 * arc / 1.5, (k + 1) as f64 * arc / 1.5);
                self.m.put_quad([r.at(a[0], a[1], z0), r.at(b[0], b[1], z0), r.at(b[0], b[1], z1), r.at(a[0], a[1], z1)],
                                [[ua, z0 / 1.5], [ub, z0 / 1.5], [ub, z1 / 1.5], [ua, z1 / 1.5]], mat);
            }
            let top: Vec<P3> = pts[..sides].iter().map(|p| r.at(p[0], p[1], z1)).collect();
            let uv: Vec<P2> = pts[..sides].iter().map(|p| [0.5 + p[1] / 0.3, 0.5 + (p[0] - s) / 0.3]).collect();
            self.m.put_poly(&top, &uv, mat, None);
        }
        Ok(())
    }

    /// Small skillion hoods over the front wall's ground-floor windows, at the walls kernel's bay spacing (bay), clear of the
    /// door (sd m along the wall) and the corners: metal or striped canvas. a, b: the wall's ends.
    fn hoods(&mut self, a: P2, b: P2, sd: Option<f64>, shaded: bool, bay: f64, floor_z: f64) -> PyResult<()> {
        let Wall { a, d, l, out } = Wall::of(&[a, b], 0);
        if l < 3.0 || shaded && l >= 4.0 { // (a verandah shades its windows)
            return Ok(());
        }
        let n = (l / bay).round_ties_even().max(1.0);
        let bw = l / n;
        let at: Vec<f64> = (0..n as usize).map(|i| (i as f64 + 0.5) * bw).filter(|&x| {
            (0.9..=l - 0.9).contains(&x) && sd.is_none_or(|s| (x - s).abs() >= 0.75 + 1.05 / 2.0 + 0.2)
        }).take(HOOD_MAX).collect();
        let w = (1.2 + 0.6 * self.hash("qawnw")).min(bw - 0.4);
        if at.is_empty() || w < 1.0 {
            return Ok(());
        }
        let metal = self.hash("qawnk") < 0.5;
        let mat = if metal { self.sheet(self.trim())? } else { self.look(&format!("qawn|{}", (self.hash("qawnc") * 3.0) as i64))? };
        let zt = floor_z + HOOD_Z;
        let zl = zt - HOOD_DROP;
        let sl = py_hypot(HOOD_OUT, HOOD_DROP);
        let up = [out[0] * HOOD_DROP, out[1] * HOOD_DROP, HOOD_OUT];
        let uv = if metal {
            [[0.0, 0.0], [w / ROOF_M, 0.0], [w / ROOF_M, sl / ROOF_M], [0.0, sl / ROOF_M]]
        } else {
            [[0.0, 0.0], [0.0, w / SIDING_M], [sl / SIDING_M, w / SIDING_M], [sl / SIDING_M, 0.0]]
        };
        for x in at {
            let p = off(off(a, d, x), out, 0.02);
            let w0 = [p[0] - d[0] * w / 2.0, p[1] - d[1] * w / 2.0];
            let w1 = [p[0] + d[0] * w / 2.0, p[1] + d[1] * w / 2.0];
            let (f0, f1) = (off(w0, out, HOOD_OUT), off(w1, out, HOOD_OUT));
            quad(self.m, [p3(w0, zt), p3(w1, zt), p3(f1, zl), p3(f0, zl)], up, uv, mat);
            for (w, f, sg) in [(w0, f0, -1.0), (w1, f1, 1.0)] {
                tri(self.m, [p3(w, zt), p3(w, zl), p3(f, zl)], flat([d[0] * sg, d[1] * sg]),
                    [[0.0, 0.0], [0.0, 0.3 / ROOF_M], [HOOD_OUT / ROOF_M, 0.3 / ROOF_M]], mat);
            }
        }
        Ok(())
    }

    /// A carport leaning on the house's side wall from corner a (s along its width, t along its length): a Colorbond
    /// skillion roof falling away from the house, on four thin posts (the two by the wall show two faces).
    fn carport(&mut self, a: P2, s: P2, t: P2, z_eave: f64, g: &Ground) -> PyResult<()> {
        let (w, l, high, fall, _) = CARPORT;
        let (b, d) = (off(a, s, w), off(a, t, l));
        let c = off(b, t, l);
        let top = [a, b, c, d].map(|p| g.at(p)).into_iter().fold(f64::NEG_INFINITY, f64::max);
        let zh = (top + high).min(z_eave - 0.75);
        if zh - top < 2.0 {
            return Ok(());
        }
        let roof = self.sheet(self.trim())?;
        let zo = zh - fall; // the outer edge's underside; the slab is 0.1 m thick
        let sl = py_hypot(w, fall);
        let uv = [[0.0, 0.0], [sl / ROOF_M, 0.0], [sl / ROOF_M, l / ROOF_M], [0.0, l / ROOF_M]];
        let post = self.look(WHITE)?;
        let m = &mut *self.m;
        quad(m, [p3(a, zh + 0.1), p3(b, zo + 0.1), p3(c, zo + 0.1), p3(d, zh + 0.1)], UP, uv, roof);
        quad(m, [p3(a, zh), p3(b, zo), p3(c, zo), p3(d, zh)], DOWN, uv, roof);
        quad(m, [p3(b, zo), p3(c, zo), p3(c, zo + 0.1), p3(b, zo + 0.1)], flat(s), uv, roof);
        let inset = |p: P2, ks: f64, kt: f64| off(off(p, s, ks * 0.12), t, kt * 0.12);
        for p in [inset(b, -1.0, 1.0), inset(c, -1.0, -1.0)] { // the outer posts: four sides
            prism(m, p, s, 0.05, g.at(p) - 0.1, zh - fall, post);
        }
        for (p, side) in [(inset(a, 1.0, 1.0), neg(t)), (inset(d, 1.0, -1.0), t)] { // by the wall: the two faces seen
            let z0 = g.at(p) - 0.1;
            for n in [s, side] {
                let w = [-n[1], n[0]];
                let q = off(p, n, 0.05);
                let (q0, q1) = (off(q, w, -0.05), off(q, w, 0.05));
                quad(m, [p3(q0, z0), p3(q1, z0), p3(q1, zh), p3(q0, zh)], flat(n), FLAT, post);
            }
        }
        Ok(())
    }

    /// A round corrugated tank (Colorbond, ribs round it) beside the house, by the first downpipe.
    fn tank(&mut self, r: &Roof, g: &Ground, sig: f64, site: f64) -> PyResult<()> {
        let rad = (TANK_D.0 + (TANK_D.1 - TANK_D.0) * self.hash("qtankd")) / 2.0;
        let d = r.hw + 0.4 + rad;
        let c: P2 = std::array::from_fn(|k| r.c[k] + r.u[k] * site + r.v[k] * sig * d);
        let mat = self.sheet(self.tint.unwrap_or_else(|| [1, 2, 3, 12][(self.hash("qtankc") * 4.0) as usize]))?;
        let (z0, z1) = (g.at(c) - 0.3, g.at(c) + TANK_H);
        let pts: Vec<P2> = (0..TANK_SIDES).map(|i| {
            let a = 2.0 * PI * i as f64 / TANK_SIDES as f64;
            [c[0] + rad * a.dcos(), c[1] + rad * a.dsin()]
        }).collect();
        let arc = 2.0 * PI * rad / TANK_SIDES as f64;
        for i in 0..TANK_SIDES {
            let (a, b) = (pts[i], pts[(i + 1) % TANK_SIDES]);
            let (va, vb) = (i as f64 * arc / ROOF_M, (i + 1) as f64 * arc / ROOF_M);
            self.m.put_quad([p3(a, z0), p3(b, z0), p3(b, z1), p3(a, z1)],
                            [[z0 / ROOF_M, va], [z0 / ROOF_M, vb], [z1 / ROOF_M, vb], [z1 / ROOF_M, va]], mat);
        }
        let top: Vec<P3> = pts.iter().map(|&p| p3(p, z1)).collect();
        let uv: Vec<P2> = pts.iter().map(|p| [p[0] / ROOF_M, p[1] / ROOF_M]).collect();
        self.m.put_poly(&top, &uv, mat, None);
        Ok(())
    }
}

/// The Colorbond colour the trim takes ("..colorbond|q<n>"), None for a tile roof: fascia white / cream.
fn tint(spec: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    let name: String = spec.getattr("roof_mat")?.extract()?;
    Ok(name.strip_prefix(COLORBOND).and_then(|k| k.strip_prefix("|q")).and_then(|k| k.parse().ok()))
}

/// What a Queensland house (spec, its walls' ring) has besides its walls and roof, in the near mesh m. pitch: the roof's
/// degrees; bay: m between the front wall's windows; raised: a raised house's own, or None.
#[pyfunction]
#[pyo3(signature = (m, spec, ring, z_eave, gmin, gmax, pitch, bay, looks, raised=None))]
#[allow(clippy::too_many_arguments)]
pub fn au_house_extras(m: &Bound<'_, BldMesh>, spec: &Bound<'_, PyAny>, ring: PyReadonlyArray2<'_, f64>, z_eave: f64, gmin: f64,
                       gmax: f64, pitch: f64, bay: f64, looks: &Bound<'_, PyAny>, raised: Option<&Bound<'_, AuRaised>>) -> PyResult<()> {
    let ring = ring_of(&ring);
    let q = spec.getattr("qld")?;
    let q = q.cast::<PyDict>()?;
    let get = |k: &str| q.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("Spec.qld without {k}")));
    let gabled = spec.getattr("roof")?.extract::<String>()? == "gabled";
    let (c, u, hl, hw) = oriented_box(&ring)?;
    let eave: f64 = get("eave")?.extract()?;
    let th = pitch * (PI / 180.0);
    let tn = th.dtan();
    let (hl2, hw2) = (hl + if gabled { RAKE_M } else { eave }, hw + eave);
    let ze = z_eave - eave * tn;
    let r = Roof { c, u, v: [-u[1], u[0]], hl, hw, th, tn, hl2, hw2, ze, zr: ze + hw2 * tn, gabled };
    let own;
    let g = match raised {
        Some(r) => &r.get().ground,
        None => {
            own = Ground::of(spec, gmin, gmax, gmax)?;
            &own
        }
    };
    let door = door_of(spec)?;
    let carport = get("carport")?;
    let carport = if carport.is_truthy()? { Some(carport) } else { None };
    let mut h = House { seed: spec.getattr("seed")?.repr()?.to_str()?.to_owned(), looks, tint: tint(spec)?, m: &mut m.borrow_mut() };
    // the long wall the downpipes run down: the back one, but not the one a carport leans on
    let mut sig = match door {
        Some((0, _)) => 1.0,
        Some((2, _)) => -1.0,
        _ => 1.0,
    };
    if let Some(cp) = &carport {
        if cp.get_item("wall")?.extract::<f64>()? == sig {
            sig = -sig;
        }
    }
    let tau = if h.hash("qpipe") < 0.5 { 1.0 } else { -1.0 };
    let s = (hl - 0.3).max(0.0);
    let sites = [tau * s, -tau * s];
    let two = h.hash("qpipes") < 0.6;
    h.eaves(&r, g, sig, &sites[..if two { 2 } else { 1 }])?;
    if get("solar")?.is_truthy()? {
        h.solar(&r)?;
    }
    let n: i64 = get("whirly")?.extract()?;
    if n > 0 {
        h.whirly(&r, n)?;
    }
    if get("awn")?.is_truthy()? && spec.getattr("floor_h")?.extract::<f64>()? >= 2.8 {
        let e = door.map_or(0, |d| d.0);
        let shaded = door.is_some() && spec.getattr("porch")?.is_truthy()?;
        h.hoods(ring[e], ring[(e + 1) % ring.len()], door.map(|d| d.1), shaded, bay,
                z_eave - spec.getattr("height")?.extract::<f64>()?)?;
    }
    if let Some(cp) = carport {
        let v = |k: &str| cp.get_item(k)?.extract::<P2>();
        h.carport(v("p0")?, v("s")?, v("t")?, z_eave, g)?;
    } else if get("tank")?.is_truthy()? {
        h.tank(&r, g, sig, sites[0])?;
    }
    Ok(())
}

/// A shop's footpath awning (spec.awn, from doors()): a Colorbond skillion on the street wall, its outer edge AWN_CLEAR
/// over the footpath's ground and AWN_FALL per m lower than the wall's end, a deep fascia on that edge, on slim posts a
/// little in from it (or cantilevered). Not above the shop's own top: a low shop's awning stands lower (at least 2.6 m
/// clear) or none.
#[pyfunction]
pub fn au_shop_awning(m: &Bound<'_, BldMesh>, spec: &Bound<'_, PyAny>, gmin: f64, gmax: f64, z_eave: f64, looks: &Bound<'_, PyAny>)
                      -> PyResult<()> {
    let v = spec.getattr("awn")?;
    let vec = |k: &str| v.get_item(k)?.extract::<P2>();
    let num = |k: &str| v.get_item(k)?.extract::<f64>();
    let (s, t, a, l, depth) = (vec("s")?, vec("t")?, vec("p0")?, num("L")?, num("D")?);
    let g = Ground::of(spec, gmin, gmax, gmax)?;
    let (b, e) = (off(a, s, l), off(a, t, depth));
    let c = off(b, t, depth);
    let gz = [a, b, c, e].map(|p| g.at(p)).into_iter().fold(f64::NEG_INFINITY, f64::max);
    let fall = AWN_FALL * depth;
    let mut zo = gz + AWN_CLEAR;
    if zo + fall + 0.1 > z_eave - 0.15 {
        zo = z_eave - 0.25 - fall - 0.1;
        if zo - gz < 2.6 {
            return Ok(());
        }
    }
    let zw = zo + fall;
    let h = House { seed: spec.getattr("seed")?.repr()?.to_str()?.to_owned(), looks, tint: None, m: &mut m.borrow_mut() };
    let mat = h.sheet(AWN_COLOURS[(h.hash("qawnc2") * AWN_COLOURS.len() as f64) as usize])?;
    let post = if v.get_item("posts")?.is_truthy()? { Some(h.look(WHITE)?) } else { None };
    let m = h.m;
    let sheet = |w: f64, d: f64| [[0.0, 0.0], [w / ROOF_M, 0.0], [w / ROOF_M, d / ROOF_M], [0.0, d / ROOF_M]];
    let uv = sheet(l, py_hypot(depth, fall));
    quad(m, [p3(a, zw + 0.1), p3(b, zw + 0.1), p3(c, zo + 0.1), p3(e, zo + 0.1)], UP, uv, mat);
    quad(m, [p3(a, zw), p3(b, zw), p3(c, zo), p3(e, zo)], DOWN, uv, mat);
    quad(m, [p3(e, zo - 0.12), p3(c, zo - 0.12), p3(c, zo + 0.2), p3(e, zo + 0.2)], flat(t), sheet(l, 0.32), mat);
    for (p0, p1, sg) in [(a, e, -1.0), (b, c, 1.0)] { // the two ends of the slab
        quad(m, [p3(p0, zw), p3(p1, zo), p3(p1, zo + 0.1), p3(p0, zw + 0.1)], flat([s[0] * sg, s[1] * sg]), sheet(depth, 0.1), mat);
    }
    if let Some(post) = post {
        let n = (((l - 0.4) / AWN_POST_M).ceil() + 1.0).max(2.0);
        for k in 0..n as usize {
            let p = off(off(a, s, 0.2 + (l - 0.4) * k as f64 / (n - 1.0)), t, depth - 0.2);
            prism(m, p, s, 0.04, g.at(p) - 0.1, zo, post);
        }
    }
    Ok(())
}

/// A road segment: start, direction (not unit), half width.
struct Seg { a: P2, d: P2, half: f64 }

/// A tile's buildings and road segments, read once: what stands in the way of a house's fences and carport.
#[pyclass(frozen, module = "earthfast")]
pub struct AuLots { rings: Vec<Vec<P2>>, cents: Vec<P2>, segs: Vec<Seg> }

fn touches(q: &[P2; 4], ring: &[P2]) -> bool {
    rect_hits_view(&ArrayView2::from(&q[..]), &ArrayView2::from(ring))
}

impl AuLots {
    /// Segments whose box comes within m (past their own half width) of the box lo - hi.
    fn near<'a>(&'a self, lo: P2, hi: P2, m: f64) -> impl Iterator<Item = &'a Seg> + 'a {
        self.segs.iter().filter(move |s| (0..2).all(|c| {
            let (a, b, r) = (s.a[c], s.a[c] + s.d[c], s.half + m + 0.01);
            a.min(b) <= hi[c] + r && a.max(b) >= lo[c] - r
        }))
    }
}

/// The distance of p to s (its squared length floored at floor).
fn reach(s: &Seg, p: P2, floor: f64) -> f64 {
    let l2 = (s.d[0] * s.d[0] + s.d[1] * s.d[1]).max(floor);
    let t = (((p[0] - s.a[0]) * s.d[0] + (p[1] - s.a[1]) * s.d[1]) / l2).clamp(0.0, 1.0);
    (p[0] - (s.a[0] + t * s.d[0])).dhypot(p[1] - (s.a[1] + t * s.d[1]))
}

fn bounds(p: &[P2]) -> (P2, P2) {
    p.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(lo, hi), p| {
        ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])])
    })
}

#[pymethods]
impl AuLots {
    /// rings: the tile's footprints; a, b (n, 2), half (n,): its road segments' ends and half widths, the same frame.
    #[new]
    fn new(rings: Vec<PyReadonlyArray2<'_, f64>>, a: PyReadonlyArray2<'_, f64>, b: PyReadonlyArray2<'_, f64>, half: Vec<f64>)
           -> PyResult<AuLots> {
        let rings: Vec<Vec<P2>> = rings.iter().map(ring_of).collect();
        let (a, b) = (ring_of(&a), ring_of(&b));
        if a.len() != b.len() || a.len() != half.len() || rings.iter().any(|r| r.is_empty()) {
            return Err(PyValueError::new_err("AuLots: mismatched segments or an empty ring"));
        }
        let segs = a.iter().zip(&b).zip(half).map(|((a, b), half)| Seg { a: *a, d: [b[0] - a[0], b[1] - a[1]], half }).collect();
        Ok(AuLots { cents: rings.iter().map(|r| mean(r)).collect(), rings, segs })
    }

    /// Prop rows of the boundary fences behind the front building line (the wall from a along d, out its outward normal) of
    /// the house of this ring: one along each side, SIDE_GAP_M from it, from the front wall back past the house, and one
    /// across the back, REAR_M behind it, in panels of group. A panel that would stand in a building (or this house) or
    /// within FENCE_CLEAR_M of a road's edge is left out.
    #[allow(clippy::too_many_arguments)]
    fn side_fences<'py>(&self, py: Python<'py>, seed: &Bound<'py, PyAny>, group: &str, ring: PyReadonlyArray2<'py, f64>, a: P2,
                        d: P2, out: P2, z: f64) -> PyResult<Bound<'py, PyList>> {
        let rows = PyList::empty(py);
        let rel: Vec<P2> = ring_of(&ring).iter().map(|p| [p[0] - a[0], p[1] - a[1]]).collect();
        let span = |v: P2| bounds(&rel.iter().map(|p| [p[0] * v[0] + p[1] * v[1], 0.0]).collect::<Vec<_>>());
        let (lo, hi) = span(d);
        let (s0, s1) = (lo[0] - SIDE_GAP_M, hi[0] + SIDE_GAP_M);
        let depth = (-span(out).0[0] + REAR_M).min(SIDE_MAX_M);
        if depth < 4.0 || s1 - s0 < 3.0 {
            return Ok(rows);
        }
        let back = neg(out);
        let (left, right) = (off(a, d, s0), off(a, d, s1));
        let corners = [left, right, off(left, back, depth), off(right, back, depth)];
        let (lo, hi) = bounds(&corners);
        let pad = FENCE_SEG_M; // (a panel longer than its share of a line sticks out by less than this)
        let segs: Vec<&Seg> = self.near([lo[0] - pad, lo[1] - pad], [hi[0] + pad, hi[1] + pad], FENCE_CLEAR_M).collect();
        let homes: Vec<usize> = (0..self.rings.len()).filter(|&k| (0..2).all(|c| {
            self.cents[k][c] > lo[c] - NEAR_M - pad && self.cents[k][c] < hi[c] + NEAR_M + pad
        })).collect();
        let road = |p: P2| segs.iter().any(|s| reach(s, p, 1e-9) < s.half + FENCE_CLEAR_M);
        let (seed, z) = (seed.repr()?.to_str()?.to_owned(), py_round(z, 2));
        for (k, (start, v, length)) in [(left, back, depth), (right, back, depth), (corners[2], d, s1 - s0)].into_iter().enumerate() {
            let n = (length / FENCE_SEG_M).round_ties_even().max(1.0);
            let step = length / n;
            let h = step.max(FENCE_SEG_M) / 2.0;
            let yaw = py_round((v[1].datan2(v[0]) * (180.0 / PI)).rem_euclid(360.0), 1);
            for j in 0..n as usize {
                let p = off(start, v, step * (j as f64 + 0.5));
                let (e0, e1) = ([p[0] - v[0] * h, p[1] - v[1] * h], off(p, v, h));
                let w = [-v[1], v[0]];
                let q = [off(e0, w, -0.15), off(e1, w, -0.15), off(e1, w, 0.15), off(e0, w, 0.15)];
                let blocked = homes.iter().any(|&k| {
                    (self.cents[k][0] - p[0]).dhypot(self.cents[k][1] - p[1]) < NEAR_M && touches(&q, &self.rings[k])
                });
                if !blocked && !road(e0) && !road(p) && !road(e1) {
                    let rank = py_round(hash_text(&format!("({seed}, 'au fr', {k}, {j})")), 3);
                    rows.append((group, py_round(p[0], 2), py_round(p[1], 2), z, yaw, 1.0, FENCE_H, rank).into_pyobject(py)?.to_list())?;
                }
            }
        }
        Ok(rows)
    }

    /// The carport of building me (its footprint ring, the ring its walls stand on, both from the origin x0, y0) or None:
    /// on the driveway side of the front wall (edge, from a along d, le long, out its outward normal: the end wall nearest
    /// the far end of the front from the door, f of the way along), from the front line back, flush with the wall. It needs
    /// a plain box house, a side wall of nearly its length, CARPORT's room to every other building of the tile and
    /// CARPORT_ROAD_M to any road's edge.
    #[allow(clippy::too_many_arguments)]
    fn carport<'py>(&self, py: Python<'py>, me: usize, seed: &Bound<'py, PyAny>, ring: PyReadonlyArray2<'py, f64>,
                    walls: PyReadonlyArray2<'py, f64>, edge: usize, a: P2, d: P2, le: f64, out: P2, f: f64, origin: P2)
                    -> PyResult<Option<Bound<'py, PyDict>>> {
        if h01(seed.repr()?.to_str()?, "qcarport", None) >= CARPORT_SHARE {
            return Ok(None);
        }
        let (ring, walls) = (ring_of(&ring), ring_of(&walls));
        let (_, _, hl, hw) = oriented_box(&ring)?;
        if area2(&ring) / 2.0 < 0.85 * 4.0 * hl * hw {
            return Ok(None);
        }
        let (w, l, _, _, room) = CARPORT;
        let sgn = if f <= 0.5 { 1.0 } else { -1.0 }; // (doors() draws the drive at the far end from the door)
        let al = [a[0] - origin[0], a[1] - origin[1]];
        let corner = if sgn > 0.0 { off(al, d, le) } else { al };
        let n = walls.len();
        let j = if sgn > 0.0 { (edge + 1) % n } else { (edge + n - 1) % n };
        let (p, q) = (walls[j], walls[(j + 1) % n]);
        if py_hypot(q[0] - p[0], q[1] - p[1]) < l - 1.0 {
            return Ok(None);
        }
        let (s, t) = ([d[0] * sgn, d[1] * sgn], neg(out));
        let at = |ks: f64, kt: f64| off(off(corner, s, ks), t, kt);
        let (s1, t0, t1) = (w + 0.05 + room, -room, l + room);
        let mut r = [at(0.0, t0), at(s1, t0), at(s1, t1), at(0.0, t1)];
        if area2(&r) <= 0.0 {
            r.reverse();
        }
        let from = |p: P2| [p[0] - origin[0], p[1] - origin[1]];
        for (k, ring) in self.rings.iter().enumerate() {
            let c = from(self.cents[k]);
            if k != me && (c[0] - corner[0]).dhypot(c[1] - corner[1]) < NEAR_M
                && touches(&r, &ring.iter().map(|&p| from(p)).collect::<Vec<_>>()) {
                return Ok(None);
            }
        }
        let mut pts = r.to_vec();
        pts.extend((0..4).map(|i| [(r[i][0] + r[(i + 1) % 4][0]) / 2.0, (r[i][1] + r[(i + 1) % 4][1]) / 2.0]));
        pts.push(mean(&r));
        let pts: Vec<P2> = pts.iter().map(|p| [p[0] + origin[0], p[1] + origin[1]]).collect();
        let (lo, hi) = bounds(&pts);
        if self.near(lo, hi, CARPORT_ROAD_M).any(|s| pts.iter().any(|&p| reach(s, p, 1e-12) - s.half < CARPORT_ROAD_M)) {
            return Ok(None); // a road's edge too near (or under it)
        }
        let got = PyDict::new(py);
        let p0 = off(corner, s, 0.05);
        got.set_item("p0", (p0[0], p0[1]))?;
        got.set_item("s", (s[0], s[1]))?;
        got.set_item("t", (t[0], t[1]))?;
        got.set_item("wall", match j { 0 => -1, 2 => 1, _ => 0 })?;
        Ok(Some(got))
    }
}

// --- a raised house (buildings.highset) ---
const TIMBER: &str = "timber";
const BRICK: &str = "brick";
const BEARER_M: f64 = 0.2; // the walls reach under the floor (the bearers and the floor edge)
const POST_M: f64 = 0.17; // a stump's square side
const STUMP_SPACING: f64 = 2.4; // between stumps along the outline (wider when STUMP_MAX would be passed)
const STUMP_MAX: f64 = 12.0;
const BATTEN_SHARE: f64 = 0.6; // of timber houses that have a battened under-floor
const BATTEN_UV_M: f64 = 1.2; // the weatherboard texture turned upright: the battens' spacing
const BURY_M: f64 = 0.8; // the stumps, battens and base reach under the ground at their foot
const DECK_M: f64 = 0.35; // buildings.PORCH_DECK_M, _DEPTH_M
const DECK_DEPTH_M: f64 = 2.2;
const LEAF: (f64, f64) = (0.95, 2.05); // the front door
const PROUD_M: f64 = 0.03; // buildings.WIN_OUT_M: a window or door stands proud of its wall
const STAIR_W: f64 = 1.1;
const STAIR: [(f64, f64); 2] = [(0.19, 0.27), (0.22, 0.25)]; // (rise, tread): the standard flight, a steeper one
const STAIR_STEPS: f64 = 20.0;
const STAIR_REACH_M: f64 = 3.5; // a stair reaches no further than this from the wall (the front yard, not the footpath)
const LANDING: (f64, f64) = (1.0, 1.5); // a stair's landing at the door when there is no verandah: depth, width
const GARAGE: (f64, f64, f64) = (2.5, 4.8, 2.1); // roller door: single width, double width, height
const GARAGE_BASE_M: f64 = 2.2; // the base this tall (over the ground at the door): a roller door in it
const GARAGE_LEVEL_M: f64 = 0.35; // the wall's ground may differ this much across the roller door
const GARAGE_PROUD_M: f64 = 0.02;
const BASE_WIN: (f64, f64) = (0.9, 0.55); // a small window in the base
/// The sash window of the plaster sheet (buildings.WIN_UV).
const WIN_UV: [f64; 4] = [53.0 / 1024.0, 154.0 / 1024.0, 1.0 - 750.0 / 1024.0, 1.0 - 557.0 / 1024.0];

/// A house raised on stumps (timber) or on a masonry base (brick, render): its floor, the ground under it and the looks
/// of its battens, stumps or base.
#[pyclass(frozen, module = "earthfast")]
pub struct AuRaised {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    floor: f64,
    #[pyo3(get)]
    battens: bool,
    ground: Ground,
    seed: String,
    skirt: String,
    skirt_uv: f64,
    post: &'static str,
    door: &'static str,
}

/// A wall: start, unit direction, length, outward unit normal.
struct Wall { a: P2, d: P2, l: f64, out: P2 }

impl Wall {
    fn of(ring: &[P2], i: usize) -> Wall {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let e = [b[0] - a[0], b[1] - a[1]];
        let l = py_hypot(e[0], e[1]);
        let k = l.max(1e-9);
        let d = [e[0] / k, e[1] / k];
        Wall { a, d, l, out: [d[1], -d[0]] }
    }
}

/// np.clip: lo first, so hi wins where they cross.
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

fn ring_of(r: &PyReadonlyArray2<'_, f64>) -> Vec<P2> {
    r.as_array().rows().into_iter().map(|p| [p[0], p[1]]).collect()
}

/// spec.door: (its wall, m along it).
fn door_of(spec: &Bound<'_, PyAny>) -> PyResult<Option<(usize, f64)>> {
    let d = spec.getattr("door")?;
    Ok(if d.is_truthy()? { Some(d.extract()?) } else { None })
}

/// The front wall and the door's place along it, None where it is too short.
fn front(spec: &Bound<'_, PyAny>, ring: &[P2]) -> PyResult<Option<(Wall, f64, bool)>> {
    let Some((edge, sd)) = door_of(spec)?.filter(|d| d.0 < ring.len()) else { return Ok(None) };
    let w = Wall::of(ring, edge);
    if w.l < 3.0 {
        return Ok(None);
    }
    let porch = spec.getattr("porch")?.is_truthy()? && w.l >= 4.0;
    Ok(Some((w, sd, porch)))
}

impl AuRaised {
    fn hash(&self, tag: &str) -> f64 {
        h01(&self.seed, tag, None)
    }
    fn timber(&self) -> bool {
        self.kind == TIMBER
    }

    /// A screen from p to q (a counter-clockwise ring's wall) from the ground up to z: timber battens (the weatherboard
    /// texture turned upright) or the base's masonry.
    fn screen(&self, m: &mut BldMesh, p: P2, q: P2, z: f64, mat: Mat) {
        let l = py_hypot(q[0] - p[0], q[1] - p[1]);
        if l < 0.05 {
            return;
        }
        let foot = |p: P2| (self.ground.at(p) - BURY_M).min(z - 0.05);
        let (zp, zq, su) = (foot(p), foot(q), self.skirt_uv);
        let uv = if self.timber() {
            [[zp / su, 0.0], [zq / su, l / su], [z / su, l / su], [z / su, 0.0]]
        } else {
            [[0.0, zp / su], [l / su, zq / su], [l / su, z / su], [0.0, z / su]]
        };
        m.put_quad([p3(p, zp), p3(q, zq), p3(q, z), p3(p, z)], uv, mat);
    }

    /// A square stump at c (axis d), from under the ground up to z: four sides (its top is under the floor).
    fn stump(&self, m: &mut BldMesh, c: P2, d: P2, z: f64, mat: Mat) {
        let z0 = self.ground.at(c) - BURY_M;
        if z - z0 >= 0.3 {
            box_sides(m, c, d, POST_M / 2.0, z0, z, [[0.0, z0], [POST_M, z0], [POST_M, z], [0.0, z]], mat);
        }
    }

    fn draw_door(&self, m: &mut BldMesh, spec: &Bound<'_, PyAny>, ring: &[P2], looks: &Bound<'_, PyAny>) -> PyResult<()> {
        let Some((w, sd, porch)) = front(spec, ring)? else { return Ok(()) };
        let z = self.floor + if porch { DECK_M } else { 0.0 };
        let at = |s: f64| off(off(w.a, w.d, s), w.out, PROUD_M);
        let (a, b) = (at(sd - LEAF.0 / 2.0), at(sd + LEAF.0 / 2.0));
        let mat = mat_of(&looks.get_item(format!("qhs_door|{}", (self.hash("hsdoor") * 4.0) as i64))?)?;
        m.put_quad([p3(a, z), p3(b, z), p3(b, z + LEAF.1), p3(a, z + LEAF.1)], FLAT, mat);
        Ok(())
    }

    /// The masonry base's roller door (on the front wall if the base is tall enough there, else on its tallest wall; a third
    /// of those with the room are double) and small windows on its walls where it is tall enough.
    fn draw_openings(&self, m: &mut BldMesh, spec: &Bound<'_, PyAny>, ring: &[P2], looks: &Bound<'_, PyAny>) -> PyResult<()> {
        let look = |n: &str| mat_of(&looks.get_item(n)?);
        let g = |p: P2| self.ground.at(p);
        let door = door_of(spec)?;
        let walls: Vec<Wall> = (0..ring.len()).map(|i| Wall::of(ring, i)).collect();
        struct Pick { rank: (bool, f64, f64), i: usize, gw: f64, mid: f64, ga: f64, gb: f64 }
        let mut best: Option<Pick> = None;
        for (i, w) in walls.iter().enumerate().filter(|(_, w)| w.l >= 4.5) {
            let high = self.floor - g([w.a[0] + w.d[0] * w.l / 2.0, w.a[1] + w.d[1] * w.l / 2.0]);
            if high < GARAGE_BASE_M {
                continue;
            }
            let gw = if w.l >= 9.0 && self.hash("garage2") < 0.33 { GARAGE.1 } else { GARAGE.0 };
            let mid = match door.filter(|d| d.0 == i).map(|d| d.1) { // (away from the front door)
                None => w.l / 2.0,
                Some(sd) if sd < w.l / 2.0 => (sd + w.l) / 2.0,
                Some(sd) => sd / 2.0,
            };
            let mid = clip(mid, gw / 2.0 + 0.4, w.l - gw / 2.0 - 0.4);
            let (ga, gb) = (g(off(w.a, w.d, mid - gw / 2.0)), g(off(w.a, w.d, mid + gw / 2.0)));
            if (ga - gb).abs() > GARAGE_LEVEL_M || self.floor - 0.2 - ga.max(gb) < GARAGE.2 - 0.3 {
                continue; // a door on a wall that falls away along it would hang in the air / sink into the ground
            }
            let rank = (door.is_some_and(|d| d.0 == i), high, w.l);
            if best.as_ref().is_none_or(|b| rank > b.rank) {
                best = Some(Pick { rank, i, gw, mid, ga, gb });
            }
        }
        if let Some(b) = &best {
            // a vertical quad just proud of the base wall, its foot on the ground at each end, its top level
            let w = &walls[b.i];
            let at = |s: f64| off(off(w.a, w.d, s), w.out, GARAGE_PROUD_M);
            let (pa, pb) = (at(b.mid - b.gw / 2.0), at(b.mid + b.gw / 2.0));
            let zt = (b.ga.max(b.gb) + GARAGE.2).min(self.floor - 0.2);
            const SU: f64 = 1.5;
            m.put_quad([p3(pa, b.ga), p3(pb, b.gb), p3(pb, zt), p3(pa, zt)],
                       [[0.0, b.ga / SU], [b.gw / SU, b.gb / SU], [b.gw / SU, zt / SU], [0.0, zt / SU]],
                       look(&format!("qhs_roller|{}", (self.hash("roller") * 4.0) as i64))?);
        }
        let white = look(WHITE)?;
        for (i, w) in walls.iter().enumerate().filter(|(_, w)| w.l >= 3.0) {
            for &t in if w.l < 7.0 { &[0.5][..] } else { &[0.3, 0.7][..] } {
                let c = off(w.a, w.d, w.l * t);
                if let Some(b) = best.as_ref().filter(|b| b.i == i) {
                    let e = off(w.a, w.d, b.mid);
                    if ((c[0] - e[0]) * w.d[0] + (c[1] - e[1]) * w.d[1]).abs() < b.gw / 2.0 + BASE_WIN.0 {
                        continue;
                    }
                }
                let z = g(c) + 1.0;
                let zt = z + BASE_WIN.1;
                if self.floor - 0.3 < zt {
                    continue;
                }
                let at = |k: f64| off([c[0] + k * (w.d[0] * BASE_WIN.0 / 2.0), c[1] + k * (w.d[1] * BASE_WIN.0 / 2.0)], w.out, PROUD_M);
                let ([p, q], [u0, u1, v0, v1]) = ([at(-1.0), at(1.0)], WIN_UV);
                m.put_quad([p3(p, z), p3(q, z), p3(q, zt), p3(p, zt)], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], white);
            }
        }
        Ok(())
    }

    /// The front stair, down from the door to the ground: a landing at the door (none under a verandah: the stair starts at
    /// the deck, beside its middle post), risers and treads between two stringers.
    fn draw_stair(&self, m: &mut BldMesh, spec: &Bound<'_, PyAny>, ring: &[P2], looks: &Bound<'_, PyAny>) -> PyResult<()> {
        let Some((w, sd, porch)) = front(spec, ring)? else { return Ok(()) };
        let (deep, wide) = LANDING;
        let sd = if porch {
            let half = (w.l * 0.75).min(7.5);
            clip(sd, half / 2.0, w.l - half / 2.0) + half / 4.0
        } else {
            clip(sd, wide / 2.0 + 0.3, w.l - wide / 2.0 - 0.3)
        };
        let g = |p: P2| self.ground.at(p);
        let c = off(w.a, w.d, sd);
        let top = self.floor + if porch { DECK_M } else { 0.0 };
        let s0 = if porch { DECK_DEPTH_M } else { deep };
        let mat = mat_of(&looks.get_item(self.door)?)?;
        if !porch { // the landing at the door
            let ctr = [c[0] + w.out[0] * s0 / 2.0, c[1] + w.out[1] * s0 / 2.0];
            let foot = if self.timber() { top - 0.15 } else { g(ctr) - BURY_M };
            m.put_box_tiled(ctr, w.d, wide / 2.0, s0 / 2.0, foot, top - 0.02, mat, 1.0);
            if self.timber() && top - g(off(c, w.out, s0)) > 0.5 {
                let post = mat_of(&looks.get_item(self.post)?)?;
                for t in [-1.0, 1.0] {
                    self.stump(m, off(off(c, [w.d[0] * t, w.d[1] * t], wide / 2.0 - 0.12), w.out, s0 - 0.12), w.d, top - 0.15, post);
                }
            }
        }
        let w2 = STAIR_W / 2.0;
        // (steps, ground at the foot) of a flight from o along f from s m on
        let flight = |o: P2, f: P2, s: f64, rise: f64, tread: f64| {
            let steps = |z: f64| clip(((top - z) / rise).ceil(), 1.0, STAIR_STEPS);
            let k = steps(g(off(o, f, s + 2.0)));
            let z = g(off(o, f, s + (k - 1.0) * tread));
            (steps(z), z)
        };
        // the flight must stay in the house's own yard: straight if it fits, else steeper, else turned 90 degrees to run
        // along the front wall (from the landing / the verandah's front edge), else steeper side-on; else none
        let plan = STAIR.iter().find_map(|&(rise, tread)| {
            let (k, z) = flight(c, w.out, s0, rise, tread);
            (s0 + k * tread <= STAIR_REACH_M && (top - z) / k <= rise + 1e-9).then_some((c, w.out, s0, k, z, tread))
        }).or_else(|| STAIR.iter().find_map(|&(rise, tread)| {
            (if sd < w.l / 2.0 { [1.0, -1.0] } else { [-1.0, 1.0] }).into_iter().find_map(|sg| {
                let f = [w.d[0] * sg, w.d[1] * sg];
                let (s, beside) = if porch { (s0 + w2, 0.0) } else { (w2, wide / 2.0) }; // beside the landing / along the deck
                let o = off(off(c, w.out, s), f, beside);
                let room = (if sg > 0.0 { w.l - sd } else { sd }) + 1.5 - beside;
                let (k, z) = flight(o, f, 0.0, rise, tread);
                (k * tread <= room && s + w2 <= STAIR_REACH_M && (top - z) / k <= rise + 1e-9).then_some((o, f, 0.0, k, z, tread))
            })
        }));
        let Some((o, f, s0, k, z, tread)) = plan.filter(|p| top - p.4 >= 0.12) else { return Ok(()) };
        let rise = (top - z) / k;
        let l2 = [-f[1], f[0]];
        let p = |s: f64, z: f64, t: f64| p3(off(off(o, f, s), l2, t), z);
        for i in 1..=k as usize {
            let i = i as f64;
            let s = s0 + (i - 1.0) * tread;
            let (zh, zl) = (top - (i - 1.0) * rise, top - i * rise);
            m.put_quad([p(s, zl, -w2), p(s, zl, w2), p(s, zh, w2), p(s, zh, -w2)],
                       [[0.0, zl], [STAIR_W, zl], [STAIR_W, zh], [0.0, zh]], mat); // riser (faces out)
            if i < k {
                m.put_quad([p(s, zl, -w2), p(s + tread, zl, -w2), p(s + tread, zl, w2), p(s, zl, w2)],
                           [[0.0, s], [tread, s], [tread, s + STAIR_W], [0.0, s + STAIR_W]], mat); // tread (faces up)
            }
        }
        let (s1, zf) = (s0 + (k - 1.0) * tread, z + rise); // the last nose
        let long = tread * k;
        m.put_quad([p(s0, top - 0.3, w2), p(s0, top, w2), p(s1, zf, w2), p(s1, z, w2)],
                   [[0.0, 0.0], [0.0, 0.3], [long, 0.3], [long, 0.0]], mat); // the stringers
        m.put_quad([p(s0, top - 0.3, -w2), p(s1, z, -w2), p(s1, zf, -w2), p(s0, top, -w2)],
                   [[0.0, 0.0], [long, 0.0], [long, 0.3], [0.0, 0.3]], mat);
        Ok(())
    }
}

/// The four sides of an upright box about c, half its size along u and across it.
#[allow(clippy::too_many_arguments)]
fn box_sides(m: &mut BldMesh, c: P2, u: P2, h: f64, z0: f64, z1: f64, uv: Uv, mat: Mat) {
    let v = [-u[1], u[0]];
    let k = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(sx, sy)| [c[0] + u[0] * sx * h + v[0] * sy * h, c[1] + u[1] * sx * h + v[1] * sy * h]);
    for i in 0..4 {
        let (a, b) = (k[i], k[(i + 1) % 4]);
        m.put_quad([p3(a, z0), p3(b, z0), p3(b, z1), p3(a, z1)], uv, mat);
    }
}

#[pymethods]
impl AuRaised {
    /// spec: a house whose floor stands at floor (buildings._hs_floor), Spec.hs its kind and its base's look and repeat.
    #[new]
    fn new(spec: &Bound<'_, PyAny>, floor: f64, gmin: f64, gmax: f64) -> PyResult<AuRaised> {
        let hs = spec.getattr("hs")?;
        let kind: String = hs.get_item(0)?.extract()?;
        let seed = spec.getattr("seed")?.repr()?.to_str()?.to_owned();
        let h = |tag: &str| h01(&seed, tag, None);
        let timber = kind == TIMBER;
        let (skirt, skirt_uv) = if !timber {
            (hs.get_item(1)?.extract()?, hs.get_item(2)?.extract()?)
        } else if h("battenc") < 0.55 { // painted like the house, or stained
            (spec.getattr("wall")?.extract()?, BATTEN_UV_M)
        } else {
            ("qhs_batten_dark".to_owned(), BATTEN_UV_M)
        };
        Ok(AuRaised {
            floor, ground: Ground::of(spec, gmin, gmax, gmin)?, battens: timber && h("battens") < BATTEN_SHARE, skirt, skirt_uv,
            post: if timber && h("stump") >= 0.5 { "qhs_stump_wood" } else { "qhs_stump_conc" },
            door: if timber { "qhs_stump_wood" } else { "qhs_stair_conc" }, kind, seed,
        })
    }

    /// What goes under the house of ring (its walls') in the near mesh: a timber house's shadowed floor underside and its
    /// battens or stumps; a brick house's base; both: the front stair and door; a masonry house's roller door and windows.
    fn draw(&self, m: &Bound<'_, BldMesh>, spec: &Bound<'_, PyAny>, ring: PyReadonlyArray2<'_, f64>, looks: &Bound<'_, PyAny>)
            -> PyResult<()> {
        let ring = ring_of(&ring);
        let look = |n: &str| mat_of(&looks.get_item(n)?);
        let n = ring.len();
        let m = &mut *m.borrow_mut();
        if self.timber() {
            let zb = self.floor - BEARER_M;
            let under: Vec<P3> = ring.iter().rev().map(|&p| p3(p, zb)).collect();
            let uv: Vec<P2> = ring.iter().rev().map(|p| [p[0] / 3.0, p[1] / 3.0]).collect();
            m.put_poly(&under, &uv, look("qhs_under")?, None);
            if self.battens {
                let mat = look(&self.skirt)?;
                (0..n).for_each(|i| self.screen(m, ring[i], ring[(i + 1) % n], zb, mat));
            } else {
                let mat = look(self.post)?;
                let walls: Vec<Wall> = (0..n).map(|i| Wall::of(&ring, i)).collect();
                let count = |l: f64, s: f64| (l / s).ceil().max(1.0);
                let mut s = STUMP_SPACING;
                while walls.iter().map(|w| count(w.l, s)).sum::<f64>() > STUMP_MAX && s < 12.0 {
                    s *= 1.1;
                }
                for w in walls.iter().filter(|w| w.l >= 0.05) {
                    let inward = [-w.d[1] * POST_M / 2.0, w.d[0] * POST_M / 2.0];
                    let k = count(w.l, s);
                    for j in 0..k as usize {
                        let c = off(w.a, w.d, w.l * j as f64 / k + POST_M / 2.0);
                        self.stump(m, [c[0] + inward[0], c[1] + inward[1]], w.d, zb, mat);
                    }
                }
            }
        } else {
            if self.kind == BRICK {
                let mat = look(&self.skirt)?;
                (0..n).for_each(|i| self.screen(m, ring[i], ring[(i + 1) % n], self.floor, mat));
            }
            self.draw_openings(m, spec, &ring, looks)?;
        }
        self.draw_stair(m, spec, &ring, looks)?;
        self.draw_door(m, spec, &ring, looks)
    }

    /// The front stair alone.
    fn stair(&self, m: &Bound<'_, BldMesh>, spec: &Bound<'_, PyAny>, ring: PyReadonlyArray2<'_, f64>, looks: &Bound<'_, PyAny>)
             -> PyResult<()> {
        self.draw_stair(&mut m.borrow_mut(), spec, &ring_of(&ring), looks)
    }

    /// Under a verandah deck (c: the middle of its back edge on the wall, w wide along d, deep along out, its underside z):
    /// the house's own screen on its front and sides, or a stump at each front corner.
    #[allow(clippy::too_many_arguments)]
    fn under_porch(&self, m: &Bound<'_, BldMesh>, c: P2, d: P2, out: P2, w: f64, deep: f64, z: f64, looks: &Bound<'_, PyAny>)
                   -> PyResult<()> {
        let (a, b) = ([c[0] - d[0] * w / 2.0, c[1] - d[1] * w / 2.0], [c[0] + d[0] * w / 2.0, c[1] + d[1] * w / 2.0]);
        let k = [a, off(a, out, deep), off(b, out, deep), b];
        if z - k.map(|p| self.ground.at(p)).into_iter().fold(f64::INFINITY, f64::min) < 0.25 {
            return Ok(());
        }
        let m = &mut *m.borrow_mut();
        if self.timber() && !self.battens {
            let mat = mat_of(&looks.get_item(self.post)?)?;
            for t in [-1.0, 1.0] {
                self.stump(m, off(off(c, [d[0] * t, d[1] * t], w / 2.0 - 0.15), out, deep - 0.15), d, z, mat);
            }
        } else {
            let mat = mat_of(&looks.get_item(&self.skirt)?)?;
            (0..3).for_each(|i| self.screen(m, k[i], k[i + 1], z, mat));
        }
        Ok(())
    }
}
