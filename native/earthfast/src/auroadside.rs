//! Australia's roadside: crash barriers, guide posts, curve and turn warnings, T-junction boards, chevrons, Wrong Way
//! and gravel road signs. What each stands for is in server/auroadside.py's doc; the rules and their numbers are here.
//!
//! The roads of a tile are read once (AuRoads: cleaned line, arc lengths, the bend every 5 m), and every rule works
//! from that. A rule never asks for the ground: it gives the points it needs, all of them at once, and the heights come
//! back in one array, so a tile asks the ground twice (the barriers, whose places depend on it, then the posts and
//! signs) however many of them it has. A line is measured against a point only where its box comes near it.
use std::cell::{Cell, OnceCell};

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::aulines::seg;
use crate::devctx::pairwise;
use crate::dm::{interp1, Dm};
use crate::roadnet::pyfloat::py_round;

type P = [f64; 2];
type Box4 = (f64, f64, f64, f64);

const OPEN: [&str; 7] = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"];
const NUMBERED: [&str; 4] = ["trunk", "primary", "secondary", "tertiary"];

// --- the line's reading ---
const GRID_M: f64 = 5.0; // the road is read at this spacing (the posts' grid too: every spacing below is a multiple)
const WINDOW_M: f64 = 20.0; // the bend is read over this much road either side of a station: R = WINDOW_M / turn
const STRAIGHT_M: f64 = 1000.0; // m: no rule tells radii over this apart
const JOIN_M: f64 = 40.0; // bends the same way this close are one
const MIN_RUN_M: f64 = 25.0; // a bend is at least this much road

// --- crash barriers ---
const FAST: [&str; 3] = ["motorway", "trunk", "primary"];
const RAIL_KMH: f64 = 80.0;
const RAIL_OUT_M: f64 = 1.5; // m outside the sealed edge (spec.width includes the sealed shoulders)
const MODULE_M: f64 = 2.8; // guardrails.MODULE_STEP_M
const CURVE_RADIUS_M: f64 = 400.0; // the outside of a bend tighter than this has a barrier where the ground falls ...
const TIGHT_RADIUS_M: f64 = 200.0; // ... and one tighter than this always
const CURVE_DROP_M: f64 = 1.0;
const DROP_M: f64 = 2.0; // m the ground falls from the barrier line to DROP_SPAN_M further out: a fill
const DROP_SPAN_M: f64 = 6.0;
const STEEP_DROP_M: f64 = 3.5; // a fall this deep is always a steel rail
const CABLE_SHARE: f64 = 0.5; // of the fast roads' fills, by road
const CABLE_KMH: f64 = 100.0;
const CLOSE_GAP: usize = 4; // stations: a gap this short in a run is closed ...
const MIN_RUN: usize = 3; // ... and a run of fewer is dropped
const APPROACH_M: (f64, f64) = (4.0, 40.0); // m from a bridge deck's end: the approach rail
const END_ROAD_M: f64 = 6.0; // a deck's end this near a road is the road's bridge
const OPENING_M: f64 = 4.0; // m clear past a crossing road's edge (the posts too)
const RAIL_CLEAR_M: f64 = 3.0; // m from a mapped or median barrier (the warning signs too)
const MEDIAN_REACH_M: f64 = 30.0; // a carriageway of the same kind this near and parallel: the median is on that side
const PARALLEL_COS: f64 = 0.8;
const MARGIN_M: f64 = 40.0; // m past the tile a road is judged

// --- guide posts ---
const POST_KMH: f64 = 70.0;
const POST_OUT_M: f64 = 1.0;
const POST_HEIGHT_M: f64 = 1.05;
const POST_CLEAR_M: f64 = 1.5; // m from a barrier
const POST_PAVEMENT_M: f64 = 0.5; // m past a carriageway of its own class beside it
/// (radius m at or over, grid steps between posts): ~150 m on straights down to a post every 5 m on a hairpin
const POST_STEPS: [(f64, usize); 8] = [(STRAIGHT_M, 30), (600.0, 20), (400.0, 12), (250.0, 8), (150.0, 6), (80.0, 4), (40.0, 2),
                                       (0.0, 1)];

// --- curve and turn warnings ---
const WARN_KMH: f64 = 70.0; // (and an unclassified road only from 80)
const WARN_UNCLASSIFIED_KMH: f64 = 80.0;
const WARN_OUT_M: f64 = 2.0;
const WARN_HEIGHT_M: f64 = 2.56;
/// (km/h at or over, m before the bend its sign stands, radius m under, deflection degrees at least)
const WARN_BY_KMH: [(f64, f64, f64, f64); 3] = [(100.0, 150.0, 400.0, 20.0), (80.0, 120.0, 250.0, 20.0),
                                                 (f64::NEG_INFINITY, 100.0, 150.0, 30.0)];
const TURN: (f64, f64) = (70.0, 90.0); // a square turn rather than a curve: this much deflection at a median radius under this
const WARN_GAP_M: f64 = 150.0; // between signs of one road, one way of travel
const WARN_JUNCTION_M: f64 = 8.0; // m past a crossing road's edge

// --- T boards ---
const T_JOIN_M: f64 = 3.0; // how near A's end must be to B's line
const T_END_M: f64 = 5.0; // nearer than this to B's end it is B's end, not its interior
const T_DIR_M: f64 = 30.0; // a road's direction at its end is read over this much of it
const T_MIN_ROAD_M: f64 = 30.0;
const T_MIN_DEG: f64 = 60.0; // A meets B at 60-120 degrees
const T_FAR_M: f64 = 3.0; // m beyond B's edge the board's centre stands
const T_HALF_M: f64 = 2.4;
const T_CLEAR_M: f64 = 1.0;
const T_BEYOND_M: (f64, f64) = (3.0, 40.0); // m past the T along A's axis, and ...
const T_BESIDE_M: f64 = 8.0; // ... within this of it: a road there is A carrying on (a crossroads)
const T_HEIGHT_M: f64 = 1.7;

// --- chevrons, Wrong Way, gravel road ---
const SIGN_JOIN_M: f64 = 4.0; // a road's end this near another's point meets it
const SIGN_CLEAR_M: f64 = 1.0;
const CAM_KMH: f64 = 80.0;
const CAM_BEND: (f64, f64) = (300.0, 20.0); // median radius under, degrees at least
const CAM_SPACING_PER_R: f64 = 0.2;
const CAM_SPACING_M: (f64, f64) = (20.0, 40.0);
const CAM_COUNT: (f64, f64) = (3.0, 6.0);
const CAM_OUT_M: f64 = 1.5;
const CAM_JUNCTION_M: f64 = 30.0;
const CAM_EDGE_M: f64 = 5.0;
const LOOP_M: f64 = 5.0; // a road whose ends are this near is a loop (a roundabout ring)
const ROUNDABOUT: (f64, f64, f64) = (250.0, 60.0, 60.0); // a road shorter than this, a bend tighter than this, turning this much
const CAM_HEIGHT_M: f64 = 1.6;
const WW_MIN_RAMP_M: f64 = 20.0;
const WW_BACK_M: f64 = 4.0; // back along the ramp from the edge of the road it ends on
const WW_OUT_M: f64 = 2.0;
const WW_HEIGHT_M: f64 = 2.1;
const NOT_ROADS: [&str; 7] = ["track", "service", "path", "footway", "cycleway", "pedestrian", "steps"];
const GRAVEL_BACK_M: f64 = 40.0;
const GRAVEL_MIN_M: f64 = 15.0;
const GRAVEL_OUT_M: f64 = 2.0;
const GRAVEL_HEIGHT_M: f64 = 2.5;

/// The groups' places in guardrails.GROUPS, in the order auroadside.GROUPS names them.
struct Groups {
    steel: i64, cable: i64, cap_start: i64, cap_end: i64, post_red: i64, post_white: i64,
    warn: [i64; 4], // curve l, r, turn l, r
    tboard: i64, chevron: [i64; 2], wrongway: i64, gravel: i64,
}

struct Bbox { lo: P, hi: P }

impl Bbox {
    fn of(xy: &[P]) -> Bbox {
        let mut b = Bbox { lo: [f64::INFINITY; 2], hi: [f64::NEG_INFINITY; 2] };
        for p in xy {
            for c in 0..2 {
                b.lo[c] = b.lo[c].min(p[c]);
                b.hi[c] = b.hi[c].max(p[c]);
            }
        }
        b
    }
    /// Whether anything in the box can be within r of q (1 m to spare, so that no rounding decides it).
    fn near(&self, q: P, r: f64) -> bool {
        (0..2).all(|c| q[c] >= self.lo[c] - r - 1.0 && q[c] <= self.hi[c] + r + 1.0)
    }
    /// Whether it lies wholly past the tile's edges by more than m.
    fn outside(&self, b: Box4, m: f64) -> bool {
        self.hi[0] < b.0 - m || self.lo[0] > b.2 + m || self.hi[1] < b.1 - m || self.lo[1] > b.3 + m
    }
}

/// A polyline and its cumulative length.
struct Line { xy: Vec<P>, cum: Vec<f64> }

fn hyp(a: P, b: P) -> f64 {
    (b[0] - a[0]).dhypot(b[1] - a[1])
}

impl Line {
    fn of(xy: Vec<P>) -> Line {
        let mut cum = Vec::with_capacity(xy.len());
        let mut s = 0.0;
        cum.push(0.0);
        for w in xy.windows(2) {
            s += hyp(w[0], w[1]);
            cum.push(s);
        }
        Line { xy, cum }
    }
    /// xy without the points that repeat the one before.
    fn cleaned(xy: &[P]) -> Line {
        Line::of(xy.iter().enumerate().filter(|&(i, p)| i == 0 || hyp(xy[i - 1], *p) > 1e-6).map(|(_, p)| *p).collect())
    }
    fn len(&self) -> f64 {
        *self.cum.last().unwrap()
    }
    /// The bracket of d, clipped to the line, from bracket j on (np.interp's), and the point there.
    fn at(&self, d: f64, j: &mut usize) -> P {
        let (n, d) = (self.cum.len(), d.clamp(0.0, self.len()));
        while *j + 1 < n && self.cum[*j + 1] <= d {
            *j += 1;
        }
        let k = *j;
        if k == n - 1 || self.cum[k] == d {
            return self.xy[k];
        }
        let (a, b, dx) = (self.xy[k], self.xy[k + 1], self.cum[k + 1] - self.cum[k]);
        let f = |c: usize| (b[c] - a[c]) / dx * (d - self.cum[k]) + a[c];
        [f(0), f(1)]
    }
    /// (point, unit tangent) d m along it, on the segment's own direction.
    fn on(&self, d: f64) -> (P, P) {
        let k = self.cum.partition_point(|&c| c <= d).saturating_sub(1).min(self.cum.len() - 2);
        let (a, b, l) = (self.xy[k], self.xy[k + 1], (self.cum[k + 1] - self.cum[k]).max(1e-9));
        let t = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
        ([a[0] + t[0] * (d - self.cum[k]), a[1] + t[1] * (d - self.cum[k])], t)
    }
    /// Unit direction out of its last (first: its first) point, read over T_DIR_M.
    fn out_of(&self, first: bool) -> Option<P> {
        let rev;
        let l = if first {
            rev = Line::of(self.xy.iter().rev().copied().collect());
            &rev
        } else {
            self
        };
        let d = (l.len() - T_DIR_M).max(0.0);
        let col = |c: usize| l.xy.iter().map(|p| p[c]).collect::<Vec<f64>>();
        let (e, bx, by) = (l.xy[l.xy.len() - 1], interp1(d, &l.cum, &col(0)), interp1(d, &l.cum, &col(1)));
        let v = [e[0] - bx, e[1] - by];
        let n = v[0].dhypot(v[1]);
        (n > 1e-9).then(|| [v[0] / n, v[1] / n])
    }
    fn end(&self, first: bool) -> P {
        self.xy[if first { 0 } else { self.xy.len() - 1 }]
    }
}

/// (distance, segment, t, squared length) of the first nearest segment of xy to q.
fn nearest(xy: &[P], q: P, work: &Cell<u64>) -> (f64, usize, f64, f64) {
    let mut best = (f64::INFINITY, 0, 0.0, 1e-12);
    for (k, w) in xy.windows(2).enumerate() {
        let (d, t, l2) = seg(w[0][0], w[0][1], w[1][0], w[1][1], q[0], q[1]);
        if d < best.0 || k == 0 {
            best = (d, k, t, l2);
        }
    }
    work.set(work.get() + xy.len() as u64 - 1);
    best
}

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn neg(a: P) -> P {
    [-a[0], -a[1]]
}

/// p + v m
fn off(p: P, v: P, m: f64) -> P {
    [p[0] + v[0] * m, p[1] + v[1] * m]
}

/// The left of t.
fn left(t: P) -> P {
    [-t[1], t[0]]
}

fn owns(b: Box4, q: P) -> bool {
    q[0] >= b.0 && q[0] < b.2 && q[1] >= b.1 && q[1] < b.3
}

/// A sharp bend: start and end m, +1 left / -1 right going along the line, deflection degrees, median radius m.
#[derive(Clone, Copy)]
struct Bend { s0: f64, s1: f64, way: f64, deg: f64, radius: f64 }

struct Road {
    id: usize,
    raw: Line,
    clean: Option<Line>, // (none: the raw line repeats no point)
    bbox: Bbox,
    half: f64,
    kind: String,
    cls: String,
    urban: bool,
    sides: bool,
    link: bool,
    oneway: bool,
    dir: i64,
    kmh: Option<f64>,
    name: String, // (its id's text, for the choice of barrier by road)
    turns: OnceCell<Vec<Turn>>,
}

impl Road {
    fn line(&self) -> &Line {
        self.clean.as_ref().unwrap_or(&self.raw)
    }
    fn is(&self, set: &[&str]) -> bool {
        set.contains(&self.cls.as_str())
    }
    fn paved(&self) -> bool {
        self.kind == "paved"
    }
    /// Sealed, outside towns, no footpaths.
    fn rural(&self) -> bool {
        self.paved() && !self.urban && !self.sides
    }
    fn rail(&self) -> bool {
        self.paved() && !self.sides && !self.link && (self.cls == "motorway" || !self.urban && (
            self.is(&FAST) && self.kmh.is_none_or(|v| v >= RAIL_KMH)
                || self.cls == "secondary" && self.kmh.is_some_and(|v| v >= RAIL_KMH)))
    }
    fn posts(&self) -> bool {
        self.rural() && self.is(&OPEN[..6]) && self.kmh.is_none_or(|v| v >= POST_KMH)
    }
    fn warned(&self) -> bool {
        self.rural() && (self.is(&NUMBERED) && self.kmh.is_none_or(|v| v >= WARN_KMH)
            || self.cls == "unclassified" && self.kmh.is_some_and(|v| v >= WARN_UNCLASSIFIED_KMH))
    }
    fn tee(&self) -> bool {
        self.rural() && self.is(&OPEN[1..6])
    }
    fn chevrons(&self) -> bool {
        self.rural() && !self.link && (self.is(&OPEN[1..6]) || !self.is(&["motorway", "service", "track"])
            && self.kmh.is_some_and(|v| v >= CAM_KMH))
    }
    /// The ways of travel: +1 along the line, -1 against it.
    fn ways(&self) -> &'static [f64] {
        if !self.oneway { &[1.0, -1.0] } else if self.dir < 0 { &[-1.0] } else { &[1.0] }
    }
    /// The turn of the line at every GRID_M of it, over WINDOW_M either side: read once.
    fn turns(&self, work: &Cell<u64>) -> &[Turn] {
        self.turns.get_or_init(|| {
            let l = self.line();
            let n = (l.len() / GRID_M).ceil() as usize;
            work.set(work.get() + n as u64);
            let (mut i, mut j, mut k) = (0, 0, 0);
            (0..n).map(|g| {
                let s = g as f64 * GRID_M;
                Turn::of(l.at(s - WINDOW_M, &mut i), l.at(s, &mut j), l.at(s + WINDOW_M, &mut k))
            }).collect()
        })
    }
    /// The line's bends under radius_m turning it min_deg or more.
    fn bends(&self, radius_m: f64, min_deg: f64, work: &Cell<u64>) -> Vec<Bend> {
        let length = self.line().len();
        let mut out = vec![];
        if (length / GRID_M).ceil() < 2.0 || length < 4.0 * WINDOW_M {
            return out;
        }
        let t = self.turns(work);
        let s = |i: usize| i as f64 * GRID_M;
        // (the ends: straight, the bend there unknown)
        let ends = |i: usize| s(i) < WINDOW_M || s(i) > length - WINDOW_M;
        let turn = |i: usize| if ends(i) { 0.0 } else { t[i].angle() };
        let radius = |i: usize| WINDOW_M / turn(i).abs().max(1e-9);
        let way_of = |i: usize| if turn(i) >= 0.0 { 1.0 } else { -1.0 };
        let mut i = 0;
        while i < t.len() {
            if t[i].straight() || radius(i) >= radius_m { // (every radius_m asked is under STRAIGHT_M)
                i += 1;
                continue;
            }
            let (mut j, way) = (i, way_of(i));
            for k in i + 1..t.len() { // (the run goes on over short gaps and flickers of the other way)
                if !t[k].straight() && radius(k) < radius_m && way_of(k) == way {
                    j = k;
                } else if s(k) - s(j) > JOIN_M {
                    break;
                }
            }
            let part: Vec<f64> = (i..=j).map(|k| if way_of(k) == way { turn(k).abs() } else { 0.0 }).collect();
            let deg = (pairwise(&part) / WINDOW_M * GRID_M) * (180.0 / std::f64::consts::PI);
            if s(j) - s(i) + GRID_M >= MIN_RUN_M && deg >= min_deg {
                let mut r: Vec<f64> = (i..=j).map(radius).filter(|&r| r < radius_m).collect();
                r.sort_by(f64::total_cmp);
                let m = r.len() / 2;
                let radius = if r.len() % 2 == 1 { r[m] } else { (r[m - 1] + r[m]) / 2.0 };
                out.push(Bend { s0: s(i), s1: s(j), way, deg, radius });
            }
            i = j + 1;
        }
        out
    }
}

/// The turn of a way p0, p, p1 at p, as the cross and dot products of its two legs.
#[derive(Clone, Copy)]
struct Turn { cross: f64, dot: f64 }

impl Turn {
    fn of(p0: P, p: P, p1: P) -> Turn {
        let (a, b) = ([p[0] - p0[0], p[1] - p0[1]], [p1[0] - p[0], p1[1] - p[1]]);
        Turn { cross: a[0] * b[1] - a[1] * b[0], dot: dot(a, b) }
    }
    /// Radians, + left.
    fn angle(self) -> f64 {
        self.cross.datan2(self.dot)
    }
    /// Surely a radius over STRAIGHT_M (an angle is under its tangent; 1 % to spare): no angle need be taken.
    fn straight(self) -> bool {
        self.cross.abs() < 0.99 * WINDOW_M / STRAIGHT_M * self.dot
    }
}

/// A thing standing at p, waiting for its height.
struct Stand { group: i64, p: P, forward: P, height: f64, rank: f64 }

fn degrees(y: f64, x: f64) -> f64 {
    py_round(y.datan2(x) * (180.0 / std::f64::consts::PI), 2)
}

/// A module's (or cap's) Forest row, guardrails.forest_rows' layout: its middle, group, height, rank and unit axes.
fn row<'py>(py: Python<'py>, group: i64, v: [f64; 16]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    l.append(group)?;
    for x in v {
        l.append(x)?;
    }
    Ok(l)
}

fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

/// A barrier module at p running along unit forward from height z0 to z1 over its length, z its own height: the visible
/// face on the right of forward, the back on the left.
fn module(p: P, forward: P, z0: f64, z1: f64, z: f64, height: f64, rank: f64) -> [f64; 16] {
    let f = unit3([forward[0] * MODULE_M, forward[1] * MODULE_M, z1 - z0]);
    let up = unit3([0.0 - f[2] * f[0], 0.0 - f[2] * f[1], 1.0 - f[2] * f[2]]);
    let b = unit3([up[1] * f[2] - up[2] * f[1], up[2] * f[0] - up[0] * f[2], up[0] * f[1] - up[1] * f[0]]);
    [py_round(p[0], 3), py_round(p[1], 3), py_round(z, 3), degrees(f[1], f[0]), 0.0, height, rank,
     f[0], f[1], f[2], b[0], b[1], b[2], up[0], up[1], up[2]]
}

/// A tile's roads as every rule here reads them.
#[pyclass(unsendable, module = "earthfast")]
pub struct AuRoads {
    roads: Vec<Road>,
    groups: Groups,
    /// line stations read (each road's grid once, a module grid per barrier road)
    read: Cell<u64>,
    /// point to segment distances taken
    measured: Cell<u64>,
}

fn points<'py>(py: Python<'py>, p: Vec<P>) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_vec((p.len(), 2), p.concat()).unwrap().into_pyarray(py)
}

/// medians._mapped_segments: the barrier modules among guard rail rows as segments (the jersey groups 6 and 7 run along
/// their second column).
fn segments(rows: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 4]>> {
    rows.try_iter()?.map(|r| {
        let r = r?;
        let v = |i: usize| r.get_item(i)?.extract::<f64>();
        let c = if matches!(v(0)? as i64, 6 | 7) { 11 } else { 8 };
        let (x, y, h) = (v(1)?, v(2)?, 1.5);
        let a = [v(c)?, v(c + 1)?];
        Ok([x - a[0] * h, y - a[1] * h, x + a[0] * h, y + a[1] * h])
    }).collect()
}

impl AuRoads {
    /// Whether q is farther than r from every segment of rails.
    fn clear_of(&self, rails: &[[f64; 4]], q: P, r: f64) -> bool {
        self.measured.set(self.measured.get() + rails.len() as u64);
        rails.iter().all(|s| seg(s[0], s[1], s[2], s[3], q[0], q[1]).0 > r)
    }
    /// Whether q is farther than reach from road's line.
    fn past(&self, road: &Road, q: P, reach: f64) -> bool {
        !road.bbox.near(q, reach) || nearest(&road.raw.xy, q, &self.measured).0 > reach
    }

    /// The runs of modules a road's barriers stand in, but for the ground.
    fn rail_line(&self, me: &Road, b: Box4, rails: &[[f64; 4]], ends: &[(P, P)]) -> PyResult<Option<RailLine>> {
        if !me.rail() || me.bbox.outside(b, MARGIN_M) {
            return Ok(None);
        }
        let l = me.line();
        let n = (l.len() / MODULE_M).ceil() as usize;
        if n < MIN_RUN + 1 {
            return Ok(None);
        }
        let wide = (b.0 - MARGIN_M, b.1 - MARGIN_M, b.2 + MARGIN_M, b.3 + MARGIN_M);
        self.read.set(self.read.get() + n as u64);
        let (mut c, mut st) = ([0usize; 5], vec![]);
        for i in 0..n {
            let s = i as f64 * MODULE_M;
            let p = l.at(s, &mut c[0]);
            if !owns(wide, p) {
                continue;
            }
            let (p0, p1) = (l.at(s - 1.0, &mut c[1]), l.at(s + 1.0, &mut c[2]));
            let d = [p1[0] - p0[0], p1[1] - p0[1]];
            let m = d[0].dhypot(d[1]).max(1e-9);
            let (q0, q1) = (l.at(s - WINDOW_M, &mut c[3]), l.at(s + WINDOW_M, &mut c[4]));
            let turn = if s < WINDOW_M || s > l.len() - WINDOW_M { 0.0 } else { Turn::of(q0, p, q1).angle() }; // (the ends: straight)
            st.push(Station { i, p, t: [d[0] / m, d[1] / m], turn, approach: false, median: [false; 2] });
        }
        if st.is_empty() {
            return Ok(None);
        }
        // the bridge approaches: stations 4-40 m from a deck's end that lies on this road, going the same way
        for &(e, de) in ends {
            if !me.bbox.near(e, END_ROAD_M) {
                continue;
            }
            let (d, k, _, l2) = nearest(&me.raw.xy, e, &self.measured);
            let (a, z, s) = (me.raw.xy[k], me.raw.xy[k + 1], l2.sqrt());
            if d > END_ROAD_M || dot(de, [(z[0] - a[0]) / s, (z[1] - a[1]) / s]).abs() < PARALLEL_COS {
                continue;
            }
            for q in &mut st {
                let d = hyp(e, q.p);
                q.approach |= d >= APPROACH_M.0 && d <= APPROACH_M.1;
            }
        }
        // the other roads: openings (crossing roads) and the median side (a parallel carriageway of its own kind)
        let mut crossing = vec![];
        for o in &self.roads {
            if o.id == me.id || !o.is(&OPEN) || o.bbox.outside(b, MARGIN_M + 40.0) {
                continue;
            }
            let same = o.cls == me.cls;
            if !(same && o.oneway && me.oneway && !o.link) {
                crossing.push((o, same));
                continue;
            }
            for q in &mut st {
                if !o.bbox.near(q.p, MEDIAN_REACH_M) {
                    continue;
                }
                let (d, at, t) = self.beside(o, q.p);
                if d < MEDIAN_REACH_M && dot(t, q.t).abs() >= PARALLEL_COS {
                    let on_left = dot([at[0] - q.p[0], at[1] - q.p[1]], left(q.t)) > 0.0;
                    q.median[usize::from(!on_left)] = true;
                }
            }
        }
        let mut sides: [Vec<(P, P, bool)>; 2] = [vec![], vec![]];
        for (k, side) in [1.0, -1.0].into_iter().enumerate() {
            sides[k] = st.iter().map(|s| {
                let nl = [left(s.t)[0] * side, left(s.t)[1] * side];
                let q = off(s.p, nl, me.half + RAIL_OUT_M);
                let block = s.median[k] || !self.clear_of(rails, q, RAIL_CLEAR_M) || crossing.iter().any(|&(o, same)| {
                    let reach = o.half + OPENING_M;
                    if !o.bbox.near(q, reach) {
                        return false;
                    }
                    let (d, _, t) = self.beside(o, q);
                    // (not the road's own next way, which carries on from the end of this one the same way)
                    d <= reach && !(same && dot(t, s.t).abs() >= PARALLEL_COS)
                });
                (q, off(s.p, nl, me.half + RAIL_OUT_M + DROP_SPAN_M), block)
            }).collect();
        }
        let cable = me.is(&FAST) && me.kmh.is_none_or(|v| v >= CABLE_KMH) && crate::hash_text(&me.name) < CABLE_SHARE;
        Ok(Some(RailLine { n, st, sides, cable }))
    }

    /// (distance, nearest point, unit direction there) of o's line to q.
    fn beside(&self, o: &Road, q: P) -> (f64, P, P) {
        let (d, k, t, l2) = nearest(&o.raw.xy, q, &self.measured);
        let (a, z, s) = (o.raw.xy[k], o.raw.xy[k + 1], l2.sqrt());
        let v = [z[0] - a[0], z[1] - a[1]];
        (d, [a[0] + t * v[0], a[1] + t * v[1]], [v[0] / s, v[1] / s])
    }

    /// Guide posts: red on the post on a driver's left, white on his right (left-hand traffic).
    fn posts(&self, b: Box4, rails: &[[f64; 4]], bands: Option<&Bound<'_, PyAny>>, out: &mut Vec<Stand>) -> PyResult<()> {
        for me in self.roads.iter().filter(|r| r.posts()) {
            let l = me.line();
            let n = (l.len() / GRID_M).ceil() as usize;
            if n < 2 || me.bbox.outside(b, me.half + 2.0) {
                continue;
            }
            let turns = me.turns(&self.read);
            let (mut c, mut picked) = ([0usize; 4], vec![]);
            for (i, &turn) in turns.iter().enumerate() {
                let s = i as f64 * GRID_M;
                if i % POST_STEPS[0].1 != 0 && turn.straight() {
                    continue;
                }
                let p = l.at(s, &mut c[0]);
                let (la, lb) = (hyp(l.at(s - WINDOW_M, &mut c[1]), p), hyp(p, l.at(s + WINDOW_M, &mut c[2])));
                let turn = if la < WINDOW_M / 2.0 || lb < WINDOW_M / 2.0 { 0.0 } else { turn.angle().abs() }; // (the ends: straight)
                let radius = WINDOW_M / turn.max(1e-6);
                if i % POST_STEPS.iter().find(|r| radius >= r.0).map_or(1, |r| r.1) != 0 {
                    continue;
                }
                let next = if i + 1 < n { l.at((i + 1) as f64 * GRID_M, &mut c[3]) } else { l.end(false) };
                let d = [next[0] - p[0], next[1] - p[1]];
                let m = d[0].dhypot(d[1]).max(1e-9);
                picked.push((p, [d[0] / m, d[1] / m]));
            }
            let others: Vec<(&Road, f64)> = self.roads.iter().filter(|o| o.id != me.id).filter_map(|o| {
                let same = o.cls == me.cls;
                (same || o.is(&OPEN)).then(|| (o, o.half + if same { POST_PAVEMENT_M } else { OPENING_M }))
            }).collect();
            for side in [1.0, -1.0] {
                let spot = |t: P| [left(t)[0] * side, left(t)[1] * side];
                let q: Vec<P> = picked.iter().map(|&(p, t)| off(p, spot(t), me.half + POST_OUT_M)).collect();
                if let Some(bands) = bands {
                    if bands.call_method1("intersects", (points(bands.py(), q.clone()), 1.0))?.is_truthy()? {
                        continue;
                    }
                }
                // the traffic it faces is the way of travel (a two-way road's along its line, the other way on its far face)
                let sign = if me.oneway && me.dir < 0 { -1.0 } else { 1.0 };
                let group = if side * sign > 0.0 { self.groups.post_red } else { self.groups.post_white };
                for (k, &q) in q.iter().enumerate() {
                    if owns(b, q) && others.iter().all(|&(o, r)| self.past(o, q, r)) && self.clear_of(rails, q, POST_CLEAR_M) {
                        let t = picked[k].1;
                        out.push(Stand { group, p: q, forward: [t[0] * sign, t[1] * sign], height: POST_HEIGHT_M, rank: rank(k) });
                    }
                }
            }
        }
        Ok(())
    }

    /// Curve and turn warnings, on the driver's left before the bend.
    fn warnings(&self, b: Box4, rails: &[[f64; 4]], out: &mut Vec<Stand>) {
        for me in self.roads.iter().filter(|r| r.warned()) {
            if me.bbox.outside(b, me.half + 3.0) {
                continue;
            }
            let v = me.kmh.unwrap_or(100.0);
            let &(_, adv, radius, deg) = WARN_BY_KMH.iter().find(|r| v >= r.0).unwrap();
            let mut found = me.bends(radius, deg, &self.read);
            if found.is_empty() {
                continue;
            }
            let (l, length) = (me.line(), me.line().len());
            for &way in me.ways() {
                if way < 0.0 {
                    found.reverse(); // (the way against the line is always the last one)
                }
                let mut last = -1e9;
                for f in &found {
                    // (against the line the bend's end is where the driver comes to it, and it turns the other way)
                    let d = if way > 0.0 { f.s0 - adv } else { f.s1 + adv };
                    let along = if way > 0.0 { d } else { length - d };
                    if d < WINDOW_M || d > length - WINDOW_M || along - last < WARN_GAP_M {
                        continue; // (no room before the road begins: its start is probably a junction)
                    }
                    last = along;
                    let (p, t) = l.on(d);
                    let t = [t[0] * way, t[1] * way];
                    let kind = if f.deg >= TURN.0 && f.radius < TURN.1 { 2 } else { 0 };
                    let q = off(p, left(t), me.half + WARN_OUT_M);
                    if owns(b, q) && self.clear_of(rails, q, RAIL_CLEAR_M)
                        && self.roads.iter().all(|o| o.id == me.id || self.past(o, q, o.half + WARN_JUNCTION_M)) {
                        out.push(self.sign(self.groups.warn[kind + usize::from((f.way > 0.0) != (way > 0.0))], q, t, WARN_HEIGHT_M));
                    }
                }
            }
        }
    }

    /// A sign's stand at q, its face to the traffic going in unit direction t: the models look down -Y with the post at
    /// their origin, so the row's X is that traffic's right.
    fn sign(&self, group: i64, q: P, t: P, height: f64) -> Stand {
        Stand { group, p: q, forward: [t[1], -t[0]], height, rank: 0.0 }
    }

    /// T-junction boards: beyond the through road, across the way of the road that ends at it.
    fn tees(&self, b: Box4, out: &mut Vec<Stand>) {
        let cos_max = (T_MIN_DEG * (std::f64::consts::PI / 180.0)).dcos() + 1e-6;
        let widest = self.roads.iter().fold(0.0, |w: f64, r| w.max(r.half));
        let far = |r: &Road| r.bbox.outside(b, widest + T_FAR_M + 1.0);
        for me in self.roads.iter().filter(|r| r.tee() && !far(r) && r.raw.len() >= T_MIN_ROAD_M) {
            for &way in me.ways().iter().rev() {
                let first = way < 0.0;
                let e = me.raw.end(first);
                let Some(d) = me.raw.out_of(first) else { continue };
                let Some((t, half, ids)) = self.through(e, me.id) else { continue };
                if dot(d, t).abs() > cos_max {
                    continue;
                }
                let centre = off(e, d, half + T_FAR_M);
                if !owns(b, centre) {
                    continue;
                }
                let side = left(d);
                let ahead = |p: P| {
                    let v = [p[0] - e[0], p[1] - e[1]];
                    let along = v[0] * d[0] + v[1] * d[1];
                    T_BEYOND_M.0 < along && along < T_BEYOND_M.1 && (v[0] * d[1] - v[1] * d[0]).abs() < T_BESIDE_M
                };
                // a crossroads: another road leaving the far side along A's line; and the board's own spot on another road
                let free = self.roads.iter().filter(|r| r.id != me.id && !ids.contains(&r.id)).all(|r| {
                    !(r.bbox.near(e, T_BEYOND_M.1 + T_BESIDE_M)
                        && (r.raw.xy.iter().any(|&p| ahead(p))
                            || r.raw.xy.windows(2).any(|w| ahead([(w[0][0] + w[1][0]) / 2.0, (w[0][1] + w[1][1]) / 2.0]))))
                        && [-1.0, -0.5, 0.0, 0.5, 1.0].iter().all(|k| {
                            let q = [centre[0] + side[0] * T_HALF_M * k, centre[1] + side[1] * T_HALF_M * k];
                            self.past(r, q, r.half + T_CLEAR_M)
                        })
                });
                if free {
                    out.push(self.sign(self.groups.tboard, centre, d, T_HEIGHT_M));
                }
            }
        }
    }

    /// (unit tangent, half width, ids) of the through road that a road (id skip) ending at e meets: the nearest within
    /// T_JOIN_M whose point there is interior, or the end of one that another road carries straight on.
    fn through(&self, e: P, skip: usize) -> Option<(P, f64, Vec<usize>)> {
        let mut best: Option<(f64, P, f64, Vec<usize>)> = None;
        for r in self.roads.iter().filter(|r| r.tee() && r.id != skip && r.bbox.near(e, T_JOIN_M)) {
            let (dist, k, t, l2) = nearest(&r.raw.xy, e, &self.measured);
            let length = r.raw.len();
            if dist > T_JOIN_M || length < T_MIN_ROAD_M || best.as_ref().is_some_and(|b| dist >= b.0) {
                continue;
            }
            let s = l2.sqrt();
            let (a, z, along) = (r.raw.xy[k], r.raw.xy[k + 1], r.raw.cum[k] + t * s);
            let (mut width, mut ids) = (r.half * 2.0, vec![r.id]);
            if along < T_END_M || along > length - T_END_M {
                let first = along < T_END_M;
                let Some(d) = r.raw.out_of(first) else { continue };
                let end = r.raw.end(first);
                for o in self.roads.iter().filter(|o| o.tee() && o.id != skip && o.id != r.id && o.bbox.near(end, T_JOIN_M)) {
                    for f in [true, false] {
                        if hyp(end, o.raw.end(f)) <= T_JOIN_M && o.raw.out_of(f).is_some_and(|t| dot(t, d) < -0.94) {
                            width = width.max(o.half * 2.0);
                            ids.push(o.id);
                        }
                    }
                }
                if ids.len() == 1 {
                    continue; // (B's end, and no other road goes straight on)
                }
            }
            best = Some((dist, [(z[0] - a[0]) / s, (z[1] - a[1]) / s], width / 2.0, ids));
        }
        best.map(|b| (b.1, b.2, b.3))
    }

    /// Whether any of q is within reach of another road's edge.
    fn crowded(&self, me: usize, q: &[P], reach: f64) -> bool {
        self.roads.iter().any(|r| r.id != me && q.iter().any(|&q| !self.past(r, q, reach + r.half)))
    }

    /// Chevron markers on the outside of tight bends, a run for each way of travel.
    fn chevrons(&self, me: &Road, b: Box4, out: &mut Vec<Stand>) {
        let (l, length) = (me.line(), me.line().len());
        if l.xy.len() < 2 || length > 50.0 && hyp(l.end(false), l.end(true)) < LOOP_M {
            return;
        }
        for f in me.bends(CAM_BEND.0, CAM_BEND.1, &self.read) {
            if length < ROUNDABOUT.0 && f.radius < ROUNDABOUT.1 && f.deg >= ROUNDABOUT.2 {
                continue;
            }
            let spacing = (CAM_SPACING_PER_R * f.radius).clamp(CAM_SPACING_M.0, CAM_SPACING_M.1);
            let n = (((f.s1 - f.s0 + GRID_M) / spacing).round_ties_even() + 1.0).clamp(CAM_COUNT.0, CAM_COUNT.1);
            for &way in me.ways() {
                let stagger = if way > 0.0 { 0.0 } else { spacing / 2.0 };
                let mut kept = vec![];
                for k in 0..n as usize {
                    let d = (f.s0 + f.s1) / 2.0 + (k as f64 - (n - 1.0) / 2.0) * spacing + stagger;
                    if d < CAM_EDGE_M || d > length - CAM_EDGE_M {
                        continue;
                    }
                    let (p, t) = l.on(d);
                    let outward = if f.way > 0.0 { [t[1], -t[0]] } else { left(t) }; // (away from the bend's centre)
                    let q = off(p, outward, me.half + CAM_OUT_M);
                    if !self.crowded(me.id, &[q], CAM_JUNCTION_M) {
                        kept.push(self.sign(self.groups.chevron[usize::from((f.way > 0.0) != (way > 0.0))], q,
                                            [t[0] * way, t[1] * way], CAM_HEIGHT_M));
                    }
                }
                if kept.len() as f64 >= CAM_COUNT.0 {
                    out.extend(kept.into_iter().filter(|s| owns(b, s.p)));
                }
            }
        }
    }

    /// (point, unit way of travel) of a board m m beside me's left edge, back m short of its end (first: its first
    /// point) for the traffic towards it; none where it would stand on another road.
    fn before_end(&self, me: &Road, first: bool, back: f64, m: f64) -> Option<(P, P)> {
        let l = me.line();
        let (p, t) = l.on(if first { back } else { l.len() - back }.clamp(0.0, l.len()));
        let t = if first { neg(t) } else { t };
        let side = left(t);
        let q = off(p, side, me.half + m);
        let spots = [-1.0, 0.0, 1.0].map(|k| [q[0] + side[0] * 0.6 * k, q[1] + side[1] * 0.6 * k]);
        (!self.crowded(me.id, &spots, SIGN_CLEAR_M)).then_some((q, t))
    }

    /// Wrong Way Go Back, where a one-way motorway ramp ends on an ordinary road, facing whoever would enter it.
    fn wrong_way(&self, me: &Road, b: Box4, out: &mut Vec<Stand>) {
        let motorway = |r: &Road| r.is(&["motorway", "motorway_link"]);
        if !(me.link && me.oneway && me.dir != 0 && me.paved() && (motorway(me) || me.is(&["trunk", "trunk_link"]) && !me.urban)) {
            return;
        }
        let (l, first) = (me.line(), me.dir < 0); // (first: the ramp's end in its way of travel)
        if l.xy.len() < 2 || l.len() < WW_MIN_RAMP_M || l.out_of(first).is_none() {
            return;
        }
        let e = l.end(first);
        let mut half: Option<f64> = None;
        for o in self.roads.iter().filter(|o| o.id != me.id && !o.link && !self.past(o, e, SIGN_JOIN_M)) {
            if motorway(o) {
                return; // (it ends on a motorway: an entry ramp, or a merge)
            }
            half = Some(half.unwrap_or(0.0).max(o.half));
        }
        let Some(half) = half else { return };
        if let Some((q, t)) = self.before_end(me, first, (half + WW_BACK_M).min(l.len() / 2.0), WW_OUT_M) {
            if owns(b, q) {
                out.push(self.sign(self.groups.wrongway, q, neg(t), WW_HEIGHT_M));
            }
        }
    }

    /// The gravel road board, where a sealed rural road ends at a gravel one that carries on from it.
    fn gravel(&self, me: &Road, b: Box4, out: &mut Vec<Stand>) {
        let l = me.line();
        if !me.rural() || me.link || me.cls == "motorway" || l.xy.len() < 2 || l.len() < GRAVEL_MIN_M {
            return;
        }
        for &way in me.ways().iter().rev() {
            let first = way < 0.0;
            let e = l.end(first);
            let mut meets = self.roads.iter().filter(|o| {
                o.id != me.id && o.line().xy.len() >= 2 && !o.link && !o.is(&NOT_ROADS) && o.bbox.near(e, SIGN_JOIN_M)
                    && nearest(&o.line().xy, e, &self.measured).0 <= SIGN_JOIN_M
            }).peekable();
            if meets.peek().is_none() {
                continue;
            }
            let Some(d) = l.out_of(first) else { continue };
            let (mut onto, mut sealed) = (false, false);
            for o in meets {
                sealed |= o.paved(); // (another sealed road shares the junction: not a change of surface)
                onto |= matches!(o.kind.as_str(), "gravel" | "dirt") && [true, false].into_iter().any(|f| {
                    hyp(e, o.line().end(f)) <= SIGN_JOIN_M
                        && !(o.oneway && (o.dir > 0) != f) // (its traffic runs towards the junction, not onto it)
                        && o.line().out_of(f).is_some_and(|t| dot(neg(t), d) > 0.0)
                });
            }
            if sealed || !onto {
                continue;
            }
            if let Some((q, t)) = self.before_end(me, first, GRAVEL_BACK_M.min(l.len() - 5.0), GRAVEL_OUT_M) {
                if owns(b, q) {
                    out.push(self.sign(self.groups.gravel, q, t, GRAVEL_HEIGHT_M));
                }
            }
        }
    }
}

/// A stand's or module's place in the thinning order.
fn rank(k: usize) -> f64 {
    py_round((k as f64 * 0.6180339887) % 1.0, 4)
}

struct Station { i: usize, p: P, t: P, turn: f64, approach: bool, median: [bool; 2] }

/// One road's barrier stations: n on its grid, those near the tile, and per side (left, right) of each the barrier's
/// point, the point DROP_SPAN_M past it and whether nothing may stand there.
struct RailLine { n: usize, st: Vec<Station>, sides: [Vec<(P, P, bool)>; 2], cable: bool }

/// Runs of true CLOSE_GAP or fewer apart joined, then those shorter than MIN_RUN dropped.
fn close(m: &mut [bool]) {
    let mut last: Option<usize> = None;
    for j in 0..m.len() {
        if m[j] {
            if let Some(i) = last.filter(|i| j - i <= CLOSE_GAP + 1) {
                m[i..j].fill(true);
            }
            last = Some(j);
        }
    }
    let mut i = 0;
    while i < m.len() {
        let j = (i..m.len()).find(|&j| !m[j]).unwrap_or(m.len());
        if j - i < MIN_RUN {
            m[i..j].fill(false);
        }
        i = j + 1;
    }
}

/// What waits for the ground: points (n, 2), then rows(their heights).
#[pyclass(module = "earthfast")]
pub struct AuStands { rails: Vec<RailLine>, stands: Vec<Stand>, tile: Box4, groups: [i64; 4] }

#[pymethods]
impl AuStands {
    /// Where the ground is needed (n, 2).
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let mut p: Vec<P> = self.stands.iter().map(|s| s.p).collect();
        for s in self.rails.iter().flat_map(|r| r.sides.iter().flatten()) {
            p.push(s.0);
            p.push(s.1);
        }
        points(py, p)
    }

    /// The Forest rows (guardrails.forest_rows' layout) for the heights z (n,) of points.
    fn rows<'py>(&self, py: Python<'py>, z: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyList>> {
        let z = z.as_array();
        let want = self.stands.len() + self.rails.iter().map(|r| 4 * r.st.len()).sum::<usize>();
        if z.len() != want {
            return Err(PyValueError::new_err("AuStands.rows: a height per point"));
        }
        let out = PyList::empty(py);
        for (s, &z) in self.stands.iter().zip(z) {
            let [fx, fy] = s.forward;
            out.append(row(py, s.group, [py_round(s.p[0], 3), py_round(s.p[1], 3), py_round(z, 3), degrees(fy, fx), 0.0, s.height,
                                         s.rank, fx, fy, 0.0, -fy, fx, 0.0, 0.0, 0.0, 1.0])?)?;
        }
        let mut at = self.stands.len();
        for r in &self.rails {
            for (k, side) in [1.0, -1.0].into_iter().enumerate() {
                let m = r.st.len();
                let (h, f): (Vec<f64>, Vec<f64>) = (0..m).map(|i| (z[at + 2 * i], z[at + 2 * i + 1])).unzip();
                at += 2 * m;
                self.side(py, r, k, side, &h, &f, &out)?;
            }
        }
        Ok(out)
    }
}

impl AuStands {
    /// One side of a road: h the ground at its barrier points, f DROP_SPAN_M past them.
    #[allow(clippy::too_many_arguments)]
    fn side(&self, py: Python<'_>, r: &RailLine, k: usize, side: f64, h: &[f64], f: &[f64], out: &Bound<'_, PyList>) -> PyResult<()> {
        let [steel_g, cable_g, cap_start, cap_end] = self.groups;
        let (mut steel, mut want) = (vec![false; r.n], vec![false; r.n]);
        let mut near: Vec<Option<usize>> = vec![None; r.n];
        for (j, s) in r.st.iter().enumerate() {
            let drop = h[j] - f[j];
            let outer = (if s.turn >= 0.0 { 1.0 } else { -1.0 }) == -side; // (a left turn's outside is the right-hand side)
            let radius = WINDOW_M / s.turn.abs().max(1e-9);
            let rail = outer && radius < TIGHT_RADIUS_M || outer && radius < CURVE_RADIUS_M && drop >= CURVE_DROP_M
                || s.approach || drop >= STEEP_DROP_M;
            steel[s.i] = rail;
            want[s.i] = (rail || drop >= DROP_M) && !r.sides[k][j].2;
            near[s.i] = Some(j);
        }
        close(&mut want);
        // (a module joins stations i and i + 1: kept where both are wanted and clear)
        let good = |i: usize| near[i].filter(|&j| want[i] && !r.sides[k][j].2 && h[j].is_finite());
        let kept = |i: usize| i + 1 < r.n && good(i).is_some() && good(i + 1).is_some();
        for i in 0..r.n - 1 {
            let (Some(ja), Some(jb)) = (good(i), good(i + 1)) else { continue };
            let (a, b, za, zb) = (r.sides[k][ja].0, r.sides[k][jb].0, h[ja], h[jb]);
            let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            if !owns(self.tile, mid) {
                continue; // (the middle is another tile's)
            }
            let cable = r.cable && !(i.saturating_sub(3)..=(i + 3).min(r.n - 1)).any(|j| steel[j] && want[j]);
            let m = hyp(a, b).max(1e-9);
            let fwd = [(b[0] - a[0]) / m, (b[1] - a[1]) / m];
            // (the visible face is on the right of forward: on the road's left the way it runs, on its right reversed)
            let (dir, z0, z1) = if side > 0.0 { (fwd, za, zb) } else { (neg(fwd), zb, za) };
            let rk = rank(i);
            let put = |g: i64, p: P, z: f64, height: f64| out.append(row(py, g, module(p, dir, z0, z1, z, height, rk))?);
            put(if cable { cable_g } else { steel_g }, mid, (z0 + z1) / 2.0, if cable { 1.0 } else { 0.9 })?;
            if cable {
                continue;
            }
            // (on the right the run's first module going its way is its far end)
            let (g_first, z_first, g_last, z_last) = if side > 0.0 { (cap_start, z0, cap_end, z1) } else { (cap_end, z1, cap_start, z0) };
            if i == 0 || !kept(i - 1) {
                put(g_first, a, z_first, 0.9)?;
            }
            if !kept(i + 1) {
                put(g_last, b, z_last, 0.9)?;
            }
        }
        Ok(())
    }
}

#[pymethods]
impl AuRoads {
    /// roads: [(id, spec, points (k, >= 2) float64, ...)], build_tile's roads_out; groups: the places in
    /// guardrails.GROUPS of auroadside.GROUPS.
    #[new]
    fn new(roads: &Bound<'_, PyAny>, groups: Vec<i64>) -> PyResult<AuRoads> {
        let g: [i64; 15] = groups.try_into().map_err(|_| PyValueError::new_err("AuRoads: 15 groups"))?;
        let ids = PyDict::new(roads.py());
        let mut out = vec![];
        for r in roads.try_iter()? {
            let r = r?;
            let (fid, spec) = (r.get_item(0)?, r.get_item(1)?);
            let pts: PyReadonlyArray2<f64> = r.get_item(2)?.extract()?;
            let pts = pts.as_array();
            let id = match ids.get_item(&fid)? {
                Some(i) => i.extract()?,
                None => {
                    let i = ids.len();
                    ids.set_item(&fid, i)?;
                    i
                }
            };
            let attr = |n: &str| spec.getattr(n);
            let flag = |n: &str| attr(n)?.is_truthy();
            let xy: Vec<P> = pts.rows().into_iter().map(|p| [p[0], p[1]]).collect();
            let clean = xy.windows(2).any(|w| hyp(w[0], w[1]) <= 1e-6).then(|| Line::cleaned(&xy));
            out.push(Road {
                id, bbox: Bbox::of(&xy), raw: Line::of(xy), clean,
                half: attr("width")?.extract::<f64>()? / 2.0,
                kind: attr("kind")?.extract()?, cls: attr("cls")?.extract::<Option<String>>()?.unwrap_or_default(),
                urban: flag("urban")?, sides: flag("sides")?, link: flag("link")?, oneway: flag("oneway")?,
                dir: attr("dir")?.extract::<Option<f64>>()?.unwrap_or(0.0) as i64,
                kmh: attr("kmh")?.extract()?,
                name: format!("('aurail', {})", fid.str()?.repr()?.to_str()?),
                turns: OnceCell::new(),
            });
        }
        let groups = Groups { steel: g[0], cable: g[1], cap_start: g[2], cap_end: g[3], post_red: g[4], post_white: g[5],
                              warn: [g[6], g[7], g[8], g[9]], tboard: g[10], chevron: [g[11], g[12]], wrongway: g[13], gravel: g[14] };
        Ok(AuRoads { roads: out, groups, read: Cell::new(0), measured: Cell::new(0) })
    }

    /// The crash barriers of tile (x0, y0, x1, y1): mapped its barrier rows so far, decks the bridge parts' lines.
    fn rails(&self, tile: Box4, mapped: &Bound<'_, PyAny>, decks: Vec<PyReadonlyArray2<'_, f64>>) -> PyResult<AuStands> {
        let rails = segments(mapped)?;
        let mut ends = vec![];
        for d in &decks {
            let d = d.as_array();
            let (n, p) = (d.nrows(), |i: usize| [d[[i, 0]], d[[i, 1]]]);
            for (e, a, b) in [(0, 0, 1.min(n - 1)), (n - 1, n.saturating_sub(2), n - 1)] {
                let (a, b) = (p(a), p(b));
                let m = hyp(a, b).max(1e-9);
                ends.push((p(e), [(b[0] - a[0]) / m, (b[1] - a[1]) / m]));
            }
        }
        let mut out = vec![];
        for r in &self.roads {
            out.extend(self.rail_line(r, tile, &rails, &ends)?);
        }
        Ok(self.stands(tile, out, vec![]))
    }

    /// Everything after the barriers in one asking of the ground: guide posts, warnings, T boards, road signs.
    fn furniture(&self, tile: Box4, mapped: &Bound<'_, PyAny>, bands: Option<Bound<'_, PyAny>>) -> PyResult<AuStands> {
        let (rails, mut out) = (segments(mapped)?, vec![]);
        self.posts(tile, &rails, bands.as_ref(), &mut out)?;
        self.warnings(tile, &rails, &mut out);
        self.tees(tile, &mut out);
        // (each stands beside its own road)
        for me in self.roads.iter().filter(|r| !r.bbox.outside(tile, r.half + 3.0)) {
            if me.chevrons() {
                self.chevrons(me, tile, &mut out);
            }
            self.wrong_way(me, tile, &mut out);
            self.gravel(me, tile, &mut out);
        }
        Ok(self.stands(tile, vec![], out))
    }

    /// (line stations read, point to segment distances taken) so far.
    #[getter]
    fn work(&self) -> (u64, u64) {
        (self.read.get(), self.measured.get())
    }
}

impl AuRoads {
    fn stands(&self, tile: Box4, rails: Vec<RailLine>, stands: Vec<Stand>) -> AuStands {
        AuStands { rails, stands, tile, groups: [self.groups.steel, self.groups.cable, self.groups.cap_start, self.groups.cap_end] }
    }
}
