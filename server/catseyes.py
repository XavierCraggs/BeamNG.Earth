"""Australia's cat's eyes: raised retroreflective pavement markers (RRPMs) on the lines of its main roads, as Forest
rows (guardrails.forest_rows' layout and GROUPS, kantstolpar.py's), glowing in headlights at night from their
material (tools/build_au_catseyes.py: retroreflectivity, no light source).

Colours (AS 1742.2 cl 5.6; the Victorian set in Safe System Solutions' note, TMR MRTS45 table 10.3, Main Roads WA
standard drawing 201031-0027): white one-way studs beside the lane lines between lanes of one direction, red one-way on
the left edge line, yellow two-way on a two-way road's centre line, yellow one-way on a divided road's right edge (the
median side). One-way studs show their reflector to the traffic along their line only (local -X faces it).
Spacing (MRWA 201031-0027): 24 m on straights, 12 m on curves (a radius under CURVE_RADIUS_M) and none on links,
roundabout rings or minor roads. Studs in another road's pavement (a junction, a crossing) are left out.

The lines are where roads.extras paints them for Australia (lane_layout, driving_offset, edge_inset): the centre line,
the lane lines of one direction and the edge lines where the road has no kerb. Tile independence: each line's studs
stand on a grid of arc length from the start of its whole ground part; a tile keeps those in its box.
"""
import math

import numpy as np
import dmath
import dnp

import fast
import guardrails
import medians

COUNTRIES = {"AU"}
CLASSES = {"motorway", "trunk", "primary", "secondary"}
GRID_M = 12.0                       # m: the curve spacing, and the grid
STRAIGHT_M = 24.0                   # m: the spacing on a straight (a whole number of GRID_M)
CURVE_RADIUS_M = 600.0              # m: a tighter bend takes the GRID_M spacing
TURN_M = 20.0                       # m of line either side of a station the bend is read over
HEIGHT_M = 0.018                    # the model's height (rows at 1:1)
CLEAR_M = 0.0                       # (no mapped-barrier clearance: they sit on the road)
WHITE = guardrails.GROUPS.index("au_rpm_white")
RED = guardrails.GROUPS.index("au_rpm_red")
YELLOW = guardrails.GROUPS.index("au_rpm_yellow")
YELLOW2 = guardrails.GROUPS.index("au_rpm_yellow2")


def wanted(spec):
    """whether a road of this spec carries cat's eyes: a sealed main road, not a link or a roundabout's ring."""
    return spec.kind == "paved" and spec.cls in CLASSES and not spec.link


def lines(spec, left_hand=True):
    """[(offset m left of the geometry, group, travel)]: the lines of a road of spec that carry studs, travel +1 / -1
    the way of the traffic the stud faces along the geometry (0: both ways). Australia drives on the left: a two-way
    road's traffic along its geometry keeps to its left (+ offsets)."""
    import markings
    import roads
    st = markings.style("AU", 135.0)
    drive, lanes = roads.lane_layout(spec)
    off = roads.driving_offset(spec)
    out = []
    if spec.oneway:
        travel = -1 if int(spec.dir or 1) < 0 else 1
        if lanes >= 2:
            lw = drive / lanes
            out += [(off + (-drive / 2 + k * lw), WHITE, travel) for k in range(1, lanes)]
    else:
        if spec.cls in roads.CENTRE_CLASSES:
            out.append((off, YELLOW2, 0))
        if lanes >= 4:
            n = lanes // 2
            lw = drive / 2 / n
            for side in (1, -1):
                out += [(side * k * lw, WHITE, side) for k in range(1, n)]
    if (not spec.urban or not roads.has_sidewalks(spec)) and roads.paints_edge_line(spec.cls, st):
        for side in (1, -1):
            o = side * (spec.width / 2 - roads.edge_inset(spec, side))
            if spec.oneway:
                travel = -1 if int(spec.dir or 1) < 0 else 1
                out.append((o, RED if side * travel > 0 else YELLOW, travel))      # left of the traffic: red
            else:
                out.append((o, RED, side))      # each side's traffic has that edge on its left
    return out


def stations(xy):
    """(points (k, 2), unit tangents (k, 2)) along polyline xy (k, >=2): every GRID_M of arc length on a bend tighter
    than CURVE_RADIUS_M (read over TURN_M either side), every STRAIGHT_M elsewhere."""
    seg = dnp.hypot(*np.diff(xy, axis=0).T)
    xy = xy[np.r_[True, seg > 1e-6]]
    if len(xy) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    cum = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
    s = np.arange(GRID_M / 2, cum[-1], GRID_M)
    if len(s) < 1:
        return np.zeros((0, 2)), np.zeros((0, 2))

    def at(d):
        d = np.clip(d, 0.0, cum[-1])
        return np.c_[dnp.interp(d, cum, xy[:, 0]), dnp.interp(d, cum, xy[:, 1])]
    p = at(s)
    t = at(s + 0.5) - at(s - 0.5)
    t = t / np.maximum(dnp.hypot(*t.T), 1e-9)[:, None]
    a, b = p - at(s - TURN_M), at(s + TURN_M) - p
    la, lb = dnp.hypot(*a.T), dnp.hypot(*b.T)
    turn = np.abs(dnp.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    turn[(la < TURN_M / 2) | (lb < TURN_M / 2)] = 0.0
    curve = TURN_M / np.maximum(turn, 1e-6) < CURVE_RADIUS_M
    pick = curve | (np.arange(len(s)) % int(round(STRAIGHT_M / GRID_M)) == 0)
    return p[pick], t[pick]


def tile_rows(frame, near_roads, box, elev, country):
    """Forest rows of road tile box: near_roads build_tile's roads_out ((fid, spec, centreline (k, 3), lon)),
    elev(lat, lon) the ground."""
    if (country or "").upper() not in COUNTRIES:
        return []
    import roads
    x0, y0, x1, y1 = box
    rails = medians._mapped_segments([])
    out = []
    for fid, spec, pts, *_ in near_roads:
        if not wanted(spec) or len(pts) < 2:
            continue
        others = [(p2[:, :2], s2.width / 2) for f2, s2, p2, *_ in near_roads if f2 != fid and len(p2) >= 2]
        fast.require(682, "lines_clear")
        olines, reaches = [np.asarray(line, np.float64) for line, _ in others], [float(r) for _, r in others]
        centre = np.asarray(pts, np.float64)
        for off, group, travel in lines(spec):
            line = roads.offset_polyline(centre, off)[:, :2]
            p, t = stations(line)
            if not len(p):
                continue
            ok = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
            if not ok.any():
                continue
            bands = getattr(elev, "content_bands", None)
            if bands and bands.intersects(p[ok], 0.5):
                continue
            ok &= fast._ef.lines_clear(p, olines, reaches, rails, CLEAR_M)
            k = np.flatnonzero(ok)
            if not len(k):
                continue
            la, lo, _ = frame.enu_to_geodetic(p[k, 0], p[k, 1], np.zeros(len(k)))
            z = np.asarray(frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))[2], np.float64).ravel()
            sign = 1.0 if travel >= 0 else -1.0
            for j, i in enumerate(k):
                fx, fy = float(t[i, 0] * sign), float(t[i, 1] * sign)      # local +X along the traffic it faces
                out.append([group, round(float(p[i, 0]), 3), round(float(p[i, 1]), 3), round(float(z[j]) + 0.005, 3),
                            round(math.degrees(dmath.atan2(fy, fx)), 2), 0.0, HEIGHT_M, 0.0,
                            fx, fy, 0.0, -fy, fx, 0.0, 0.0, 0.0, 1.0])
    return out
