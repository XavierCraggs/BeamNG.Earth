"""Australia's roadside: crash barriers, guide posts, curve and turn warnings, T-junction boards, chevrons, Wrong Way and
gravel road signs, as Forest rows (guardrails.forest_rows' layout and GROUPS). The rules and their numbers are native
(earthfast's auroadside.rs); this module reads the ground for them, once for the barriers, whose places depend on it, and
once for all the rest.

Tile independence: modules and posts stand on grids of arc length along whole ground parts, signs where the roads alone
say, each judged from what is near it, and a tile keeps those in its box, so tiles agree. blockworker calls barrier_rows
before furniture_rows, which keeps clear of the barriers.

--- crash barriers ---
Australia's roadside crash barriers (the user, in-game testing in Queensland: "very common on the M1, A1 and other
highways but missing"). Upstream draws only the barriers that are mapped (guardrails.forest_rows) and the median ones
(medians.py); a sealed rural highway's own edge barriers are not in the map data. So where the road itself says one stands,
a rule puts one down, with upstream's models (the stock Italy W-beam, the mod's four-rope cable barrier: no new asset):

- the outside of a bend whose radius needs slowing for (under CURVE_RADIUS_M, under TIGHT_RADIUS_M always, else where the
  ground falls away), a steel W-beam;
- along a fill: the graded ground beside the road (elev: lifted under roads, with their embankments) falls DROP_M or more
  within DROP_SPAN_M of the road's edge: a steel W-beam, or on a road whose hash says so (and on a 100 km/h motorway, trunk
  or primary) the wire-rope barrier of Queensland's highways when the fall is under STEEP_DROP_M;
- both sides of a bridge's approach, APPROACH_NEAR_M to APPROACH_M from the deck's end, a W-beam, with end terminals.

The roads: sealed motorways, trunk and primary roads (secondary from 80 km/h) outside towns without footpaths (a motorway
inside a town too), no ramps, nor a side facing another carriageway of the road (the median is medians.py's: its AU style
is wider now). Nothing across a junction (OPENING_M past a crossing road's edge), within CLEAR_M of a mapped or median
barrier, or on the median side. Centre wire rope on undivided roads is not drawn (it needs the painted median's width and the
junction openings, which are not in the data).

--- guide posts ---
Guide posts (AS 1742.2 / Austroads Guide to Road Design Part 6: white, 1.05 m, a reflector on the face the driver sees:
red on the post on his left, white on his right; one metre off the sealed edge of a rural road; ~150 m apart on straights,
closer on bends by their radius; none in built-up streets, on roads with footpaths or under 70 km/h). The model's reflector
faces -X, red on one face and white on the other, so a two-way road's posts need no second set for the other direction.

--- curve and turn warnings ---
Australia's yellow diamond curve and turn warning signs (AS 1742.2 W-series; tools/build_au_warnsigns.py): where a
rural road of 70 km/h or more bends sharply, a sign on the driver's left (left-hand traffic) 100-150 m before the bend,
by the speed. Nothing guessed beyond the road's own shape: what the map shows is the road's centreline, so a "sharp
curve" is a run of it whose radius, read over WINDOW_M of road, stays under SHARP_RADIUS_M (~150 m) and that turns the
road by at least MIN_DEFLECTION_DEG: a kink at one digitised node is not a curve.
A sign for a bend only where one stands clear of every junction, never closer than MIN_GAP_M after the last on that road
and way of travel, none inside the first / last WINDOW_M of a road (its bend unknown), none on motorways, urban streets,
roads with footpaths or unsealed ones.

(user, in-game testing in Queensland: the signs were far too rare): the radius and deflection a bend is signed at go
by the road's speed (BEND_BY_KMH: under 400 m and 20 degrees at 100 km/h, 250 m at 80, 150 m / 30 degrees below), and the
spacing is MIN_GAP_M 150 m. No advisory speed plate (it would need a model per speed).

--- T-junction boards ---
Australia's T-junction hazard board (tools/build_au_tboard.py): the wide black-and-white chevron board across the far
side of a T on a rural road, chevrons pointing outward both ways, facing the driver on the road that ends at the T.

A T is found from the roads alone: the end of road A lies (within JOIN_M) on the interior of road B, or on the end of B where
another road continues B straight on (Overture splits a road at every junction, so a through road is often two features),
and A meets B at 60-120 degrees. Nothing else is guessed: not where A carries on past B (a crossroads: any other road
leaving the far side along A's line), not on a one-way A leaving the T, not where the board's spot is on another road.
Both roads must be sealed, rural (not urban, no footpaths) and of a numbered class or unclassified. The
board stands centred on A's axis, B's half width + FAR_M past A's end, facing back down A. Buildings are not in
this hook's data, so one is not checked for.

--- chevrons, Wrong Way, gravel road ---
Chevron alignment markers (AS 1742.2 D4-6): on the outside of a tight bend of a sealed rural road, a run of 3-6 yellow
plates on single poles, each pointing the way the road turns, one run for each way of travel (facing its approaching
traffic; on a two-way road the second run stands on the same outer edge, staggered half a spacing between the first's).
Not on town streets, roads with footpaths, ramps or motorways, nor on roundabouts (a short, tight, closed-ish arc), nor
within CAM_JUNCTION_M of another road (a junction, a T board).

Wrong Way Go Back: where a one-way motorway ramp ends on an ordinary road, a red board beside the ramp's last metres,
facing the road (the traffic that would enter the ramp the wrong way). Not where the ramp ends on a motorway, or where
the board would stand on another road.

Gravel road: where a sealed rural road ends at a gravel / dirt one (roads.Spec.kind, from OSM's surface tag or the
regional gravel default) that carries on from it, a red board GRAVEL ROAD / DRIVE TO PREVAILING ROAD CONDITIONS on the sealed
side, GRAVEL_BACK_M before the change, facing the traffic heading onto the gravel (not the other way, nor where the road
leaves traffic only the other way, nor where another sealed road shares the junction).
"""
import numpy as np

import fast
import guardrails

# the kernel's groups, in its order (the first four: a barrier's module, its cable one, the W-beam's two terminals)
GROUPS = tuple(guardrails.GROUPS.index(g) for g in (
    "guardrail", "cable", "guardrail_start", "guardrail_end", "au_guidepost_red", "au_guidepost_white",
    "au_warn_curve_l", "au_warn_curve_r", "au_warn_turn_l", "au_warn_turn_r", "au_tboard",
    "au_chevron_l", "au_chevron_r", "au_wrongway", "au_gravel"))


def read(near_roads):
    """The roads of a tile (build_tile's roads_out) as the rules read them (earthfast.AuRoads)."""
    fast.require(706, "AuRoads")
    return fast._ef.AuRoads([(fid, spec, np.asarray(pts, np.float64)) for fid, spec, pts, *_ in near_roads if len(pts) >= 2],
                            GROUPS)


def _rows(frame, elev, stands):
    """The rows of stands (earthfast.AuStands) on the ground elev(lat, lon), asked for all its points at once."""
    xy = stands.points
    if not len(xy):
        return []
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    z = frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))[2]
    return stands.rows(np.asarray(z, np.float64).ravel())


def barrier_rows(frame, roads, box, elev, mapped=(), decks=()):
    """The crash barriers' rows of road tile box: roads as read() gives them, mapped the tile's barrier rows so far, decks
    the bridges' parts ((fid, spec, xy, z, lon))."""
    return _rows(frame, elev, roads.rails(tuple(box), mapped, [np.asarray(d[2], np.float64) for d in decks]))


def furniture_rows(frame, roads, box, elev, mapped=()):
    """The guide posts', then the signs' rows of road tile box (mapped: every barrier row of the tile)."""
    bands = getattr(elev, "content_bands", None) or None
    return _rows(frame, elev, roads.furniture(tuple(box), mapped, bands))
