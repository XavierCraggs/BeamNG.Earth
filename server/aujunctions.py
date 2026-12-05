"""Australia's junction paint and pedestrian signal posts (AU scenery v2; research: the doc "AU intersection markings and
traffic signals: rules vs generator", 2026-12-05). roads.build_tile calls paint() for a tile in Australia after
junctions.find, in place of the generic crosswalk-and-stop-line pattern:

- a crosswalk only at a signalised junction (furniture._is_signalled, as the signal props: a mapped traffic signal),
  drawn as two parallel broken lines (QLD MUTCD Part 14 1.3.13: "two parallel broken lines"; Main Roads WA Chapter 2:
  150 mm lines, 900 mm segments, 300 mm gaps; DTP Victoria AS 1742.14 supplement 6.2.2: at least 2.4 m apart). Zebra
  bars are a separate, unsignalised device (AS 1742.10) and come only from the map (drivefeat's mapped nodes);
- the kerb ramps stay at every junction (the footpaths still meet there);
- a solid stop line across the lanes coming in at every signalised arm (0.45 m: Main Roads WA; Victoria paints 0.60 m),
  whether or not a crosswalk was drawn;
- a solid 0.30 m stop line at a STOP sign and a broken 0.30 m Give Way line (0.60 m dashes, 0.60 m gaps) at a Give Way
  sign (Main Roads WA Chapter 2), on the arms junction_controls signs (the map's signs, and in town Give Way where the
  other countries guess a stop sign), roundabout entries excepted (roundabouts.entry_marks draws those, with
  give_way_dashes);
- a pedestrian post (ped_rows: a pedestrian lantern facing across, an audio-tactile push button 1.0 m up: ACT SS13
  13.05.1) behind the kerb at each end of each signalised crosswalk.
Pure functions of the tile's roads."""
import numpy as np

import dnp

CROSS_LINE_W = 0.15             # m: each of the two crosswalk lines
CROSS_DASH, CROSS_GAP = 0.90, 0.30
SIGNAL_STOP_W = 0.45            # m: the stop line at signals (WA; VIC 0.60)
SIGNAL_CROSSWALK_M = 1.0        # m from the crosswalk's lines to the stop line (Main Roads WA: 1.0 to 1.5 m)
STOP_W = 0.30                   # m: at a STOP sign
GIVE_W, GIVE_DASH, GIVE_GAP = 0.30, 0.60, 0.60
PED_GROUP = "au_ped"            # trees.lua's pedestrian post (tools/build_au_traffic.py bne_au_ped)
PED_H = 3.2                     # m: the post (TfNSW Traffic Signal Design 9.6.2: a pedestrian-only post is 3.2 m)
PED_BACK_M = 0.8                # m behind the kerb face (Brisbane BSD-4201: posts 0.8 m from the kerb face)
PED_SIDE_M = 0.6                # m along the road from the crosswalk's middle, toward the junction
RING_NEAR_M = 1.5               # m: an arm starting this near a roundabout's ring is an entry (entry_marks' own)


def _centres(roads):
    """[(junction centre (2,), its arms)] of the junctions of three arms or more (furniture._arms)."""
    import furniture
    out = []
    for arms in furniture._arms(roads).values():
        if len(arms) >= 3:
            c = np.array([sum(float(a[3][0]) for a in arms), sum(float(a[3][1]) for a in arms)]) / len(arms)
            out.append((c, arms))
    return out


def signalled_centres(roads, signals):
    """(n, 2) centres of the signalised junctions among roads (furniture._is_signalled: a mapped signal at them, or
    with no map data at all (None) where major roads meet, as the props stand them)."""
    import furniture
    if signals is not None and not len(signals):
        return np.zeros((0, 2))
    got = [c for c, arms in _centres(roads) if furniture._is_signalled(arms, signals)]
    return np.array(got).reshape(-1, 2)


def _nearest_is_signalled(p, all_c, sig_c):
    """Is the junction nearest p (among all_c) one of sig_c's?"""
    if not len(sig_c):
        return False
    d_all = float(dnp.hypot(all_c[:, 0] - p[0], all_c[:, 1] - p[1]).min()) if len(all_c) else np.inf
    d_sig = float(dnp.hypot(sig_c[:, 0] - p[0], sig_c[:, 1] - p[1]).min())
    return d_sig <= d_all + 1e-6


def _dash_quads(a, b, offset, w, dash, gap):
    """(4, 3) quads of a broken line w wide from a to b (3,), moved offset m to its left (along the road), whole dashes
    centred on the span."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = b - a
    span = float(dnp.hypot(*d[:2]))
    if span < dash:
        return []
    n = d / span
    left = np.array([-n[1], n[0], 0.0])
    count = int((span + gap) // (dash + gap))
    spare = (span - (count * (dash + gap) - gap)) / 2
    out = []
    for k in range(count):
        s0 = spare + k * (dash + gap)
        p0, p1 = a + n * s0 + left * offset, a + n * (s0 + dash) + left * offset
        h = left * w / 2
        out.append(np.stack([p0 + h, p1 + h, p1 - h, p0 - h]))
    return out


def crosswalk_quads(cw):
    """The two broken lines of a signalised crosswalk cw (a, b across the road, w along it) as (4, 3) quads."""
    off = cw["w"] / 2 - CROSS_LINE_W / 2
    return [q for sd in (1.0, -1.0) for q in _dash_quads(cw["a"], cw["b"], sd * off, CROSS_LINE_W, CROSS_DASH, CROSS_GAP)]


def give_way_dashes(arms, crosswalks, left_hand=True):
    """(dash quads, line cuts) of AS 1742.2 Give Way lines on arms [(fid, spec, centreline from the junction, half the
    crossing road's width)]: where markings.stop_lines stands a line, 0.30 m wide, 0.60 m dashes 0.60 m apart."""
    import furniture
    import markings
    lines, cuts = markings.stop_lines([(f, s, ln, w, furniture.G_STOP) for f, s, ln, w in arms], crosswalks, None,
                                      left_hand, GIVE_W)
    out = []
    for ln in lines:
        out.extend(_dash_quads(ln["a"], ln["b"], 0.0, GIVE_W, GIVE_DASH, GIVE_GAP))
    return out, cuts


def _ring_entry(line, ring_lines):
    """Does an arm's centreline (from its junction) start on a roundabout's ring?"""
    p = np.asarray(line, np.float64)[0, :2]
    for rl in ring_lines:
        if len(rl) >= 2 and _seg_dist(p, rl[:, :2]) < RING_NEAR_M:
            return True
    return False


def _seg_dist(p, line):
    a, b = line[:-1], line[1:]
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
    return float(dnp.hypot(*(a + t[:, None] * d - p).T).min())


def paint(roads, crosswalks, jlines, signals=None, country=None, priority=None, left_hand=True):
    """(crosswalks, quads, cuts) of a tile's junctions in Australia. crosswalks: junctions.find's (the crosswalk dicts
    and its stop lines, "stop": True); jlines: its line cuts (kept: the kerb ramps' crossings end the lines there as
    before). Returns the crosswalk dicts kept (the signalised ones marked "au": True and "paint": False, their lines in
    quads; the new stop lines), the paint quads [(4, 3)] (crosswalk lines, Give Way dashes) and the new lines' cuts
    {fid: [...]} for the centre and lane lines only (an edge line runs on to the kerb return past a stop line)."""
    import furniture
    import islands
    centres = _centres(roads)
    all_c = np.array([c for c, _ in centres]).reshape(-1, 2)
    sig_c = signalled_centres(roads, signals)
    kept, quads = [], []
    for cw in crosswalks:
        if cw.get("stop"):
            continue                    # (the stop lines: drawn again below, by what controls the arm)
        mid = 0.5 * (np.asarray(cw["a"]) + np.asarray(cw["b"]))[:2]
        if _nearest_is_signalled(mid, all_c, sig_c):
            kept.append(dict(cw, au=True, paint=False))
            quads.extend(crosswalk_quads(cw))
    cuts = {}
    ring = islands.ring_fids(roads)
    ring_lines = [np.asarray(p, np.float64) for f, _s, p, _l in roads if f in ring]
    stops = furniture.give_way_arms(roads, signals, country, priority, stops=True)
    sig = [a for a in stops if a[4] == furniture.G_SIGNAL]
    signed = [a for a in stops if a[4] == furniture.G_STOP and not _ring_entry(a[2], ring_lines)]
    import junctions
    # (at signals the line is at the primary post, where the kerb return meets the road: its radius past the crossing
    # road's edge, not 1.0 m into the junction's mouth)
    sig = [(f, sp, ln, wide + junctions.RADII_V2.get(sp.cls, junctions.RADIUS_V2) - 1.0, what)
           for f, sp, ln, wide, what in sig]
    lines = []
    for arms, w in ((sig, SIGNAL_STOP_W), (signed, STOP_W)):
        got, more = _stop_lines(arms, kept, left_hand, w)
        lines.extend(got)
        for f, c in more.items():
            cuts.setdefault(f, []).extend(c)
    yields = [a for a in furniture.give_way_arms(roads, signals, country, priority)
              if not _ring_entry(a[2], ring_lines)]
    dashes, more = give_way_dashes(yields, kept, left_hand)
    quads.extend(dashes)
    for f, c in more.items():
        cuts.setdefault(f, []).extend(c)
    return kept + lines, quads, cuts


def _stop_lines(arms, crosswalks, left_hand, w):
    import markings
    if not arms:
        return [], {}
    return markings.stop_lines(arms, crosswalks, None, left_hand, w, SIGNAL_CROSSWALK_M)


def ped_rows(crosswalks, roads, box, ground=None, own=None):
    """Prop rows [group, x, y, z, yaw, 1.0, height, 0.0] of a pedestrian post at each end of each signalised crosswalk
    (paint's "au" ones) whose end lies in box: PED_BACK_M behind the kerb, PED_SIDE_M toward the junction, its lantern
    facing across the road (to the people waiting at the far end)."""
    import furniture
    centres = np.array([c for c, _ in _centres(roads)]).reshape(-1, 2)
    rows = []
    for cw in crosswalks:
        if not cw.get("au"):
            continue
        a, b = np.asarray(cw["a"], np.float64), np.asarray(cw["b"], np.float64)
        d = b[:2] - a[:2]
        span = float(dnp.hypot(*d))
        if span < 2.0:
            continue
        n = d / span
        along = np.array([-n[1], n[0]])
        mid = 0.5 * (a[:2] + b[:2])
        if len(centres):
            j = centres[int(np.argmin(dnp.hypot(centres[:, 0] - mid[0], centres[:, 1] - mid[1])))]
            if float(dnp.dot(j - mid, along)) < 0:
                along = -along          # (toward the junction)
        for end, out in ((a, -n), (b, n)):
            p = end[:2] + out * PED_BACK_M + along * PED_SIDE_M
            x, y = round(float(p[0]), 2), round(float(p[1]), 2)
            if own is not None and not own(box, x, y):
                continue
            if own is None and not (box[0] <= x < box[2] and box[1] <= y < box[3]):
                continue
            z = float(np.asarray(ground(np.asarray([x]), np.asarray([y]))).reshape(-1)[0]) if ground is not None \
                else float(end[2]) + 0.15
            f = -out                    # (the lantern faces across, its local -Y)
            yaw = round(furniture._yaw(-f[1], f[0]), 1)
            rows.append([PED_GROUP, x, y, round(z, 2), yaw, 1.0, PED_H, 0.0])
    return rows


OPPOSITE_DOT = -0.8             # an arm this near straight on (cosine) is the one across the junction
SECONDARY_NEAR_M = 40.0         # m between junction nodes whose primaries may carry each other's secondaries (a divided
                                # road's crossing is two nodes ~15 m apart, furniture.LINK_M)


def secondary(arm, heads, left_hand=True):
    """Where the secondary lantern of the signalled approach arm (furniture's arm tuple) stands, across the junction on
    the drivers' right (AS 1742.14's secondary; Main Roads WA 2.5.7.2, 2.5.7.7: on the far side, back to back with the
    primary there). heads: [(arm, (x, y, z))] of the primaries placed at this junction and the nodes near it. Returns (yaw facing arm's drivers,
    (x, y, z) of the primary of the arm running on straight across (OPPOSITE_DOT), or None, the stem of a T: then
    far_pose's spot). Pure."""
    import furniture
    u = np.asarray(arm[2], np.float64)[:2]
    _, yaw = furniture.approach_pose(u, furniture.G_SIGNAL_AU, left_hand)
    best, dot = None, OPPOSITE_DOT
    for b, at in heads:
        if b is arm:
            continue
        d = float(dnp.dot(np.asarray(b[2], np.float64)[:2], u))
        if d < dot:
            best, dot = at, d
    return yaw, best


def far_pose(arm, left_hand=True):
    """(arm to stand a spot on (fid, spec, u, point), side, group, spot's yaw) of a secondary with no primary across
    from it: the far kerb straight ahead (beyond the junction along the drivers' way), on their right."""
    import furniture
    u = np.asarray(arm[2], np.float64)[:2]
    side, yaw = furniture.approach_pose(u, furniture.G_SIGNAL_AU, left_hand)
    return (arm[0], arm[1], -u, arm[3]), -side, furniture.G_SIGNAL_AU, yaw
