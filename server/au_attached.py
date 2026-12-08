"""Attached Australian houses: terrace rows, semis, duplexes and townhouses (plan:
claude.ai/artifact/4WuewrGGFDfFajqWNNhz4H).

The map gives them two ways (Overture, 2026-12-07): one outline per house (Fitzroy: 99 % OSM, 91 % of houses share a
wall, median 5.7 m wide), or a whole row as one outline (OSM's building=terrace; Microsoft's machine-learned outlines
merge 2-4 houses into a blob, Paddington NSW median 11.8 m wide). prepare() runs over a tile's Australian rings before
_shared_walls:

1. a whole-row outline (tagged terrace, or the terrace family, au_era) is cut across its street frontage into
   houses of ROW_UNIT_M (split_row), each keyed on its outline's seed id and its index;
2. every house-sized ring's party walls: the stretches of its edges within PARTY_TOL_M of another ring (the tile's,
   and the neighbours' rings in ctx, which another tile draws), at least PARTY_MIN_M long;
3. the rings joined by party walls make a group (2: a pair, 3+: a row); its kind from the era band and the group's
   size (kind_of), at["_au_att"] = {"kind", "n", "party": ((p, q), ...) segments, "ends": party sides}.

plan() reads at["_au_att"]: the attached family (au_era.FAMILIES), the house drawn as a house, not a US row box.
The party walls' search in Rust (earthfast.au_party_walls, 702: ~18 ms a Fitzroy tile in numpy); dnp for the maths.
"""
import numpy as np

import dnp
import fast

PARTY_TOL_M = 0.6           # m: an edge this close to another ring's edge is a party wall (_shared_walls' tolerance)
PARTY_MIN_M = 1.0           # m of an edge's length at least
PARTY_COS = 0.94            # the two walls within ~20 degrees of parallel
PARTY_STEP_M = 0.5          # m: the edges sampled every this
HOUSE_M2 = (25.0, 600.0)    # a house-sized ring (attached houses are small; a row outline up to ROW_MAX_M2)
ROW_MAX_M2 = 1200.0
ROW_UNIT_M = (4.2, 5.4, 7.0)    # m: a row house's frontage (min, typical, max; Paddington / Fitzroy 4.5-6 m)
ROW_FRONT_M = (8.4, 40.0)   # m: a whole-row outline's frontage
ROW_DEPTH_M = 8.0           # m deep at least
ROAD_NEAR_M = 45.0          # m: the street a row faces, within this of its centre
GRID_M = 24.0               # the neighbour search's grid
OLD = ("pre1890", "1890-1915", "1915-45")
MID = ("1945-65", "1965-80")
HOUSE_CLASSES = frozenset(("", "house", "residential", "detached", "semidetached_house", "terrace", "yes",
                           "dwelling_house", "bungalow"))


def _box(r):
    return float(r[:, 0].min()), float(r[:, 1].min()), float(r[:, 0].max()), float(r[:, 1].max())


def _area(r):
    x, y = r[:, 0], r[:, 1]
    return float(abs((x[:-1] * y[1:]).sum() - (x[1:] * y[:-1]).sum() + x[-1] * y[0] - x[0] * y[-1]) / 2)


def _seg_dist(p, a, b):
    """(len(p), len(a)) distances of points p to segments a -> b."""
    d = b - a
    L2 = np.maximum((d * d).sum(1), 1e-12)
    w = p[:, None, :] - a[None]
    t = np.clip((w * d[None]).sum(2) / L2[None], 0.0, 1.0)
    q = w - t[:, :, None] * d[None]
    return np.sqrt((q * q).sum(2))


CELL_M = 2.0                # the party search's grid (the edges' boxes, grown by PARTY_TOL_M, on it)


def party_walls(allr, which):
    """For the rings allr[k], k in which: {k: ([(edge index, p (2,), q (2,))], {indices into allr it shares them
    with})}. Every sample of every edge (PARTY_STEP_M) against the other rings' edges in its CELL_M cell (Rust:
    earthfast.au_party_walls, 702)."""
    fast.require(702, "au_party_walls")
    which = list(which)
    cnt = np.array([len(r) for r in allr], np.int64)
    rows, pairs = fast._ef.au_party_walls(np.ascontiguousarray(np.concatenate(allr)[:, :2], np.float64), cnt,
                                          np.array(which, np.int64), PARTY_TOL_M, PARTY_MIN_M, PARTY_COS,
                                          PARTY_STEP_M, CELL_M)
    out = {}
    for r in rows:
        out.setdefault(int(r[0]), ([], set()))[0].append((int(r[1]), r[2:4].copy(), r[4:6].copy()))
    for k, j in pairs.tolist():
        out[k][1].add(j)
    return out


def _front_dir(ring, segs, axes):
    """The unit vector along the street the ring faces: of its box's axes, the one nearer parallel to the nearest
    road segment within ROAD_NEAR_M of its centre; None without one."""
    if segs is None:
        return None
    A, B = segs
    c = ring.mean(0)
    near = (np.minimum(A, B) <= c + ROAD_NEAR_M).all(1) & (np.maximum(A, B) >= c - ROAD_NEAR_M).all(1)
    if not near.any():
        return None
    A, B = A[near], B[near]
    d = _seg_dist(c[None], A, B)[0]
    k = int(np.argmin(d))
    if d[k] > ROAD_NEAR_M:
        return None
    u = B[k] - A[k]
    u = u / max(float(dnp.hypot(*u)), 1e-9)
    a0 = abs(float((u * axes[0]).sum()))
    return axes[0] if a0 >= 0.7071 else axes[1]


def _clip(poly, u, lo, hi):
    """The polygon's part with lo <= p . u <= hi (Sutherland-Hodgman, two half-planes)."""
    for sgn, lim in ((1.0, lo), (-1.0, -hi)):
        if len(poly) < 3:
            return poly
        s = sgn * (poly[:, 0] * u[0] + poly[:, 1] * u[1]) - lim
        out = []
        n = len(poly)
        for i in range(n):
            j = (i + 1) % n
            if s[i] >= 0:
                out.append(poly[i])
            if (s[i] >= 0) != (s[j] >= 0):
                t = s[i] / (s[i] - s[j])
                out.append(poly[i] + t * (poly[j] - poly[i]))
        poly = np.asarray(out, np.float64).reshape(-1, 2)
    return poly


def split_row(ring, u):
    """The houses of a whole-row outline along u (the street): [ring, ...], or [] if it isn't one."""
    v = np.array([-u[1], u[0]])
    a = ring[:, 0] * u[0] + ring[:, 1] * u[1]
    b = ring[:, 0] * v[0] + ring[:, 1] * v[1]
    W, D = float(a.max() - a.min()), float(b.max() - b.min())
    if not (ROW_FRONT_M[0] <= W <= ROW_FRONT_M[1]) or D < ROW_DEPTH_M or D < 0.8 * W / 4:
        return []
    n = max(2, int(round(W / ROW_UNIT_M[1])))
    while n > 2 and W / n < ROW_UNIT_M[0]:
        n -= 1
    while W / n > ROW_UNIT_M[2]:
        n += 1
    if W / n < ROW_UNIT_M[0] or D < 1.4 * W / n:
        return []           # (a row's houses are deeper than wide)
    out = []
    for k in range(n):
        piece = _clip(ring, u, float(a.min()) + W * k / n, float(a.min()) + W * (k + 1) / n)
        if len(piece) >= 3 and _area(piece) > 0.25 * HOUSE_M2[0]:
            out.append(piece)
    return out if len(out) == n else []


def kind_of(band, n, cls):
    """The attached kind of a house of era band in a group of n."""
    if cls == "semidetached_house":
        n = 2
    elif cls == "terrace" and n < 3:
        n = 3
    if band in OLD:
        return "terrace" if n >= 3 and band != "1915-45" else "semi"
    if band in MID:
        return "duplex" if n == 2 else "townhouse"
    return "townhouse"


def _band(at):
    got = at.get("_au_era")
    if got is None:
        return None
    y = at.get("_year") or at.get("_osm_year")
    try:
        y = int(str(y)[:4]) if y is not None else None
    except ValueError:
        y = None
    if y is not None and 1788 <= y <= 2100:
        import au_era
        return au_era.band_of_year(y)
    return got[0]


def _road_segs(roads_xy):
    if not roads_xy:
        return None
    A, B = [], []
    for ln in roads_xy:
        ln = np.asarray(ln, np.float64)
        if len(ln) >= 2:
            A.append(ln[:-1, :2])
            B.append(ln[1:, :2])
    if not A:
        return None
    return np.concatenate(A), np.concatenate(B)


def _candidate(r, at, look, mh):
    if look is not None or mh > 0.5 or at.get("_au_era") is None or at.get("landmark") or at.get("ship"):
        return False
    if str(at.get("class") or "").lower() not in HOUSE_CLASSES:
        return False
    return HOUSE_M2[0] <= _area(r) <= ROW_MAX_M2


def prepare(rings, attrs, looks, mins, roads_xy=None, ctx=()):
    """(rings, attrs, looks, mins) with whole rows split into houses and at["_au_att"] on the attached Australian
    houses. ctx: [(ring, seed id)] of the neighbouring buildings this tile doesn't draw (their party walls count)."""
    cand = [k for k, (r, at, lk, mh) in enumerate(zip(rings, attrs, looks, mins)) if _candidate(r, at, lk, mh)]
    if not cand:
        return rings, attrs, looks, mins
    segs = None
    # 1. whole rows into houses
    # (tagged terrace: OSM's whole row; or a machine-learned blob in a terrace neighbourhood. An OSM house in one
    # is already a house: Fitzroy's are mapped one by one)
    rows = [k for k in cand if str(attrs[k].get("class") or "").lower() == "terrace" or (
        attrs[k].get("ml") and attrs[k]["_au_era"][1] == "terrace")]
    if rows:
        segs = _road_segs(roads_xy)
        cut = {}
        for k in rows:
            import buildings
            _, ax, _, _ = buildings.oriented_box(rings[k])
            u = _front_dir(rings[k], segs, (ax, np.array([-ax[1], ax[0]])))
            if u is None:
                continue
            got = split_row(rings[k], u)
            if got:
                cut[k] = got
        if cut:
            nr, na, nl, nm = [], [], [], []
            for k, (r, at, lk, mh) in enumerate(zip(rings, attrs, looks, mins)):
                if k not in cut:
                    nr.append(r), na.append(at), nl.append(lk), nm.append(mh)
                    continue
                sid = at.get("seed_id")
                for j, p in enumerate(cut[k]):
                    a2 = dict(at, _au_row=(j, len(cut[k])))
                    if sid is not None:
                        a2["seed_id"] = f"{sid}#{j}"
                    nr.append(p), na.append(a2), nl.append(lk), nm.append(mh)
            rings, attrs, looks, mins = nr, na, nl, nm
            cand = [k for k, (r, at, lk, mh) in enumerate(zip(rings, attrs, looks, mins)) if _candidate(r, at, lk, mh)]
    # 2. party walls against every ring near (the tile's and ctx's)
    allr = [np.asarray(r, np.float64)[:, :2] for r in rings] + [np.asarray(r, np.float64)[:, :2] for r, _ in ctx]
    sids = [str(at.get("seed_id") or "") for at in attrs] + [str(k) for _, k in ctx]
    cset = set(cand)
    which = [k for k in cand if _area(allr[k]) <= HOUSE_M2[1]]
    if not which:
        return rings, attrs, looks, mins
    got = party_walls(allr, which)
    walls = {k: v[0] for k, v in got.items()}
    # (a shop or a shed against it: a party wall, not one of the group)
    nb = {k: {w for w in v[1] if w >= len(rings) or w in cset} for k, v in got.items()}
    if not walls:
        return rings, attrs, looks, mins
    # 3. groups (union-find over party neighbours) and kinds
    par = {}

    def find(x):
        while par.get(x, x) != x:
            par[x] = par.get(par[x], par[x])
            x = par[x]
        return x
    for k, js in nb.items():
        for j in js:
            a, b = find(k), find(j)
            if a != b:
                par[max(a, b)] = min(a, b)
    size, gid = {}, {}
    for k in sorted(set(nb) | {j for js in nb.values() for j in js}):
        g = find(k)
        size[g] = size.get(g, 0) + 1
        gid[g] = min(gid.get(g, sids[k]), sids[k])       # (the group's key: its smallest seed id)
    for k, got in walls.items():
        at = attrs[k]
        n = size[find(k)]
        band = _band(at)
        if band is None:
            continue
        kind = kind_of(band, n, str(at.get("class") or "").lower())
        attrs[k] = dict(at, _au_att={"kind": kind, "n": n, "party": tuple((p, q) for _, p, q in got),
                                     "ends": len(nb[k]), "gid": gid[find(k)]})
    return rings, attrs, looks, mins
