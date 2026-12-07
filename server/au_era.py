"""The era and house family of Australian houses (AU scenery v2, plan: claude.ai/artifact/4KttLThwK16xxAuzFjRYPk).

No national dataset gives a house's year, so the era is read from what the map shows around it, per map cell (the
same answer from every anchor and tile):

- footprint area (the neighbourhood's mean log area within ~120 m: post-war 80-130 m2, estates 230-300 m2),
- the wall-to-wall gap to the nearest other building (estates ~1.5 m, quarter-acre blocks 3-4 m, terraces 0),
- how much the streets bend (degrees per km of street within ~300 m: old grids 100-200, curved estates 400+),
- the distance to the nearest centre in rings scaled by its 1947 population (the city before the post-war boom;
  a small town's distance barely counts: its old core is a few streets).

Each era band has a centroid in those four numbers (CENT, SIG): the best Gaussian score wins, the neighbourhood's
values at 75 % and the house's own at 25 % (a big new house among small old ones comes out newer). The family then
follows from the band and the state (family()). tools/au_era/validate.py runs this over 22 suburbs of known age
(2026-12-06: dominant family right in 18 of 21; the misses were neighbouring eras: post-war read as
1915-45 at Stafford and Glenroy, brick veneer as project homes at Ringwood North).
"""
import math

import numpy as np

import dmath
import dnp

BANDS = ("pre1890", "1890-1915", "1915-45", "1945-65", "1965-80", "1980-2000", "2000+")
# per band: normalised distance d', footprint m2, gap m, street bend deg/km
CENT = np.array([(0.45, 130, 1.0, 140), (0.85, 190, 2.6, 140), (1.0, 165, 2.8, 160), (1.6, 130, 3.3, 200),
                 (1.9, 175, 3.4, 230), (2.6, 210, 2.7, 350), (3.6, 245, 1.8, 450)], np.float64)
SIG = (0.40, 0.22, 0.9, 0.45)       # log d', log area, gap, log bend
OWN_W = 0.25                        # the house's own area and gap against its neighbourhood's
GAP_MAX = 4.0                       # m: a wider gap counts as this (a few wide yards must not outvote a row)
BEND_MIN = 40.0                     # deg/km: a straighter street counts as this
# Centres: (lat, lon, population in 1947, or about then; the regional cities' from the 1947 census, rounded). A
# town not listed is judged without its distance (it counts with weight population / TOWN_FULL_POP).
CENTRES = (
    (-33.8688, 151.2093, 1.48e6), (-37.8136, 144.9631, 1.23e6), (-27.4698, 153.0251, 0.40e6),
    (-34.9285, 138.6007, 0.38e6), (-31.9523, 115.8613, 0.27e6), (-42.8821, 147.3272, 0.077e6),
    (-35.2809, 149.1300, 0.05e6), (-12.4634, 130.8456, 0.02e6),
    (-32.9283, 151.7817, 0.13e6),   # Newcastle
    (-34.4278, 150.8931, 0.10e6),   # Wollongong
    (-38.1499, 144.3617, 0.08e6),   # Geelong
    (-37.5622, 143.8503, 0.04e6),   # Ballarat
    (-36.7570, 144.2794, 0.03e6),   # Bendigo
    (-41.4332, 147.1441, 0.05e6),   # Launceston
    (-27.5598, 151.9507, 0.04e6),   # Toowoomba
    (-23.3791, 150.5100, 0.04e6),   # Rockhampton
    (-19.2590, 146.8169, 0.035e6),  # Townsville
    (-16.9186, 145.7781, 0.02e6),   # Cairns
    (-21.1410, 149.1860, 0.015e6),  # Mackay
    (-24.8661, 152.3489, 0.015e6),  # Bundaberg
    (-25.5379, 152.7016, 0.012e6),  # Maryborough
    (-28.0167, 153.4000, 0.015e6),  # Southport (Gold Coast)
    (-32.2569, 148.6011, 0.012e6),  # Dubbo
    (-35.1082, 147.3598, 0.02e6),   # Wagga Wagga
    (-31.0927, 150.9320, 0.02e6),   # Tamworth
    (-30.5150, 151.6651, 0.015e6),  # Armidale
    (-33.2833, 149.1000, 0.02e6),   # Orange
    (-33.4193, 149.5775, 0.02e6),   # Bathurst
    (-32.5670, 115.7700, 0.01e6),   # Mandurah
    (-33.3271, 115.6414, 0.015e6),  # Bunbury
    (-30.7490, 121.4660, 0.02e6),   # Kalgoorlie
    (-32.4920, 137.7650, 0.01e6),   # Port Augusta
    (-36.0737, 146.9135, 0.02e6),   # Albury
)
RING_KM = 8.7                       # a centre's ring scale: RING_KM * sqrt(population / 1e6) km, at least RING_MIN_KM
RING_MIN_KM = 0.7
TOWN_FULL_POP = 1e5                 # a centre this big (in 1947) or bigger: its distance counts in full
GRID_M = 40.0                       # the neighbourhood grid
NBHD_BINS = 2                       # +- bins: area and gap (~100 m)
BEND_BINS = 7                       # +- bins: street bend (~300 m)
GAP_BIN_M = 8.0                     # the gap search's grid
GAP_STEP_M = 3.0                    # wall points every this many m (and every corner)
GAP_SEARCH_M = 12.0                 # a gap wider than this counts as GAP_MAX
HOUSE_CLASSES = frozenset(("", "house", "residential", "detached", "semidetached_house", "bungalow", "terrace",
                           "yes", "dwelling_house"))
HOUSE_AREA = (45.0, 500.0)
STREET_CLASSES = frozenset(("residential", "tertiary", "secondary", "unclassified", "living_street", "primary"))


def family(band, state, gap):
    """The house family of an era band in a state (gap: the neighbourhood's, terraces stand wall to wall)."""
    k = BANDS.index(band)
    if state in ("QLD", "NT"):
        if k <= 2:
            return "queenslander"
        if k == 3:
            return "postwar_highset"
    else:
        if k == 0:
            return "terrace" if gap < 1.8 else "victorian_cottage"
        if k == 1:
            return "federation"
        if k == 2:
            return "bungalow"
        if k == 3:
            return "postwar"
    return ("brick_veneer", "project", "estate")[k - 4]


def _scores(logd, wd, logA, gap, logb):
    """(n, len(BANDS)) Gaussian log scores."""
    c = CENT
    z = wd[:, None] * dnp.sq((logd[:, None] - dnp.log(c[:, 0])[None]) / SIG[0]) \
        + dnp.sq((logA[:, None] - dnp.log(c[:, 1])[None]) / SIG[1]) \
        + dnp.sq((np.minimum(gap, GAP_MAX)[:, None] - c[:, 2][None]) / SIG[2]) \
        + dnp.sq((logb[:, None] - dnp.log(c[:, 3])[None]) / SIG[3])
    return -0.5 * z


def centre_rings(lat, lon):
    """(d', weight) arrays: the distance to the nearest centre in its rings, and how much it counts."""
    best = np.full(len(lat), 99.0)
    w = np.zeros(len(lat))
    for la, lo, pop in CENTRES:
        s = max(RING_MIN_KM, RING_KM * math.sqrt(pop / 1e6))
        d = dnp.hypot((lon - lo) * (111.32 * dmath.cos(math.radians(la))), (lat - la) * 110.54) / s
        take = d < best
        best = np.where(take, d, best)
        w = np.where(take, min(1.0, pop / TOWN_FULL_POP), w)
    return best, w


def _first_rings(f):
    """(starts, ends) into f.lonlat of each feature's first ring (ends exclusive; -1 starts: no ring)."""
    n = len(f.part_off) - 1
    p0 = np.asarray(f.part_off[:-1], np.int64)
    has = np.asarray(f.part_off[1:], np.int64) > p0
    r0 = np.asarray(f.ring_off, np.int64)[np.minimum(p0, len(f.ring_off) - 1)]
    co = np.asarray(f.coord_off, np.int64)
    s = np.where(has, co[np.minimum(r0, len(co) - 2)], -1)
    e = np.where(has, co[np.minimum(r0 + 1, len(co) - 1)], -1)
    return s[:n], e[:n]


def _box_sum(grid, r):
    """The sum over the (2r+1)^2 bins around each bin (zero outside)."""
    g = np.pad(grid, ((r + 1, r), (r + 1, r)))
    c = g.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _gaps(xy, owner, n_feat):
    """Per feature: the distance (m) from its wall points to the nearest wall point of another feature (GAP_SEARCH_M
    and up: inf)."""
    key = np.floor(xy / GAP_BIN_M).astype(np.int64)
    kx0, ky0 = key[:, 0].min(), key[:, 1].min()
    W = int(key[:, 0].max() - kx0) + 3
    lin = (key[:, 0] - kx0 + 1) * W + (key[:, 1] - ky0 + 1)
    order = np.argsort(lin, kind="stable")
    sl = lin[order]
    best = np.full(len(xy), np.inf)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = lin + dx * W + dy
            a = np.searchsorted(sl, q, "left")
            b = np.searchsorted(sl, q, "right")
            cnt = b - a
            tot = int(cnt.sum())
            if tot == 0:
                continue
            src = np.repeat(np.arange(len(xy)), cnt)
            off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            dst = order[np.repeat(a, cnt) + off]
            other = owner[src] != owner[dst]
            src, dst = src[other], dst[other]
            if not len(src):
                continue
            d = dnp.hypot(xy[src, 0] - xy[dst, 0], xy[src, 1] - xy[dst, 1])
            st = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])     # (src ascends: each point's run, min per run)
            u = src[st]
            best[u] = np.minimum(best[u], np.minimum.reduceat(d, st))
    out = np.full(n_feat, np.inf)
    np.minimum.at(out, owner, best)
    out[out > GAP_SEARCH_M] = np.inf
    return out


def _wall_points(ll, s, e, kx, ky, lon0, lat0, pick):
    """Points along the first rings of features `pick` (every corner, then every GAP_STEP_M) and their owners."""
    pick = np.asarray(pick, np.int64)
    if not len(pick):
        return np.zeros((0, 2)), np.zeros(0, np.int64)
    # every pick's ring at once (the same per-vertex and per-segment numbers as one ring at a time, in pick order)
    nv = e[pick] - s[pick]
    vs = np.cumsum(nv) - nv
    vi = np.repeat(s[pick] - vs, nv) + np.arange(int(nv.sum()))
    x = (ll[vi, 0] - lon0) * kx
    y = (ll[vi, 1] - lat0) * ky
    last = np.zeros(len(vi), bool)
    last[(vs + nv - 1)[nv > 0]] = True
    a = np.flatnonzero(~last)                       # segment starts (not a ring's last vertex)
    dx, dy = x[a + 1] - x[a], y[a + 1] - y[a]
    L = dnp.hypot(dx, dy)
    m = np.maximum(1, np.ceil(L / GAP_STEP_M).astype(np.int64))
    seg = np.repeat(np.arange(len(L)), m)
    t = (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m)) / np.repeat(m, m)
    owner = np.repeat(pick, nv)[a]
    pts = np.stack([x[a][seg] + t * dx[seg], y[a][seg] + t * dy[seg]], 1)
    return pts, owner[seg]


def _bend_grid(rf, kx, ky, lon0, lat0, gx0, gy0, shape):
    """(bend degrees, street m) per GRID_M bin of the streets in road layer rf."""
    bend = np.zeros(shape)
    length = np.zeros(shape)
    if rf is None or not len(rf.part_off) - 1:
        return bend, length
    cls = rf.attrs.get("class")
    ll = np.asarray(rf.lonlat, np.float64)
    co = np.asarray(rf.coord_off, np.int64)
    ro = np.asarray(rf.ring_off, np.int64)
    po = np.asarray(rf.part_off, np.int64)
    for i in range(len(po) - 1):
        if cls is None or str(cls[i]) not in STREET_CLASSES:
            continue
        for r in range(ro[po[i]], ro[po[i + 1]]):
            p = ll[co[r]:co[r + 1]]
            if len(p) < 2:
                continue
            x = (p[:, 0] - lon0) * kx
            y = (p[:, 1] - lat0) * ky
            dx, dy = np.diff(x), np.diff(y)
            L = dnp.hypot(dx, dy)
            mx, my = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
            bx = np.clip(np.floor(mx / GRID_M).astype(np.int64) - gx0, 0, shape[0] - 1)
            by = np.clip(np.floor(my / GRID_M).astype(np.int64) - gy0, 0, shape[1] - 1)
            np.add.at(length, (bx, by), L)
            ok = L > 1.0
            if ok.sum() >= 2:
                h = dnp.arctan2(dy[ok], dx[ok])
                t = np.abs((np.diff(h) + math.pi) % (2 * math.pi) - math.pi)
                t = np.where(t > math.radians(2.0), np.degrees(t), 0.0)
                vx, vy = x[1:][ok][:-1], y[1:][ok][:-1]      # the vertex each turn is at
                np.add.at(bend, (np.clip(np.floor(vx / GRID_M).astype(np.int64) - gx0, 0, shape[0] - 1),
                                 np.clip(np.floor(vy / GRID_M).astype(np.int64) - gy0, 0, shape[1] - 1)), t)
    return bend, length


def of_layer(bf, rf, state):
    """[(band, family) or None] per feature of buildings layer bf (mapgeom.Features, lonlat), its streets from road
    layer rf (the same map cell's; None: neutral bend), state: climate.au_state of the cell. Kept on bf."""
    memo = bf.__dict__.setdefault("_au_era", {})
    k_ = (id(rf), state)
    if k_ in memo:
        return memo[k_]
    n = len(bf.part_off) - 1
    out = [None] * n
    memo[k_] = out
    if n == 0:
        return out
    ll = np.asarray(bf.lonlat, np.float64)
    s, e = _first_rings(bf)
    good = (s >= 0) & (e - s >= 4)
    lat0 = float(ll[:, 1].min() + ll[:, 1].max()) / 2
    lon0 = float(ll[:, 0].min() + ll[:, 0].max()) / 2
    kx, ky = 111320.0 * dmath.cos(math.radians(lat0)), 110540.0
    cls = bf.attrs.get("class")
    # area and centre of every first ring
    A = np.zeros(n)
    cx = np.zeros(n)
    cy = np.zeros(n)
    idx = np.nonzero(good)[0]
    for i in idx:
        r = ll[s[i]:e[i]]
        x = (r[:, 0] - lon0) * kx
        y = (r[:, 1] - lat0) * ky
        A[i] = abs(float((x[:-1] * y[1:]).sum() - (x[1:] * y[:-1]).sum())) / 2
        cx[i], cy[i] = float(x[:-1].mean()), float(y[:-1].mean())
    house = good & (A >= HOUSE_AREA[0]) & (A <= HOUSE_AREA[1])
    if cls is not None:
        house &= np.array([str(c or "").lower() in HOUSE_CLASSES for c in cls])
    if not house.any():
        return out
    xy, owner = _wall_points(ll, s, e, kx, ky, lon0, lat0, idx)
    gap = _gaps(xy, owner, n)
    # neighbourhood means on the grid
    gx = np.floor(cx / GRID_M).astype(np.int64)
    gy = np.floor(cy / GRID_M).astype(np.int64)
    gx0, gy0 = int(gx[good].min()) - 1, int(gy[good].min()) - 1
    shape = (int(gx[good].max()) - gx0 + 2, int(gy[good].max()) - gy0 + 2)
    hx, hy = gx[house] - gx0, gy[house] - gy0
    cnt = np.zeros(shape)
    sA = np.zeros(shape)
    sG = np.zeros(shape)
    hg = np.minimum(gap[house], GAP_MAX)
    np.add.at(cnt, (hx, hy), 1.0)
    np.add.at(sA, (hx, hy), dnp.log(A[house]))
    np.add.at(sG, (hx, hy), hg)
    nC, nA, nG = (_box_sum(g, NBHD_BINS) for g in (cnt, sA, sG))
    bend, length = _bend_grid(rf, kx, ky, lon0, lat0, gx0, gy0, shape)
    nB, nL = _box_sum(bend, BEND_BINS), _box_sum(length, BEND_BINS)
    c_ = np.maximum(nC[hx, hy], 1.0)
    logA_n, gap_n = nA[hx, hy] / c_, nG[hx, hy] / c_
    b_ = np.where(nL[hx, hy] > 200.0, nB[hx, hy] / np.maximum(nL[hx, hy] / 1000.0, 1e-9), 220.0)
    logb = dnp.log(np.maximum(b_, BEND_MIN))
    hlat = lat0 + cy[house] / ky
    hlon = lon0 + cx[house] / kx
    d, wd = centre_rings(hlat, hlon)
    logd = dnp.log(np.maximum(d, 0.05))
    sc = (1.0 - OWN_W) * _scores(logd, wd, logA_n, gap_n, logb) + OWN_W * _scores(logd, wd, dnp.log(A[house]), hg, logb)
    band = np.argmax(sc, 1)
    for j, i in enumerate(np.nonzero(house)[0]):
        b = BANDS[int(band[j])]
        out[i] = (b, family(b, state, float(gap_n[j])))
    return out


# ------------------------------------------------------------------------------------------- the families' looks
# What plan() takes from a family (buildings.py reads these where it would take the region's Style). Roofs: (material
# key, [tint suffixes]) with a weight; "cb" Colorbond (QLD_METAL: 0 Monument, 1 Surfmist, 2 Shale Grey (reads as
# galvanised iron), 3 Woodland Grey, 4 Basalt, 5 Windspray, 6 Dune, 7 Classic Cream, 8 Paperbark, 9 Jasper, 10 Manor
# Red (red oxide), 11 Deep Ocean, 12 Cottage Green), "tile" (QLD_TILE: 0-2 terracotta, 3 charcoal concrete). Walls:
# weights of weatherboard (QLD_SIDING: 0 white, 1 cream, 2 pale grey, 3 heritage green, 4 pale blue, 5 mint, 6 pale
# pink, 7 pale yellow), render and face brick (QLD_BRICK: 0 cream, 1 blond, 2 red-brown, 3 chocolate, 4 salmon).
class Family:
    __slots__ = ("name", "one", "hipped", "pitch", "roofs", "siding", "render", "brick", "sidings", "bricks",
                 "high", "low", "porch", "eave", "garage", "ver")

    def __init__(self, name, one, hipped, pitch, roofs, siding, render, brick, sidings, bricks, high=0.0, low=0.0,
                 porch=0.0, eave=(0.45, 0.15), garage=(0.0, 0.0, 0.0), ver=(0.0, 0.0, 0.0)):
        self.name, self.one, self.hipped, self.pitch, self.roofs = name, one, hipped, pitch, roofs
        self.siding, self.render, self.brick, self.sidings, self.bricks = siding, render, brick, sidings, bricks
        self.high, self.low, self.porch, self.eave = high, low, porch, eave
        self.garage = garage        # shares: a double garage in the front wall, a single one beside, one at the back
        self.ver = ver              # shares of a porch that is a verandah the whole front long, one wrapping round one
                                    # corner, round both (else the small porch by the door)

    def pick_ver(self, u):
        """"full", "wrap1", "wrap2" or None (the small porch)."""
        acc = 0.0
        for kind, share in zip(("full", "wrap1", "wrap2"), self.ver):
            acc += share
            if u < acc:
                return kind
        return None

    def pick_garage(self, u):
        """"front", "side", "rear" or None."""
        acc = 0.0
        for kind, share in zip(("front", "side", "rear"), self.garage):
            acc += share
            if u < acc:
                return kind
        return None

    def pick_pitch(self, u):
        return self.pitch[0] + self.pitch[1] * (2.0 * u - 1.0)

    def pick_roof(self, u, v):
        """(material key, tint suffix) by two uniforms."""
        tot = sum(w for w, _, _ in self.roofs)
        acc = 0.0
        for w, mat, tints in self.roofs:
            acc += w / tot
            if u < acc:
                break
        return mat, tints[min(int(v * len(tints)), len(tints) - 1)]

    def pick_wall(self, u):
        """"siding", "render" or "brick"."""
        tot = self.siding + self.render + self.brick
        if u < self.siding / tot:
            return "siding"
        return "render" if u < (self.siding + self.render) / tot else "brick"

    @staticmethod
    def pick(seq, u):
        return seq[min(int(u * len(seq)), len(seq) - 1)]


_GALV_OLD = ("q2", "q2", "q2", "q10", "q12", "q1", "q3")       # old iron roofs: galvanised, red oxide, green, ...
_TERRA = ("q0", "q1", "q2")
FAMILIES = {f.name: f for f in (
    Family("queenslander", 1.0, 0.85, (30.0, 4.0), ((1, "cb", _GALV_OLD),), 1.0, 0.0, 0.0,
           ("q0", "q0", "q0", "q1", "q1", "q2", "q4"), (), high=0.65, low=0.3, porch=0.85, eave=(0.35, 0.15), garage=(0.0, 0.1, 0.1),
           ver=(0.4, 0.3, 0.15)),
    Family("postwar_highset", 1.0, 0.55, (22.0, 3.0), ((6, "cb", ("q2", "q2", "q1", "q3", "q10")), (4, "tile", _TERRA)),
           0.85, 0.0, 0.15, ("q0", "q1", "q4", "q5", "q6", "q7", "q2"), ("q2", "q0"), high=0.45, low=0.35,
           porch=0.15, eave=(0.3, 0.15), garage=(0.0, 0.2, 0.05)),
    Family("postwar", 1.0, 0.5, (22.0, 3.0), ((35, "cb", ("q2", "q10", "q1")), (65, "tile", _TERRA)),
           0.75, 0.0, 0.25, ("q0", "q1", "q4", "q5", "q6", "q7", "q5", "q4"), ("q2", "q0", "q4"), low=0.5,
           porch=0.1, eave=(0.3, 0.15), garage=(0.0, 0.3, 0.15)),
    Family("brick_veneer", 0.9, 0.85, (21.0, 2.0), ((85, "tile", ("q0", "q1", "q2", "q2", "q3")), (15, "cb", ("q1", "q2", "q3"))),
           0.0, 0.1, 0.9, ("q0", "q1"), ("q0", "q0", "q1", "q3", "q4", "q2"), porch=0.1, eave=(0.55, 0.1), garage=(0.15, 0.45, 0.0)),
    Family("project", 0.6, 0.9, (22.5, 1.0), ((80, "tile", ("q2", "q3", "q0", "q3")), (20, "cb", ("q1", "q6", "q3"))),
           0.0, 0.15, 0.85, ("q0",), ("q1", "q1", "q3", "q2", "q0"), porch=0.15, eave=(0.45, 0.15), garage=(0.85, 0.0, 0.0)),
    Family("estate", 0.55, 0.85, (23.0, 2.0), ((65, "cb", ("q0", "q0", "q3", "q3", "q4", "q5", "q1")), (35, "tile", ("q3",))),
           0.0, 0.6, 0.4, ("q0",), ("q0", "q1", "q3"), porch=0.0, eave=(0.3, 0.2), garage=(0.95, 0.0, 0.0)),
    Family("federation", 0.95, 0.8, (36.0, 3.0), ((75, "tile", ("q0", "q1")), (25, "cb", ("q10", "q2"))),
           0.15, 0.0, 0.85, ("q1", "q3"), ("q2", "q2", "q2", "q3"), low=0.0, porch=0.7, eave=(0.35, 0.15), garage=(0.0, 0.1, 0.5),
           ver=(0.35, 0.4, 0.0)),
    Family("bungalow", 1.0, 0.2, (27.0, 2.0), ((60, "tile", _TERRA), (40, "cb", ("q2", "q10", "q12"))),
           0.5, 0.0, 0.5, ("q1", "q1", "q3", "q0"), ("q2", "q3"), porch=0.6, eave=(0.6, 0.2), garage=(0.0, 0.1, 0.55)),
    Family("victorian_cottage", 0.9, 0.6, (30.0, 3.0), ((1, "cb", _GALV_OLD),), 0.5, 0.2, 0.3,
           ("q0", "q1", "q4", "q3"), ("q2", "q0"), porch=0.7, eave=(0.3, 0.1), garage=(0.0, 0.0, 0.15),
           ver=(0.85, 0.0, 0.0)),
    Family("terrace", 0.6, 0.3, (30.0, 2.0), ((1, "cb", _GALV_OLD),), 0.2, 0.5, 0.3,
           ("q0", "q1", "q4"), ("q2", "q0", "q3"), porch=0.6, eave=(0.2, 0.1)),
    # attached houses (au_attached.py kinds; plan claude.ai/artifact/4WuewrGGFDfFajqWNNhz4H): Sydney's Victorian terraces
    # two storeys, painted render; Melbourne's and Adelaide's mostly one, bichrome brick; Federation and inter-war
    # semis under terracotta; post-war brick duplexes; townhouses (1980 on) two storeys with a front garage
    Family("terrace_syd", 0.3, 0.0, (30.0, 3.0), ((1, "cb", _GALV_OLD),), 0.0, 0.6, 0.4,
           ("q0", "q1", "q4"), ("q2", "q0", "q3"), porch=0.0, eave=(0.15, 0.05), ver=(1.0, 0.0, 0.0)),
    Family("terrace_mel", 0.6, 0.0, (30.0, 3.0), ((1, "cb", _GALV_OLD),), 0.0, 0.35, 0.65,
           ("q0", "q1", "q4"), ("q2", "q0", "q3", "q1"), porch=0.0, eave=(0.15, 0.05), ver=(1.0, 0.0, 0.0)),
    Family("semi", 0.95, 0.85, (32.0, 3.0), ((70, "tile", ("q0", "q1")), (30, "cb", ("q10", "q2"))),
           0.0, 0.15, 0.85, ("q1", "q3"), ("q2", "q2", "q3"), porch=0.7, eave=(0.35, 0.1), garage=(0.0, 0.0, 0.1),
           ver=(0.6, 0.0, 0.0)),
    Family("duplex", 0.95, 0.9, (22.0, 2.0), ((85, "tile", _TERRA), (15, "cb", ("q2", "q1"))),
           0.0, 0.1, 0.9, ("q0", "q1"), ("q0", "q1", "q3", "q4"), porch=0.2, eave=(0.45, 0.1), garage=(0.0, 0.5, 0.0)),
    Family("townhouse", 0.25, 0.6, (22.0, 2.0), ((60, "cb", ("q0", "q3", "q4", "q1")), (40, "tile", ("q3", "q2"))),
           0.0, 0.5, 0.5, ("q0",), ("q1", "q3", "q2", "q0"), porch=0.1, eave=(0.3, 0.1), garage=(0.85, 0.0, 0.0)),
    Family("homestead", 1.0, 0.95, (28.0, 3.0), ((1, "cb", ("q2", "q2", "q10", "q12", "q1")),), 0.8, 0.0, 0.2,
           ("q0", "q0", "q1"), ("q2", "q0"), high=0.3, low=0.45, porch=0.9, eave=(0.45, 0.15),
           ver=(0.15, 0.3, 0.5)),
)}
OLD_BANDS = ("pre1890", "1890-1915", "1915-45")


def band_of_year(y):
    """The era band of a construction year (OSM start_date)."""
    for b, top in zip(BANDS, (1890, 1915, 1945, 1965, 1980, 2000)):
        if y < top:
            return b
    return BANDS[-1]


def family_of(attrs, lat, lon, rural):
    """The Family of an Australian house from tile_buildings' at["_au_era"] (band, family), its OSM year where mapped
    (that band, the family by state), rural: an old house in the country is a homestead. None: no era."""
    got = attrs.get("_au_era")
    if got is None:
        return None
    band, name = got
    y = attrs.get("_year") or attrs.get("_osm_year")
    try:
        y = int(str(y)[:4]) if y is not None else None
    except ValueError:
        y = None
    if y is not None and 1788 <= y <= 2100:
        band = band_of_year(y)
        import climate
        name = family(band, climate.au_state(lat, lon), 3.0 if name != "terrace" else 0.0)
    if rural and band in OLD_BANDS:
        name = "homestead"
    return FAMILIES.get(name)


ATTACHED_SOUTH = frozenset(("VIC", "SA", "TAS"))     # Melbourne's / Adelaide's / Hobart's terraces


def attached_family(kind, state):
    """The Family of an attached house (au_attached kind: terrace, semi, duplex, townhouse) in a state."""
    if kind == "terrace":
        return FAMILIES["terrace_mel" if state in ATTACHED_SOUTH else "terrace_syd"]
    return FAMILIES.get(kind)
