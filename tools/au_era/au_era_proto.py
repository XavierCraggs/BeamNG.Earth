"""Prototype: era band + house family for Australian houses from footprint size, neighbour gaps and distance to centre."""
import math
import numpy as np

BANDS = ("pre1890", "1890-1915", "1915-45", "1945-65", "1965-80", "1980-2000", "2000+")
# band centroids: (normalised distance d', footprint m2, wall-to-wall gap m)
# and street turning (degrees of bend per km of local street: grids ~100-200, curved estates 400+)
CENT = {"pre1890": (0.45, 130, 1.0, 140), "1890-1915": (0.85, 190, 2.6, 140), "1915-45": (1.0, 165, 2.8, 160),
        "1945-65": (1.6, 130, 3.3, 200), "1965-80": (1.9, 175, 3.4, 230), "1980-2000": (2.6, 210, 2.7, 350),
        "2000+": (3.6, 245, 1.5, 450)}
SIG = (0.40, 0.22, 0.9, 0.45)     # log d', log A, gap, log turn
CENTRES = [  # name, lat, lon, population
    # (the 1947 census population: the old rings' size, set before the post-war boom)
    ("Sydney", -33.8688, 151.2093, 1.48e6), ("Melbourne", -37.8136, 144.9631, 1.23e6), ("Brisbane", -27.4698, 153.0251, 0.40e6),
    ("Perth", -31.9523, 115.8613, 0.27e6), ("Adelaide", -34.9285, 138.6007, 0.38e6), ("Hobart", -42.8821, 147.3272, 0.077e6),
    ("Darwin", -12.4634, 130.8456, 0.02e6), ("Canberra", -35.2809, 149.1300, 0.05e6),
    ("Yeppoon", -23.1295, 150.7445, 1.8e4), ("Rockhampton", -23.3791, 150.5100, 8.0e4)]

def scale_km(pop):
    return max(0.7, 8.7 * math.sqrt(pop / 1e6))

def dnorm(lat, lon):
    """(d', weight): the distance to the nearest centre in its rings, and how much distance says there (a small
    town's old core is a few streets: its distance says little)."""
    best = (99.0, 0.0)
    for _, la, lo, pop in CENTRES:
        d = math.hypot((lon - lo) * 111.32 * math.cos(math.radians(la)), (lat - la) * 110.54) / scale_km(pop)
        if d < best[0]:
            best = (d, min(1.0, pop / 1e5))
    return best

def band_scores(dn, A, gap, turn, wd=1.0):
    out = {}
    for b, (cd, ca, cg, ct) in CENT.items():
        z = wd * ((math.log(max(dn, 0.05)) - math.log(cd)) / SIG[0]) ** 2 + ((math.log(A) - math.log(ca)) / SIG[1]) ** 2 \
            + ((min(gap, 8.0) - cg) / SIG[2]) ** 2 + ((math.log(max(turn, 40)) - math.log(ct)) / SIG[3]) ** 2
        out[b] = -0.5 * z
    return out

def family(band, state, gap, A):
    old = band in ("pre1890", "1890-1915", "1915-45")
    if state in ("QLD", "NT"):
        if old: return "queenslander"
        if band == "1945-65": return "postwar_highset"
    else:
        if band == "pre1890": return "terrace" if gap < 1.2 else "victorian_cottage"
        if band == "1890-1915": return "federation"
        if band == "1915-45": return "bungalow"
        if band == "1945-65": return "postwar"
    return {"1965-80": "brick_veneer", "1980-2000": "project", "2000+": "estate"}[band]

def classify(houses, lat0, lon0, state, turn_at, R=120.0):
    """houses: list of dicts with c (local xy m, relative to lat0/lon0), A, gap. Adds band, family."""
    C = np.array([h["c"] for h in houses]); A = np.array([h["A"] for h in houses]); G = np.array([h["gap"] for h in houses])
    kx = 111320 * math.cos(math.radians(lat0))
    for i, h in enumerate(houses):
        d = np.hypot(*(C - C[i]).T); m = d < R
        nA, nG = float(np.median(A[m])), float(np.median(G[m]))
        dn, wd = dnorm(lat0 + h["c"][1] / 110540, lon0 + h["c"][0] / kx)
        t = turn_at(h["c"])
        s = band_scores(dn, nA, nG, t, wd)
        # the house's own size counts a little (a big new house among small old ones: infill)
        own = band_scores(dn, h["A"], h["gap"], t, wd)
        tot = {b: 0.75 * s[b] + 0.25 * own[b] for b in BANDS}
        h["band"] = max(BANDS, key=lambda b: tot[b]); h["dn"] = dn; h["nA"], h["nG"], h["t"] = nA, nG, t
        h["family"] = family(h["band"], state, nG, h["A"])
    return houses
