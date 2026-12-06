import sys, pickle, math, json
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "server"))
HOUSE = {"", "house", "residential", "detached", "semidetached_house", "bungalow", "terrace", "yes"}

def load(name):
    d = pickle.load(open(f"data/{name}.pkl", "rb"))
    lat0, lon0 = d["lat"], d["lon"]
    kx = 111320 * math.cos(math.radians(lat0)); ky = 110540
    loc = lambda a: np.c_[(a[:, 0] - lon0) * kx, (a[:, 1] - lat0) * ky]
    b = d["buildings"]; houses = []
    for i in range(len(b.attrs["cx"])):
        cls = str(b.attrs["class"][i] or "").lower()
        p = b.parts(i)
        if not p: continue
        ring = loc(np.asarray(p[0][0]))
        houses.append((cls, ring))
    r = d["roads"]; roads = []
    for i in range(len(r.attrs["cx"])):
        c = str(r.attrs["class"][i] or "")
        if c in ("footway", "cycleway", "path", "steps", "pedestrian", "track", "bridleway"): continue
        for part in r.parts(i):
            for ring in part:
                roads.append((c, loc(np.asarray(ring))))
    return lat0, lon0, houses, roads

def area(r):
    x, y = r[:, 0], r[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2

def obox(r):
    best = None
    c = r.mean(0); q = r - c
    for k in range(len(r) - 1):
        e = r[k + 1] - r[k]; L = np.hypot(*e)
        if L < 0.5: continue
        u = e / L; v = np.array([-u[1], u[0]])
        a, b = q @ u, q @ v
        A = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or A < best[0]: best = (A, a.max() - a.min(), b.max() - b.min())
    return best

def house_feats(houses):
    out = []
    for cls, r in houses:
        if cls not in HOUSE: continue
        A = area(r)
        if not 45 <= A <= 500: continue
        ob = obox(r)
        if ob is None: continue
        L, W = max(ob[1], ob[2]), min(ob[1], ob[2])
        out.append(dict(c=r[:-1].mean(0), A=A, fill=A / ob[0], L=L, W=W, nv=len(r) - 1, ring=r))
    return out

def gaps(hs, allr):
    # nearest wall-to-wall gap: vertex sampling of all buildings (every 1 m along edges)
    pts, own = [], []
    for j, r in enumerate(allr):
        for k in range(len(r) - 1):
            a, b = r[k], r[k + 1]; n = max(1, int(np.hypot(*(b - a))))
            t = np.arange(n) / n
            pts.append(a + np.outer(t, b - a)); own += [j] * n
    P = np.vstack(pts); own = np.array(own)
    cell = 20.0; key = np.floor(P / cell).astype(int)
    grid = {}
    for idx, kk in enumerate(map(tuple, key)): grid.setdefault(kk, []).append(idx)
    res = []
    for h in hs:
        j = h["j"]; mine = P[own == j]; best = 99.0
        ks = set(map(tuple, np.floor(mine / cell).astype(int)))
        cand = set()
        for (x, y) in ks:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1): cand.update(grid.get((x + dx, y + dy), ()))
        cand = np.array(sorted(cand)); cand = cand[own[cand] != j]
        if len(cand):
            Q = P[cand]
            d = np.sqrt(((mine[:, None, :] - Q[None, :, :]) ** 2).sum(-1)).min()
            best = min(best, d)
        res.append(best)
    return res

def road_feats(roads, c, R=250.0):
    """grid score (share of length within 10 deg of the dominant orthogonal pair), sinuosity, dead ends / km"""
    segs = []; ends = []
    for cls, r in roads:
        if cls in ("motorway", "trunk", "service", "unknown"): continue
        if np.hypot(*(r.mean(0) - c)) > R: continue
        ends += [tuple(np.round(r[0])), tuple(np.round(r[-1]))]
        for k in range(len(r) - 1):
            e = r[k + 1] - r[k]; segs.append((math.atan2(e[1], e[0]) % (math.pi / 2), np.hypot(*e)))
    if not segs: return dict(grid=0, sinu=1, dead=0, rlen=0)
    ang = np.array([s[0] for s in segs]); w = np.array([s[1] for s in segs])
    best = 0
    for a0 in np.radians(np.arange(0, 90, 2)):
        d = np.abs((ang - a0 + math.pi / 4) % (math.pi / 2) - math.pi / 4)
        best = max(best, w[d < math.radians(8)].sum() / w.sum())
    # sinuosity per road feature
    sin = []
    for cls, r in roads:
        if cls in ("motorway", "trunk", "service", "unknown") or np.hypot(*(r.mean(0) - c)) > R: continue
        L = np.hypot(*np.diff(r, axis=0).T).sum(); ch = np.hypot(*(r[-1] - r[0]))
        if L > 30: sin.append((L / max(ch, 1), L))
    sinu = sum(a * l for a, l in sin) / max(sum(l for _, l in sin), 1) if sin else 1
    from collections import Counter
    cnt = Counter(ends)
    dead = sum(1 for p, n in cnt.items() if n == 1 and np.hypot(p[0] - c[0], p[1] - c[1]) < R * 0.9)
    return dict(grid=best, sinu=sinu, dead=dead / (w.sum() / 1000), rlen=w.sum())

if __name__ == "__main__":
    for name in sys.argv[1:]:
        lat0, lon0, houses, roads = load(name)
        allr = [r for _, r in houses]
        hs = house_feats(houses)
        idx = {id(r): j for j, r in enumerate(allr)}
        for h in hs: h["j"] = idx[id(h["ring"])]
        inner = [h for h in hs if np.hypot(*h["c"]) < 450]
        g = gaps(inner, allr)
        A = np.array([h["A"] for h in inner])
        rf = road_feats(roads, np.zeros(2), 450)
        dens = len(inner) / (math.pi * 0.45 ** 2 * 100)
        print(f"{name:22s} n={len(inner):4d} A med {np.median(A):5.0f} p25 {np.percentile(A,25):4.0f} p75 {np.percentile(A,75):4.0f}"
              f" gap med {np.median(g):4.1f} dens/ha {dens:4.1f} fill {np.median([h['fill'] for h in inner]):.2f}"
              f" nv {np.median([h['nv'] for h in inner]):.0f} grid {rf['grid']:.2f} sinu {rf['sinu']:.2f} dead/km {rf['dead']:.1f}")
