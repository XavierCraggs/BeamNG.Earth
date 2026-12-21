"""Attached-house detection (server/au_attached.py) over the au_era suburb pickles (tools/au_era/fetch.py): kind counts,
rows split, the time it takes, and a top-down plot (--plot out.png) of a 300 m square at the centre.

    python3 tools/au_attached/check.py paddington_nsw fitzroy_vic [--plot DIR]
"""
import argparse, collections, math, os, pickle, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "server"))
import au_era, au_attached, buildings as b  # noqa: E402

STATE = {"paddington_nsw": "NSW", "fitzroy_vic": "VIC", "haberfield_nsw": "NSW", "lalor_park_nsw": "NSW",
         "kellyville_ridge_nsw": "NSW", "norwood_sa": "SA", "paddington_qld": "QLD", "castle_hill_nsw": "NSW"}


def load(name, half=650.0):
    d = pickle.load(open(os.path.join(ROOT, "tools", "au_era", "data", f"{name}.pkl"), "rb"))
    bf, rf = d["buildings"], d["roads"]
    lat0, lon0 = d["lat"], d["lon"]
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110540.0
    era = au_era.of_layer(bf, rf, STATE.get(name, "NSW"))
    rings, attrs = [], []
    for i in range(len(bf.kind)):
        parts = bf.parts(i)
        if not parts or not parts[0]:
            continue
        p = np.asarray(parts[0][0], np.float64)
        xy = np.c_[(p[:, 0] - lon0) * kx, (p[:, 1] - lat0) * ky]
        if np.abs(xy.mean(0)).max() > half:
            continue
        r = b.clean_ring(xy)
        if r is None:
            continue
        at = {"class": str(bf.attrs["class"][i]), "seed_id": f"{name}{i}", "_au_era": era[i] if era else None,
              "src": str(bf.attrs["src_dataset"][i])}
        if at["src"].startswith("Microsoft"):
            at["ml"] = True
        rings.append(r), attrs.append(at)
    roads = []
    for i in range(len(rf.kind)):
        for part in rf.parts(i) or ():
            for ln in part:
                p = np.asarray(ln, np.float64)
                if len(p) >= 2:
                    roads.append(np.c_[(p[:, 0] - lon0) * kx, (p[:, 1] - lat0) * ky])
    return rings, attrs, roads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--plot")
    a = ap.parse_args()
    for name in a.names:
        rings, attrs, roads = load(name)
        n0 = len(rings)
        t = time.perf_counter()
        R, A, L, M = au_attached.prepare(rings, attrs, [None] * n0, [0.0] * n0, roads)
        dt = time.perf_counter() - t
        att = [x.get("_au_att") for x in A]
        kinds = collections.Counter(x["kind"] for x in att if x)
        split = sum(1 for x in A if x.get("_au_row") is not None)
        house = sum(1 for r, x in zip(R, A) if x.get("_au_era") is not None and 25 < au_attached._area(r) < 600)
        print(f"{name}: {n0} rings -> {len(R)} ({split} houses from split rows); AU houses {house}, attached "
              f"{sum(kinds.values())} {dict(kinds)}; groups n: {collections.Counter(min(x['n'], 6) for x in att if x)}; "
              f"{dt * 1000:.0f} ms ({dt * 1000 / max(len(R), 1) * 300:.0f} ms per 300 rings)")
        if a.plot:
            plot(name, R, A, roads, a.plot)


def plot(name, R, A, roads, out, half=150.0):
    from PIL import Image, ImageDraw
    S = 4
    im = Image.new("RGB", (int(2 * half * S), int(2 * half * S)), "white")
    dr = ImageDraw.Draw(im)
    f = lambda p: [((x + half) * S, (half - y) * S) for x, y in p]  # noqa: E731
    for ln in roads:
        dr.line(f(ln), fill=(200, 200, 200), width=6)
    col = {"terrace": (200, 60, 60), "semi": (60, 140, 60), "duplex": (60, 60, 200), "townhouse": (200, 140, 0)}
    for r, at in zip(R, A):
        x = at.get("_au_att")
        c = col[x["kind"]] if x else (235, 235, 235)
        dr.polygon(f(r), fill=c, outline=(0, 0, 0) if at.get("_au_row") is None else (255, 0, 255))
        if x:
            for p, q in x["party"]:
                dr.line(f([p, q]), fill=(0, 0, 0), width=3)
    os.makedirs(out, exist_ok=True)
    im.save(os.path.join(out, f"{name}_attached.png"))


if __name__ == "__main__":
    main()
