"""Save (or compare against) the AU house pipeline's output on 3 tiles: every building's near and far mesh, the door /
fence rows and the drives, and the era layer (tools/au_era/data pickles). For speed-ups that must not change a thing.

    python3 tools/au_attached/baseline.py save DIR | compare DIR [--skip lite,...] [--all]

--skip leaves parts out of the comparison (era, rows, drives, near, lite): for a change meant to touch only those.
"""
import pickle, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "server")]
import buildings as b, geodesy, au_era  # noqa: E402

TILES = {"fitzroy_vic": (-400, 400), "paddington_qld": (300, 500), "kellyville_ridge_nsw": (-100, -400)}
STATE = {"fitzroy_vic": "VIC", "paddington_qld": "QLD", "kellyville_ridge_nsw": "NSW"}
if "--all" in sys.argv:     # (the densest tiles of three more suburbs: tools/au_era/fetch.py pulls them too)
    TILES.update({"fitzroy_vic@2": (-128, -128), "paddington_nsw": (-128, -128), "west_end_qld": (384, -128),
                  "new_farm_qld": (-384, 384), "yeppoon_qld": (0, 0), "haberfield_nsw": (0, 0), "north_lakes_qld": (0, 0)})
    STATE.update({"fitzroy_vic@2": "VIC", "paddington_nsw": "NSW", "west_end_qld": "QLD", "new_farm_qld": "QLD", "yeppoon_qld": "QLD",
                  "haberfield_nsw": "NSW", "north_lakes_qld": "QLD"})


def run(name, dx, dy):
    d = pickle.load(open(ROOT / "tools" / "au_era" / "data" / f"{name.split('@')[0]}.pkl", "rb"))
    out, t = {}, {}
    t0 = time.perf_counter()
    out["era"] = au_era.of_layer(d["buildings"], d["roads"], STATE[name])
    t["era"] = time.perf_counter() - t0
    f = geodesy.EnuFrame(d["lat"], d["lon"])
    x0, y0 = dx - 128, dy - 128
    zero = lambda la, lo: np.zeros(np.shape(la))  # noqa: E731
    rx = b.road_lines(f, [d["roads"]], x0, y0)
    t0 = time.perf_counter()
    items = b.tile_buildings(f, x0, y0, x0 + 256, y0 + 256, [d["buildings"]], zero, roads_xy=rx, road_layers=[d["roads"]])
    t["tile"] = time.perf_counter() - t0
    drives = []
    t0 = time.perf_counter()
    out["rows"] = b.doors(items, [(ln, 4.0) for ln in rx], 0.0, 0.0, drives, z_at=lambda x, y: np.zeros(len(x)))
    t["doors"] = time.perf_counter() - t0
    out["drives"] = drives
    t0 = time.perf_counter()
    out["near"] = [b.build([it]) for it in items]
    t["build"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out["lite"] = [b.build([it], lite=True) for it in items]
    t["lite"] = time.perf_counter() - t0
    return out, t


def same(a, b_, path, bad):
    if isinstance(a, dict):
        if set(a) != set(b_):
            bad.append(f"{path}: keys")
            return
        for k in a:
            same(a[k], b_[k], f"{path}.{k}", bad)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b_):
            bad.append(f"{path}: len {len(a)} != {len(b_)}")
            return
        for i, (x, y) in enumerate(zip(a, b_)):
            same(x, y, f"{path}[{i}]", bad)
    elif isinstance(a, np.ndarray):
        if a.shape != np.shape(b_):
            bad.append(f"{path}: shape {a.shape} != {np.shape(b_)}")
        elif a.dtype.kind in "fc" and not np.allclose(a, b_, atol=1e-6, rtol=0, equal_nan=True):
            bad.append(f"{path}: max diff {np.nanmax(np.abs(a - b_)):.3g}")
        elif a.dtype.kind not in "fc" and not np.array_equal(a, b_):
            bad.append(f"{path}: differs")
    elif isinstance(a, float):
        if not (abs(a - b_) <= 1e-6 or (a != a and b_ != b_)):
            bad.append(f"{path}: {a} != {b_}")
    elif a != b_ and not (a is None and b_ is None):
        bad.append(f"{path}: {str(a)[:40]} != {str(b_)[:40]}")


def main():
    mode, d = sys.argv[1], Path(sys.argv[2])
    skip = sys.argv[sys.argv.index("--skip") + 1].split(",") if "--skip" in sys.argv else []
    d.mkdir(parents=True, exist_ok=True)
    for name, (dx, dy) in TILES.items():
        run(name, dx, dy)                                   # (warm)
        out, t = run(name, dx, dy)
        tt = " ".join(f"{k} {v * 1000:.0f}" for k, v in t.items())
        if mode == "save":
            pickle.dump(out, open(d / f"{name}.pkl", "wb"))
            print(name, "saved;", tt, "ms")
        else:
            ref = pickle.load(open(d / f"{name}.pkl", "rb"))
            for k in skip:
                ref.pop(k, None)
                out.pop(k, None)
            bad = []
            same(_plain(ref), _plain(out), name, bad)
            print(name, "SAME" if not bad else f"{len(bad)} DIFFS: " + "; ".join(bad[:6]), ";", tt, "ms")


def _plain(o):
    """Meshes and rows as numpy / lists (bld meshes are tuples of arrays already)."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return o
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


if __name__ == "__main__":
    main()
