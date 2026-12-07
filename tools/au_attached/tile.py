"""One 256 m tile of an au_era suburb pickle through the real pipeline (tile_buildings, doors, build) with and without
attached houses (BNE_AU_ATTACHED): times, triangles, kinds, and a rendered view of the tile's middle.

    python3 tools/au_attached/tile.py paddington_nsw [--out DIR] [--dx 0 --dy 0]
"""
import argparse, collections, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools"), str(ROOT / "tools" / "au_era")]
import pickle  # noqa: E402
import geodesy, buildings as b  # noqa: E402


def run(name, on, dx, dy, size=256.0):
    d = pickle.load(open(ROOT / "tools" / "au_era" / "data" / f"{name}.pkl", "rb"))
    f = geodesy.EnuFrame(d["lat"], d["lon"])
    x0, y0 = dx - size / 2, dy - size / 2
    x1, y1 = x0 + size, y0 + size
    b.AU_ATTACHED = on
    zero = lambda la, lo: np.zeros(np.shape(la))  # noqa: E731
    t = time.perf_counter()
    rx = b.road_lines(f, [d["roads"]], x0, y0)
    items = b.tile_buildings(f, x0, y0, x1, y1, [d["buildings"]], zero, roads_xy=rx, road_layers=[d["roads"]])
    t1 = time.perf_counter()
    lines = [(ln, 4.0) for ln in rx]
    b.doors(items, lines, 0.0, 0.0, [], z_at=lambda x, y: np.zeros(len(x)))
    t2 = time.perf_counter()
    near = [it for it in items if np.abs(it[0].ring.mean(0) - size / 2).max() < 60]
    mesh = b.build(items)
    t3 = time.perf_counter()
    ntri = 0 if mesh is None else len(mesh[2]) if isinstance(mesh, tuple) else 0
    kinds = collections.Counter((s.qld or {}).get("att") for s, _, _ in items)
    print(f"{name} attached={'on' if on else 'off'}: {len(items)} buildings, plan {1000 * (t1 - t):.0f} ms, doors "
          f"{1000 * (t2 - t1):.0f} ms, build {1000 * (t3 - t2):.0f} ms, tris {ntri}; kinds {dict(kinds)}")
    return items, near, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--out")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0)
    a = ap.parse_args()
    run(a.name, False, a.dx, a.dy)
    items, near, lines = run(a.name, True, a.dx, a.dy)
    if a.out:
        import preview_au_houses as pv
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        img = pv.render(pv.house_tris(near), lambda x, y: 0.0, (-70, 35, np.array([128.0, 128.0, 2.0]), 110),
                        size=(1100, 800))
        img.save(out / f"{a.name}_tile.png")


if __name__ == "__main__":
    main()
