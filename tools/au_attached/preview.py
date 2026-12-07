"""Render a street of each attached Australian kind (server/au_attached.py) outside BeamNG with
tools/preview_au_houses.py's renderer (CPU z-buffer, material tints over grey; not a game screenshot).

    python3 tools/au_attached/preview.py out_dir [--only KIND]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tools"))
import au_attached  # noqa: E402
import buildings as b  # noqa: E402
import preview_au_houses as pv  # noqa: E402

SYD, MEL = (-33.884, 151.229), (-37.799, 144.978)
# name: (band, where, unit w x d m, units per group, groups, gap between groups m)
KINDS = {
    "terrace_syd": ("pre1890", SYD, (5.0, 15.0), 6, 1, 0.0),
    "terrace_mel": ("pre1890", MEL, (5.4, 14.0), 6, 1, 0.0),
    "semi": ("1890-1915", SYD, (7.5, 14.0), 2, 2, 4.0),
    "duplex": ("1945-65", SYD, (8.0, 11.0), 2, 2, 5.0),
    "townhouse": ("2000+", SYD, (6.0, 11.0), 4, 1, 0.0),
}


def street(name):
    band, (lat, lon), (w, d), per, groups, gap = KINDS[name]
    rings, attrs = [], []
    x = 0.0
    rng = np.random.default_rng(3)
    for g in range(groups):
        for k in range(per):
            ww = w * rng.uniform(0.95, 1.05)
            rings.append(np.array([(x, 0), (x + ww, 0), (x + ww, d), (x, d)], float))
            attrs.append({"class": "", "seed_id": f"{name}{g}{k}", "_au_era": (band, "terrace" if band == "pre1890" else "x")})
            x += ww
        x += gap
    n = len(rings)
    rings, attrs, _, _ = au_attached.prepare(rings, attrs, [None] * n, [0.0] * n,
                                             [np.array([(-20.0, -12.0), (x + 20.0, -12.0)])])
    items = [(b.plan(r, at, lat=lat, lon=lon), 0.0, 0.0) for r, at in zip(rings, attrs)]
    return b._au_pairs(items), x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name in KINDS:
        if a.only and a.only != name:
            continue
        items, L = street(name)
        b.doors(items, [(np.array([(-20.0, -12.0), (L + 20.0, -12.0)]), 4.0)], 0.0, 0.0, [],
                z_at=lambda x, y: np.zeros(len(x)))
        img = pv.render(pv.house_tris(items), lambda x, y: 0.0, (-70, 22, np.array([L / 2, 4, 4.0]), L * 0.8 + 10),
                        size=(900, 520))
        ImageDraw.Draw(img).text((10, 8), name, fill=(0, 0, 0))
        img.save(out / f"{name}.png")
        tiles.append(img)
        s = items[1][0]
        print(name, s.floors, s.roof, round(s.pitch or 0), s.roof_mat, s.wall or s.facade, s.qld and s.qld.get("fam"),
              "att", s.ring is not None)
    if len(tiles) > 1:
        W, H = tiles[0].size
        sheet = Image.new("RGB", (W * 2, H * ((len(tiles) + 1) // 2)), (255, 255, 255))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 2) * W, (i // 2) * H))
        sheet.save(out / "attached.png")


if __name__ == "__main__":
    main()
