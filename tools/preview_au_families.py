"""Render a short street of each Australian house family (au_era) outside BeamNG: tools/preview_au_houses.py's
renderer (CPU z-buffer, material tints over grey; not a game screenshot), five houses a family on flat ground.

    python3 tools/preview_au_families.py out_dir [--only FAMILY]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tools"))
import buildings as b  # noqa: E402
import preview_au_houses as pv  # noqa: E402

QLD, NSW = (-27.46, 153.00), (-33.88, 151.14)
# family: (band, where, footprint w x d m, gap m, rural)
FAMS = {
    "queenslander": ("1915-45", QLD, (11, 13), 5.0, False),
    "postwar_highset": ("1945-65", QLD, (9, 11), 6.0, False),
    "postwar": ("1945-65", NSW, (9, 10.5), 6.0, False),
    "brick_veneer": ("1965-80", NSW, (15, 10), 5.0, False),
    "project": ("1980-2000", NSW, (17, 13), 3.0, False),
    "estate": ("2000+", NSW, (14, 18), 1.5, False),
    "federation": ("1890-1915", NSW, (13, 16), 4.0, False),
    "bungalow": ("1915-45", NSW, (11, 15), 4.0, False),
    "homestead": ("1890-1915", QLD, (18, 16), 30.0, True),
}


def street(fam, n=5):
    band, (lat, lon), (w, d), gap, rural = FAMS[fam]
    items, x = [], 0.0
    rng = np.random.default_rng(7)
    for k in range(n if not rural else 2):
        ww, dd = w * rng.uniform(0.92, 1.08), d * rng.uniform(0.92, 1.08)
        ring = np.array([(x, 0), (x + ww, 0), (x + ww, dd), (x, dd)], float)
        s = b.plan(ring, {"class": "house", "seed_id": f"{fam}{k}", "_au_era": (band, fam)}, lat=lat, lon=lon,
                   rural=rural)
        items.append((s, 0.0, 0.0))
        x += ww + gap
    return items, x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for fam in FAMS:
        if a.only and a.only != fam:
            continue
        items, L = street(fam)
        items = [(s, g0, g1) for s, g0, g1 in items]
        b.doors(items, [(np.array([(-20.0, -12.0), (L + 20.0, -12.0)]), 4.0)], 0.0, 0.0, [],
                z_at=lambda x, y: np.zeros(len(x)))
        img = pv.render(pv.house_tris(items), lambda x, y: 0.0, (-62, 34, np.array([L / 2, 9, 2.0]), L * 0.62 + 10),
                        size=(900, 520))
        ImageDraw.Draw(img).text((10, 8), fam, fill=(0, 0, 0))
        img.save(out / f"{fam}.png")
        tiles.append(img)
        print(fam, [(s.roof, round(s.pitch or 0, 1), s.roof_mat, s.wall or s.facade, s.hs and s.hs[0], s.porch,
                     s.floors) for s, _, _ in items][:2])
    if len(tiles) > 1:
        cols = 3
        W, H = tiles[0].size
        sheet = Image.new("RGB", (W * cols, H * ((len(tiles) + cols - 1) // cols)), (255, 255, 255))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * W, (i // cols) * H))
        sheet.save(out / "families.png")


if __name__ == "__main__":
    main()
