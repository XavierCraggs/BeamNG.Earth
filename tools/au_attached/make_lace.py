"""Draw the cast-iron lace texture of Australian terrace verandahs (bne_bld_au_lace): an opacity map
(255 where there is iron, 0 between; the material is plain white, tinted per house through LOOKS, alpha-tested on
it: the game's PBR materials read see-through from opacityMap, not from a colour map's alpha). Top half (v 0-0.5): a balustrade panel, 1.0 m tall and 1.2 m a
repeat; bottom half (v 0.5-1): the frieze under a verandah beam, 0.4 m tall and 1.2 m a repeat. Written as WebP
lossless to mod/texture_sources (made into BC4 DDS at install with coverage-kept mips, textures.json).

    python3 tools/au_attached/make_lace.py [out.webp]
"""
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
REL = "levels/beamng_earth/art/shapes/beamngEarth/bne_bld_au_lace_o.data"
S = 512
IRON = 255


def balustrade(d, y0, h):
    w = 7
    d.rectangle((0, y0, S, y0 + 14), fill=IRON)                     # top rail
    d.rectangle((0, y0 + h - 16, S, y0 + h), fill=IRON)             # bottom rail
    d.rectangle((0, y0 + 26, S, y0 + 30), fill=IRON)                # the thin rail under it
    d.rectangle((0, y0 + h - 32, S, y0 + h - 28), fill=IRON)
    for x in (0, S // 2):                                           # stiles (two panels a repeat)
        d.rectangle((x - 5, y0, x + 5, y0 + h), fill=IRON)
    d.rectangle((S - 5, y0, S, y0 + h), fill=IRON)
    cy = y0 + h // 2
    r = 46
    for cx in (S // 4, 3 * S // 4):                                 # a roundel in each panel, petals round it
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=IRON, width=w)
        d.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=IRON)
        for k in range(8):
            a = k * math.pi / 4
            px, py = cx + math.cos(a) * 28, cy + math.sin(a) * 28
            d.ellipse((px - 9, py - 9, px + 9, py + 9), outline=IRON, width=4)
        for sx in (-1, 1):                                          # scrolls out to the stiles
            for sy in (-1, 1):
                x1, y1 = cx + sx * (r + 6), cy + sy * 20
                x2, y2 = cx + sx * (S // 4 - 10), cy + sy * (h // 2 - 40)
                d.line((x1, y1, x2, y2), fill=IRON, width=w)
                d.ellipse((x2 - 14, y2 - 14, x2 + 14, y2 + 14), outline=IRON, width=5)
        for sx in (-1, 1):                                          # uprights between
            x = cx + sx * (S // 8 + 18)
            d.line((x, y0 + 30, x, y0 + h - 30), fill=IRON, width=5)


def frieze(d, y0, h):
    d.rectangle((0, y0, S, y0 + 16), fill=IRON)                     # under the beam
    n = 8
    for k in range(n):                                              # arches with a drop and a roundel each
        x0, x1 = k * S / n, (k + 1) * S / n
        cx = (x0 + x1) / 2
        d.arc((x0 + 2, y0 - h * 0.25, x1 - 2, y0 + h * 0.45), 0, 180, fill=IRON, width=7)
        d.ellipse((cx - 11, y0 + 24, cx + 11, y0 + 46), outline=IRON, width=5)
        d.line((x0, y0 + 16, x0, y0 + h * 0.4), fill=IRON, width=6)
        d.ellipse((x0 - 8, y0 + h * 0.4 - 8, x0 + 8, y0 + h * 0.4 + 8), fill=IRON)


def main(argv):
    out = Path(argv[0]) if argv else ROOT / "mod" / "texture_sources" / f"{REL}.webp"
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    balustrade(d, 0, S // 2)
    frieze(d, S // 2, S // 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, lossless=True) if out.suffix == ".webp" else im.save(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
