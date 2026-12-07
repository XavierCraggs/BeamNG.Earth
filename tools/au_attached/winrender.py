"""Before/after renders of house windows (tools/preview_au_houses.py's CPU renderer, with the window sheet's windows
shown): a triangle in the window sheet's material (bne_bld_facade looks) samples the sheet's night map at its UVs;
where the map has a window it is drawn as glass (day) or at the map's brightness (night), elsewhere in the look's
colour. Not a game screenshot.

    python3 tools/au_attached/winrender.py SERVER_DIR TILE OUT.png CX CY AZ EL SPAN [night]
"""
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NIGHT = ROOT / "mod/texture_sources/levels/beamng_earth/art/shapes/beamngEarth/bne_facade_night_e.webp"


def main(srv, tile, out, cx, cy, az, el, span, night=False):
    sys.path[:0] = [srv, str(ROOT / "tools/au_attached"), str(ROOT / "tools")]
    import buildings as b       # (first: baseline puts the checkout's server/ on the path)
    import baseline as bl
    import geodesy
    import preview_au_houses as pv
    d = pickle.load(open(ROOT / "tools/au_era/data" / f"{tile}.pkl", "rb"))
    dx, dy = bl.TILES[tile]
    f = geodesy.EnuFrame(d["lat"], d["lon"])
    x0, y0 = dx - 128, dy - 128
    rx = b.road_lines(f, [d["roads"]], x0, y0)
    items = b.tile_buildings(f, x0, y0, x0 + 256, y0 + 256, [d["buildings"]], lambda la, lo: np.zeros(np.shape(la)),
                             roads_xy=rx, road_layers=[d["roads"]])
    b.doors(items, [(ln, 4.0) for ln in rx], 0.0, 0.0, [], z_at=lambda x, y: np.zeros(len(x)))
    c = np.array([cx, cy])
    near = [it for it in items if np.hypot(*(np.asarray(it[0].ring).mean(0) - c)) < span * 0.8]
    mesh = b.build(near)
    P, UV, T, M, mats = mesh[:5]
    P, UV, T = np.asarray(P, float), np.asarray(UV, float), np.asarray(T, int)
    cols = np.array([pv.mat_rgb(mats[int(k)]) for k in M])
    sheet = np.array([str(b.LOOKS.get(mats[int(k)], (mats[int(k)],))[0]).startswith("bne_bld_facade") for k in M])
    C = mesh[5] if len(mesh) > 5 else None
    if C is not None and len(C):
        cols = cols * (np.asarray(C, float)[:, :3] / 255.0)[T].mean(1)
    print(out, "sheet triangles", int(sheet.sum()), "of", len(T))
    em = np.asarray(Image.open(NIGHT).convert("RGB"), float) / 255.0
    EH, EW = em.shape[:2]
    az_, el_ = math.radians(az), math.radians(el)
    cam = np.array([math.cos(el_) * math.cos(az_), math.cos(el_) * math.sin(az_), math.sin(el_)])
    right = np.cross([0.0, 0.0, 1.0], cam)
    right /= np.linalg.norm(right)
    up = np.cross(cam, right)
    W, H = 1200, 760
    scale = W / span
    centre = np.array([cx, cy, 3.0])
    q = (P - centre) @ np.array([right, up, cam]).T
    sx, sy = W / 2 + q[:, 0] * scale, H / 2 - q[:, 1] * scale
    img = np.full((H, W, 3), (0.03, 0.03, 0.05) if night else (0.80, 0.87, 0.95))
    # ground
    gy_, gx_ = np.mgrid[0:H, 0:W]
    img[:] = (0.02, 0.02, 0.02) if night else (0.55, 0.62, 0.45)
    depth = np.full((H, W), -1e9)
    light = np.array([-0.35, 0.45, 0.82])
    light /= np.linalg.norm(light)
    for ti, t in enumerate(T):
        p = P[t]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        if np.dot(n, cam) < 0:
            n = -n
        shade = 0.62 + 0.38 * max(0.0, float(np.dot(n, light)))
        xs, ys = sx[t], sy[t]
        x0_, x1_ = max(int(xs.min()), 0), min(int(xs.max()) + 1, W - 1)
        y0_, y1_ = max(int(ys.min()), 0), min(int(ys.max()) + 1, H - 1)
        if x1_ < x0_ or y1_ < y0_:
            continue
        yy, xx = np.mgrid[y0_:y1_ + 1, x0_:x1_ + 1]
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (xx + .5 - xs[2]) + (xs[2] - xs[1]) * (yy + .5 - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (xx + .5 - xs[2]) + (xs[0] - xs[2]) * (yy + .5 - ys[2])) / den
        w2 = 1 - w0 - w1
        z = w0 * q[t[0], 2] + w1 * q[t[1], 2] + w2 * q[t[2], 2]
        wz = w0 * p[0, 2] + w1 * p[1, 2] + w2 * p[2, 2]      # (the ground at 0 hides what is under it)
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z > depth[yy, xx]) & (wz >= 0.0)
        if not mask.any():
            continue
        base = np.asarray(cols[ti]) * shade * (0.08 if night else 1.0)
        pix = np.broadcast_to(base, mask.shape + (3,)).copy()
        if sheet[ti]:
            u = w0 * UV[t[0], 0] + w1 * UV[t[1], 0] + w2 * UV[t[2], 0]
            v = w0 * UV[t[0], 1] + w1 * UV[t[1], 1] + w2 * UV[t[2], 1]
            ex = (np.mod(u, 1.0) * EW).astype(int).clip(0, EW - 1)
            ey = ((1.0 - np.mod(v, 1.0)) * EH).astype(int).clip(0, EH - 1)
            e = em[ey, ex]
            win = e.max(2) > 0.015
            if night:
                pix[win] = np.clip(e[win] * 1.6, 0, 1)
            else:
                pix[win] = np.array((0.36, 0.45, 0.52)) * shade
        img[yy[mask], xx[mask]] = pix[mask]
        depth[yy[mask], xx[mask]] = z[mask]
    Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], *[float(v) for v in a[3:8]], night=len(a) > 8)
