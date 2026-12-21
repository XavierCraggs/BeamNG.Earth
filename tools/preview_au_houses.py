"""Render Australian houses and their boundary fences outside BeamNG (CPU z-buffer, flat material colours).

A geometry preview for the AU house generator (eaves, gutters, gables, base windows, stairs, fences): the meshes
buildings.build() makes and the fence rows buildings.doors() places, for a few test footprints on flat or sloping
ground. Not a screenshot of the game: materials are their tints over one grey, fences thin boxes.

    python3 tools/preview_au_houses.py out_dir [--only NAME]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import buildings as b  # noqa: E402

LAT, LON = -23.106, 150.735         # Yeppoon, QLD

BASE = {b.FACADE: 0.86, b.SIDING: 0.80, b.STUCCO: 0.86, b.METALWALL: 0.78, b.BRICK_WALL: (0.72, 0.57, 0.51),
        b.CONCRETE: 0.70, b.ROOF_COLORBOND: 0.80}
FENCE_RGB = {"au_fence_monument": (0.20, 0.21, 0.22), "au_fence_woodland": (0.42, 0.42, 0.38),
             "au_fence_surfmist": (0.90, 0.90, 0.86), "au_fence_basalt": (0.36, 0.37, 0.38),
             "au_fence_shale": (0.62, 0.62, 0.60), "au_fence_dune": (0.70, 0.66, 0.58),
             "au_fence_paling_pine": (0.55, 0.47, 0.38), "au_fence_paling_grey": (0.60, 0.58, 0.54)}


def mat_rgb(name):
    look = b.LOOKS.get(name)
    if look is None:
        base, tint = name.split("|")[0], (1.0, 1.0, 1.0)
    else:
        base, tint = look
    g = BASE.get(base, 0.75)
    g = np.array(g if isinstance(g, tuple) else (g, g, g), float)
    if name.startswith("bne_bld_fac_qbrick"):
        g = np.array(BASE[b.BRICK_WALL]) / np.array((0.72, 0.57, 0.51)) * np.array((0.72, 0.57, 0.51))
        g = np.array((0.80, 0.62, 0.52))
    if "glass" in name or "win" in name:
        g = np.array((0.35, 0.45, 0.55))
    return np.clip(g * np.asarray(tint, float), 0, 1)


def fence_tris(rows, ground):
    """Thin boxes for fence rows [group, x, y, z, yaw, scale, height, rank] (5.4 m along x, scaled by height / 1.8)."""
    P, T, col = [], [], []
    for r in rows:
        g = str(r[0])
        if not g.startswith("au_fence") and g != b.G_FENCE:
            continue
        s = float(r[6]) / (b.AU_FENCE_H if g.startswith("au_fence") else 1.3)
        L, h, w = b.FENCE_SEG_M * s / 2, float(r[6]), 0.05
        yaw = math.radians(float(r[4]))
        u = np.array([math.cos(yaw), math.sin(yaw)])
        v = np.array([-u[1], u[0]])
        c = np.array([float(r[1]), float(r[2])])
        z0 = float(r[3])
        k = len(P)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = c + u * sx * L + v * sy * w
            P.append((p[0], p[1], z0 - 0.3))
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = c + u * sx * L + v * sy * w
            P.append((p[0], p[1], z0 + h))
        for a0, a1 in ((0, 1), (1, 2), (2, 3), (3, 0)):
            T += [(k + a0, k + a1, k + 4 + a1), (k + a0, k + 4 + a1, k + 4 + a0)]
            col += [FENCE_RGB.get(g, (0.5, 0.4, 0.3))] * 2
        T += [(k + 4, k + 5, k + 6), (k + 4, k + 6, k + 7)]
        col += [FENCE_RGB.get(g, (0.5, 0.4, 0.3))] * 2
    return np.array(P, float).reshape(-1, 3), np.array(T, int).reshape(-1, 3), np.array(col, float).reshape(-1, 3)


def render(tris, ground, view, size=(900, 620), span=None):
    """tris: (P (n,3), T (m,3), colour per triangle (m,3)); ground(x, y) -> z for the grid drawn under them; view:
    (azimuth deg, elevation deg, centre (3,), metres across)."""
    P, T, TC = tris
    az, el, centre, across = view
    az, el = math.radians(az), math.radians(el)
    cam = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.cross([0.0, 0.0, 1.0], cam)
    right /= np.linalg.norm(right)
    up = np.cross(cam, right)
    W, H = size
    scale = W / across
    # the ground: a grid of quads
    gx = np.linspace(centre[0] - across * 0.75, centre[0] + across * 0.75, 61)
    gy = np.linspace(centre[1] - across * 0.75, centre[1] + across * 0.75, 61)
    GP, GT, GC = [], [], []
    for i in range(60):
        for j in range(60):
            k = len(GP)
            for x, y in ((gx[i], gy[j]), (gx[i + 1], gy[j]), (gx[i + 1], gy[j + 1]), (gx[i], gy[j + 1])):
                GP.append((x, y, ground(x, y)))
            c = (0.50, 0.58, 0.40) if (i + j) % 2 else (0.48, 0.56, 0.38)
            GT += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            GC += [c, c]
    P = np.concatenate([P, np.array(GP)])
    T = np.concatenate([T, np.array(GT) + len(tris[0])])
    TC = np.concatenate([TC, np.array(GC)])
    q = (P - centre) @ np.array([right, up, cam]).T
    sx, sy = W / 2 + q[:, 0] * scale, H / 2 - q[:, 1] * scale
    img = np.full((H, W, 3), (0.80, 0.87, 0.95))
    depth = np.full((H, W), -1e9)
    light = np.array([-0.35, 0.45, 0.82])
    light /= np.linalg.norm(light)
    for t, c in zip(T, TC):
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
        x0, x1 = max(int(xs.min()), 0), min(int(xs.max()) + 1, W - 1)
        y0, y1 = max(int(ys.min()), 0), min(int(ys.max()) + 1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (xx + .5 - xs[2]) + (xs[2] - xs[1]) * (yy + .5 - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (xx + .5 - xs[2]) + (xs[0] - xs[2]) * (yy + .5 - ys[2])) / den
        w2 = 1 - w0 - w1
        z = w0 * q[t[0], 2] + w1 * q[t[1], 2] + w2 * q[t[2], 2]
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z > depth[yy, xx])
        if not mask.any():
            continue
        img[yy[mask], xx[mask]] = np.asarray(c) * shade
        depth[yy[mask], xx[mask]] = z[mask]
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def house_tris(items):
    mesh = b.build(items)
    if mesh is None:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3))
    P, UV, T, M, mats = mesh[:5]
    C = mesh[5] if len(mesh) > 5 else None
    cols = np.array([mat_rgb(mats[int(k)]) for k in M])
    if C is not None and len(C):
        vc = np.asarray(C, float)[:, :3] / 255.0
        cols = cols * vc[T].mean(1)
    return np.asarray(P, float), np.asarray(T, int), cols


def spec_for(ring, want, start=0, floors=1, gring=None, cls="house"):
    """The first seed's plan() of ring that passes want(spec)."""
    for seed in range(start, start + 3000):
        s = b.plan(np.asarray(ring, float), {"class": cls, "num_floors": floors, "seed_id": f"au{seed}"},
                   lat=LAT, lon=LON)
        if gring is not None:
            s.gring = np.asarray(gring, float)
        if want(s):
            return s
    raise SystemExit(f"no seed for {want}")


def wall_kind(s):
    return (s.wall or s.facade or "").split("|")[0]


def is_brick(s):
    return (s.facade or "").startswith("bne_bld_fac_qbrick") and not s.wall


L_RING = [(0, 0), (20, 0), (20, 14), (9, 14), (9, 8), (0, 8)]
NEAR_RECT = [(0, 0), (16, 0), (16, 9), (11, 9), (11, 10.5), (0, 10.5)]
RECT = [(0, 0), (12, 0), (12, 9), (0, 9)]


def scenes():
    flat = lambda x, y: 0.0       # noqa: E731
    slope = lambda x, y: 0.25 * y        # noqa: E731     (rises 0.25 m per m to +y: the front door on the low side)
    out = []
    # 1 an L-shaped rendered house, hipped (Xavier's first two shots)
    s = spec_for(L_RING, lambda s: s.roof == "hipped" and s.qld and wall_kind(s) == b.STUCCO and s.hs is not None)
    out.append(("l_hipped_render", [(s, 0.0, 0.0)], flat, (-130, 28, np.array([10, 7, 3.0]), 34)))
    # 2 a brick house on a near-rectangle, gabled (the sage gable and the floating rake)
    s = spec_for(NEAR_RECT, lambda s: s.roof == "gabled" and s.qld and is_brick(s) and s.gable
                 and s.gable[0].startswith(b.SIDING))
    out.append(("brick_gabled_hf", [(s, 0.0, 0.0)], flat, (-60, 25, np.array([8, 5, 3.0]), 30)))
    # 3 an L brick house, gabled (skeleton gables)
    s = spec_for(L_RING, lambda s: s.roof == "gabled" and s.qld and is_brick(s), start=50)
    out.append(("l_brick_gabled", [(s, 0.0, 0.0)], flat, (-120, 30, np.array([10, 7, 3.0]), 34)))
    # 4 a rectangular two-storey brick house, hipped (the one that looks right: it must not change)
    s = spec_for(RECT, lambda s: s.roof == "hipped" and s.qld and is_brick(s), floors=2)
    out.append(("rect_brick_hipped", [(s, 0.0, 0.0)], flat, (-60, 28, np.array([6, 4.5, 4.0]), 26)))
    # 5 a brick house on a slope: its base, the base windows and the entry stair
    g = [slope(x, y) for x, y in RECT]
    s = spec_for(RECT, lambda s: s.roof != "flat" and s.qld and s.hs and s.hs[0] == b.HS_BRICK, gring=g)
    s.door = (0, 6.0)
    out.append(("slope_brick_base", [(s, min(g), max(g))], slope, (-75, 15, np.array([6, 0, 1.5]), 18)))
    # 6 the same on a rendered base
    s = spec_for(RECT, lambda s: s.roof != "flat" and s.qld and s.hs and s.hs[0] == b.HS_RENDER, gring=g, start=30)
    s.door = (0, 6.0)
    out.append(("slope_render_base", [(s, min(g), max(g))], slope, (-75, 15, np.array([6, 0, 1.5]), 18)))
    return out


def street(seed0=0, jitter=True):
    """A street of detached houses facing a road (y = -14), a second row behind facing the next road (y = 58):
    [(spec, gmin, gmax)], the road lines, ground."""
    rng = np.random.default_rng(seed0)
    items = []
    for row, (y0, flip) in enumerate(((0.0, False), (44.0, True))):
        x = -32.0
        for k in range(5):
            w, dpt = rng.uniform(10, 15), rng.uniform(9, 13)
            yy = y0 + (rng.uniform(-1.5, 1.5) if jitter else 0.0)
            if flip:
                yy = y0 - dpt + 0
            ring = np.array([(x, yy), (x + w, yy), (x + w, yy + dpt), (x, yy + dpt)], float)
            s = b.plan(ring, {"class": "house", "seed_id": f"st{seed0}-{row}-{k}"}, lat=LAT, lon=LON)
            if s.roof == "flat":
                s = b.plan(ring, {"class": "house", "seed_id": f"st{seed0}-{row}-{k}x"}, lat=LAT, lon=LON)
            items.append((s, 0.0, 0.0))
            x += w + rng.uniform(3.0, 7.0)
    lines = [(np.array([(-80.0, -14.0), (80.0, -14.0)]), 4.0), (np.array([(-80.0, 58.0), (80.0, 58.0)]), 4.0)]
    return items, lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items, ground, view in scenes():
        if a.only and a.only not in name:
            continue
        render(house_tris(items), ground, view).save(out / f"{name}{a.tag}.png")
        print(name, items[0][0].roof, items[0][0].facade, items[0][0].wall, items[0][0].gable, items[0][0].hs)
    if not a.only or "street" in a.only:
        items, lines = street()
        drives = []
        rows = b.doors(items, lines, 0.0, 0.0, drives, **({"z_at": lambda x, y: np.zeros(len(x))} if "z_at" in b.doors.__code__.co_varnames else {}))
        P, T, C = house_tris(items)
        FP, FT, FC = fence_tris(rows, None)
        tris = (np.concatenate([P, FP]), np.concatenate([T, FT + len(P)]), np.concatenate([C, FC]))
        render(tris, lambda x, y: 0.0, (-60, 38, np.array([-2, 14, 0.0]), 75), size=(1100, 800)).save(
            out / f"street{a.tag}.png")
        print("street fence rows", sum(str(r[0]).startswith("au_fence") for r in rows))
        plan_view(items, lines, rows, out / f"street_plan{a.tag}.png")



def plan_view(items, lines, rows, path, box=(-40, -20, 60, 64), px=9):
    """A plan of the footprints (grey), the roads and the fence panels (each 5.4 m line in its group's colour)."""
    x0, y0, x1, y1 = box
    W, H = int((x1 - x0) * px), int((y1 - y0) * px)
    img = Image.new("RGB", (W, H), (150, 172, 120))
    d = ImageDraw.Draw(img)
    T = lambda x, y: ((x - x0) * px, (y1 - y) * px)       # noqa: E731
    for ln, half in lines:
        for a, c in zip(ln[:-1], ln[1:]):
            d.line([T(*a), T(*c)], fill=(90, 90, 92), width=int(2 * half * px))
    for s, _, _ in items:
        d.polygon([T(*p) for p in np.asarray(s.ring)], fill=(200, 196, 188), outline=(90, 80, 70))
    for r in rows:
        g = str(r[0])
        if not g.startswith("au_fence"):
            continue
        s = float(r[6]) / b.AU_FENCE_H
        yaw = math.radians(float(r[4]))
        u = np.array([math.cos(yaw), math.sin(yaw)]) * b.FENCE_SEG_M * s / 2
        c = np.array([float(r[1]), float(r[2])])
        col = tuple(int(v * 255) for v in FENCE_RGB.get(g, (0.5, 0.4, 0.3)))
        d.line([T(*(c - u)), T(*(c + u))], fill=(0, 0, 0), width=6)
        d.line([T(*(c - u)), T(*(c + u))], fill=col, width=4)
    img.save(path)


if __name__ == "__main__":
    main()
