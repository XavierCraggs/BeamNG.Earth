"""build_au_street_amenities.py: Australia's street payphone and post box (mod/.../art/shapes/beamngEarth/bne_au_payphone.dae,
bne_au_postbox.dae, au_street_amenities.materials.json), placed by server/streetamenities.py (Queensland).

    python tools/build_au_street_amenities.py

Generic shapes of the kinds, with no operator's logo or wordmark. Z up from the ground at the origin (both sunk 0.1 m),
the front towards -Y (the layout of build_rail_crossing_props.py: the server turns it to the road).
  bne_au_payphone  the classic street booth: a slim open-fronted steel frame 0.9 x 0.8 x 2.2 m, glass side and back panels,
                   a blue band and a rounded orange hood on top, a dark phone unit on the back wall
  bne_au_postbox   an Australian street posting box: an upright red pillar 0.48 x 0.42 x 1.27 m, its plan a rounded
                   rectangle (a superellipse), a smooth domed top, a white band, a hooded slot, an envelope pictogram and
                   POST on its front (no operator's logo), on a dark plinth. Smooth-shaded, matte painted steel: one
                   texture (bne_au_postbox.png, unwrapped round the body) carries the red, the band, the pictogram and a
                   little grime, so no decal's red can differ from the body's. Placed by server/areaprops.py's mapped
                   street furniture (group postbox_au, Australia), which replaced streetamenities.py's own post boxes.
"""
import json
import math
import os
import uuid

try:        # (first: numpy's AVX-512 kernels held back before anything imports numpy, tools/npyfirst.py)
    import npyfirst  # noqa: E402,F401
except ImportError:
    pass
import numpy as np

from build_rail_crossing_props import OUT, Mesh, write_dae

SINK = 0.1
COLOURS = {      # (base colour, metallic, roughness)
    "bne_au_amen_steel": ((0.62, 0.64, 0.66), 0.7, 0.35),      # brushed stainless
    "bne_au_amen_orange": ((0.95, 0.38, 0.08), 0.1, 0.35),
    "bne_au_amen_blue": ((0.05, 0.20, 0.55), 0.1, 0.4),
    "bne_au_amen_phone": ((0.55, 0.57, 0.60), 0.6, 0.4),      # the phone's silver body
    "bne_au_amen_kick": ((0.30, 0.31, 0.33), 0.4, 0.6),       # the lower panels
    "bne_au_amen_red": ((0.80, 0.06, 0.05), 0.1, 0.4),
    "bne_au_amen_white": ((0.92, 0.92, 0.90), 0.0, 0.5),
    "bne_au_amen_dark": ((0.05, 0.05, 0.06), 0.0, 0.6),
    "bne_au_amen_paint": ((0.42, 0.025, 0.025), 0.0, 0.62),   # the post box's red where untextured (its slot hood)
    "bne_au_amen_plinth": ((0.10, 0.10, 0.10), 0.0, 0.8),
}
GLASS = "bne_au_amen_glass"
ICONS = "bne_au_amen_icons"     # icons.png: an envelope (white on the box's red) and a handset (white on the band's blue)


def icons_png(path):
    """The two unbranded pictograms side by side, 128 px each: u 0-0.5 the envelope, 0.5-1 the handset."""
    from PIL import Image, ImageDraw
    ss = 4
    S = 128 * ss
    im = Image.new("RGB", (2 * S, S))
    d = ImageDraw.Draw(im)
    red = tuple(round(c * 255) for c in COLOURS["bne_au_amen_red"][0])
    blue = tuple(round(c * 255) for c in COLOURS["bne_au_amen_blue"][0])
    d.rectangle((0, 0, S, S), fill=red)
    d.rectangle((S, 0, 2 * S, S), fill=blue)
    w, lw = (255, 255, 255), round(0.06 * S)
    x0, y0, x1, y1 = 0.12 * S, 0.24 * S, 0.88 * S, 0.76 * S          # the envelope: its outline and flap
    d.rectangle((x0, y0, x1, y1), outline=w, width=lw)
    d.line([(x0 + lw, y0 + lw), (S / 2, 0.54 * S), (x1 - lw, y0 + lw)], fill=w, width=lw, joint="curve")
    c = S + S / 2                                                     # the handset: an arc with an ear and a mouth piece
    d.arc((c - 0.36 * S, 0.10 * S, c + 0.36 * S, 0.82 * S), 200, 340, fill=w, width=round(0.11 * S))
    for sx in (-1, 1):
        d.rounded_rectangle((c + sx * 0.33 * S - 0.12 * S, 0.30 * S, c + sx * 0.33 * S + 0.12 * S, 0.46 * S),
                            radius=round(0.05 * S), fill=w)
    im.resize((2 * 128, 128), Image.LANCZOS).save(path, optimize=True)


def icon(m, half_u, x, y, z, w, h):
    """An icon quad facing -Y at (x, y, z) (its middle), w x h m: half_u 0 the envelope, 1 the handset."""
    u0 = 0.5 * half_u
    m.face(ICONS, [(x - w / 2, y, z - h / 2), (x + w / 2, y, z - h / 2), (x + w / 2, y, z + h / 2), (x - w / 2, y, z + h / 2)],
           [(u0, 0.0), (u0 + 0.5, 0.0), (u0 + 0.5, 1.0), (u0, 1.0)])
GLASS_RGBA = (0.45, 0.52, 0.55, 0.22)       # clear, faintly grey


def prism(m, mat, profile, y0, y1):
    """The (x, z) profile (counter-clockwise seen from -Y) extruded along Y from y0 to y1, faces outward."""
    m.face(mat, [(x, y0, z) for x, z in profile])
    m.face(mat, [(x, y1, z) for x, z in reversed(profile)])
    for i, (a, b) in enumerate(zip(profile, profile[1:] + profile[:1])):
        m.face(mat, [(a[0], y0, a[1]), (a[0], y1, a[1]), (b[0], y1, b[1]), (b[0], y0, b[1])])


def payphone():
    m = Mesh(4)
    S, O, B, P = "bne_au_amen_steel", "bne_au_amen_orange", "bne_au_amen_blue", "bne_au_amen_phone"
    for sx in (-1, 1):
        for sy in (-1, 1):                                          # the four corner posts
            m.box(S, (sx * 0.425, sy * 0.375, 0.85), (0.025, 0.025, 0.95))
    m.box(S, (0.0, 0.0, -0.04), (0.45, 0.40, 0.06))                 # the floor
    # glass: one double-sided pane a side and the back (a thin glass box sorted its faces badly: a dark triangle across
    # each pane in game), over a steel kick panel
    for sx in (-1, 1):
        m.face(GLASS, [(sx * 0.425, -0.35, 0.50), (sx * 0.425, 0.35, 0.50), (sx * 0.425, 0.35, 1.80),
                       (sx * 0.425, -0.35, 1.80)])
        m.box("bne_au_amen_kick", (sx * 0.425, 0.0, 0.27), (0.008, 0.35, 0.23))
    m.face(GLASS, [(-0.40, 0.375, 0.50), (0.40, 0.375, 0.50), (0.40, 0.375, 1.80), (-0.40, 0.375, 1.80)])
    m.box("bne_au_amen_kick", (0.0, 0.375, 0.27), (0.40, 0.008, 0.23))
    m.box(B, (0.0, 0.0, 1.86), (0.46, 0.41, 0.06))                  # the band under the hood
    icon(m, 1, 0.0, -0.4115, 1.86, 0.11, 0.11)                      # a handset on its front
    prism(m, O, [(-0.48, 1.92), (0.48, 1.92), (0.48, 2.05), (0.43, 2.14), (0.30, 2.19), (0.0, 2.20),
                 (-0.30, 2.19), (-0.43, 2.14), (-0.48, 2.05)], -0.43, 0.43)
    m.box(P, (0.0, 0.30, 1.30), (0.17, 0.06, 0.32))                 # the phone unit on the back wall
    m.box("bne_au_amen_dark", (0.0, 0.239, 1.48), (0.10, 0.002, 0.06))       # its screen
    m.box("bne_au_amen_dark", (0.03, 0.239, 1.25), (0.06, 0.002, 0.08))      # its keypad
    m.box("bne_au_amen_dark", (-0.13, 0.22, 1.32), (0.035, 0.035, 0.11))     # its handset
    return m


PB_A, PB_B, PB_N = 0.24, 0.21, 5.0        # the body's plan: superellipse |x/a|^n + |y/b|^n = 1
PB_Z0, PB_Z1, PB_DOME = 0.06, 1.10, 0.17  # the body's foot and shoulder, the dome's rise over the shoulder
PB_BAND = (0.70, 0.78)                    # the white band (m over the ground)
PB_SLOT_Z = 0.95
PB_TEX = "bne_au_postbox"                 # its material and texture
PB_TEX_W, PB_TEX_H = 1024, 1024
PB_V_TOP = PB_Z1 + PB_DOME                # the texture's v runs 0 (the foot) to 1 (the dome's top), by height
PB_RED = (176, 26, 28)                    # the paint (sRGB): a weathered pillar-box red


def _sq(t, n):
    """The superellipse's (cos, sin) at parameter t."""
    c, s = math.cos(t), math.sin(t)
    return math.copysign(abs(c) ** (2.0 / n), c), math.copysign(abs(s) ** (2.0 / n), s)


def _grid(m, mat, P, uv, seam=False):
    """A smooth quad grid: P[i][j] (rings i bottom to top, j round, closed), normals by central differences, faces
    outward. seam: the last column repeats the first (its own u), the normals there taken across the seam."""
    P = np.asarray(P, np.float64)
    R, C = P.shape[:2]
    k0 = len(m.p)
    for i in range(R):
        for j in range(C):
            if seam:
                jn, jp = (j + 1 if j < C - 1 else 1), (j - 1 if j > 0 else C - 2)
            else:
                jn, jp = (j + 1) % C, (j - 1) % C
            du = P[i, jn] - P[i, jp]
            dv = P[min(i + 1, R - 1), j] - P[max(i - 1, 0), j]
            nrm = np.cross(du, dv)
            ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0])
            if i == R - 1 and np.linalg.norm(P[i, :, :2], axis=1).max() < 1e-3:
                nrm = np.array([0.0, 0.0, 1.0])                         # (a ring shrunk to the top's point)
            m.p.append(P[i, j])
            m.n.append(nrm)
            m.uv.append(uv[i][j])
    t = m.tri.setdefault(mat, [])
    for i in range(R - 1):
        for j in range(C - 1 if seam else C):
            a, b = k0 + i * C + j, k0 + i * C + (j + 1) % C
            c, d = a + C, b + C
            t.append((a, b, d))
            t.append((a, d, c))


def _plan(dense=4096):
    """The body's plan densely, from the front's middle (-Y) round counter-clockwise, and its length round."""
    pts = np.array([_sq(-math.pi / 2 + 2 * math.pi * k / dense, PB_N) for k in range(dense + 1)]) * (PB_A, PB_B)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return pts, s


def _ring(seg, scale=1.0):
    """The body's plan at seg + 1 points evenly along its length from the front's middle (-Y) round counter-clockwise
    (the last the first again); u of each (its share of the length, so the texture is not stretched)."""
    pts, s = _plan()
    out, us = [], []
    for j in range(seg + 1):
        u = j / seg
        x = float(np.interp(u * s[-1], s, pts[:, 0]))
        y = float(np.interp(u * s[-1], s, pts[:, 1]))
        out.append((x * scale, y * scale))
        us.append(u)
    return out, us


def postbox(seg=48, dome_rings=8):
    """The pillar box (seg points round, dome_rings over the shoulder). u 0 / 1 is the front's middle (the seam is the
    one column doubled), v by height."""
    m = Mesh(4)
    pts, us = _ring(seg)
    zs = [PB_Z0, 0.30, PB_BAND[0], PB_BAND[1], 0.90, PB_Z1]
    P, UV = [], []
    for z in zs:
        P.append([(x, y, z) for x, y in pts])
        UV.append([(u, 1.0 - z / PB_V_TOP) for u in us])
    for k in range(1, dome_rings + 1):
        th = 0.5 * math.pi * k / dome_rings
        r, z = math.cos(th), PB_Z1 + PB_DOME * math.sin(th)
        r = 0.0 if k == dome_rings else r
        P.append([(x * r, y * r, z) for x, y in pts])
        UV.append([(u, 1.0 - z / PB_V_TOP) for u in us])
    _grid(m, PB_TEX, P, UV, seam=True)
    # the plinth: a dark rounded block a little wider than the body, sunk 0.1 m
    ppts, pus = _ring(seg // 2, 1.07)
    Q = [[(x, y, -0.10) for x, y in ppts[:-1]], [(x, y, PB_Z0 + 0.005) for x, y in ppts[:-1]]]
    _grid(m, "bne_au_amen_plinth", Q, [[(u, 0.0) for u in pus[:-1]], [(u, 1.0) for u in pus[:-1]]])
    m.face("bne_au_amen_plinth", [(x, y, PB_Z0 + 0.005) for x, y in ppts[:-1]])
    # the slot: a dark opening under a red hood on the front (the front's face at -PB_B, flat within the slot's width)
    yf = -PB_B
    m.box("bne_au_amen_dark", (0.0, yf - 0.002, PB_SLOT_Z), (0.12, 0.004, 0.028))
    m.box("bne_au_amen_paint", (0.0, yf - 0.022, PB_SLOT_Z + 0.040), (0.14, 0.022, 0.008),
          axes=[(1, 0, 0), (0, math.cos(-0.25), math.sin(-0.25)), (0, -math.sin(-0.25), math.cos(-0.25))])
    for sx in (-1, 1):
        m.face("bne_au_amen_paint", [(sx * 0.14, yf, PB_SLOT_Z + 0.03), (sx * 0.14, yf - 0.042, PB_SLOT_Z + 0.045),
                                     (sx * 0.14, yf, PB_SLOT_Z + 0.055)][::sx])
    return m


def postbox_png(path):
    """The body's paint unwrapped (u round from the front's middle, v from the dome's top down): red with a little grime
    near the foot and faint run marks, the white band all round, the envelope and POST on the front (u 0 / 1)."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    W, H = PB_TEX_W, PB_TEX_H
    rng = np.random.default_rng(20261208)
    vz = lambda z: (1.0 - z / PB_V_TOP) * H
    img = np.empty((H, W, 3), np.float64)
    img[:] = PB_RED
    z = (1.0 - (np.arange(H) + 0.5) / H) * PB_V_TOP
    dirt = np.clip((0.35 - z) / 0.3, 0.0, 1.0) ** 1.5 * 0.28         # grime splashed up the foot
    img *= (1.0 - dirt)[:, None, None]
    img += (np.array([70, 60, 50]) * dirt[:, None])[:, None, :]
    streak = rng.normal(0.0, 1.0, W)                                   # faint vertical run marks
    streak = np.convolve(streak, np.ones(9) / 9, mode="same") * 0.035
    img *= (1.0 + streak)[None, :, None]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    white = (232, 230, 224)
    d.rectangle((0, vz(PB_BAND[1]), W, vz(PB_BAND[0])), fill=white)
    # the front: u 0 and 1 meet at its middle, so draw it twice, once each side of the seam
    px_m = W / _plan()[1][-1]                                           # texture px a metre round
    face = Image.new("RGBA", (int(0.40 * px_m), int(0.50 * H / PB_V_TOP)), (0, 0, 0, 0))
    fd = ImageDraw.Draw(face)
    fw, fh = face.size
    ew, eh = 0.20 * px_m, 0.13 * H / PB_V_TOP                           # the envelope, 0.20 x 0.13 m
    ex0, ey0 = (fw - ew) / 2, 0.08 * H / PB_V_TOP
    lw = max(3, round(0.012 * px_m))
    fd.rounded_rectangle((ex0, ey0, ex0 + ew, ey0 + eh), radius=lw, outline=white, width=lw)
    fd.line([(ex0 + lw, ey0 + lw), (fw / 2, ey0 + 0.58 * eh), (ex0 + ew - lw, ey0 + lw)], fill=white, width=lw,
            joint="curve")
    font = None
    for f in ("D-DIN-Bold.otf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", f),
                                      round(0.065 * H / PB_V_TOP))
            break
        except OSError:
            continue
    ty = ey0 + eh + 0.035 * H / PB_V_TOP
    fd.text((fw / 2, ty), "POST", fill=white, font=font, anchor="mt")
    top = int(vz(PB_BAND[0] - 0.03))                                    # under the band
    for cx in (0, W):
        im.paste(face, (int(cx - fw / 2), top), face)
    # a small collection-times plate under the slot (u 0 / 1 too)
    plate = (int(0.10 * px_m), int(0.06 * H / PB_V_TOP))
    pz = int(vz(PB_SLOT_Z - 0.06))
    for cx in (0, W):
        d.rectangle((cx - plate[0] // 2, pz, cx + plate[0] // 2, pz + plate[1]), fill=(205, 205, 200))
        for k in range(3):
            yy = pz + (k + 1) * plate[1] // 4
            d.line((cx - plate[0] // 2 + 8, yy, cx + plate[0] // 2 - 8, yy), fill=(120, 120, 120), width=2)
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    im.save(path, optimize=True)


def collision(hx, hy, top):
    m = Mesh(4)
    m.box("bne_au_amen_steel", (0.0, 0.0, (top - SINK) / 2), (hx, hy, (top + SINK) / 2))
    return m


def materials():
    out = {}
    pid = lambda n: str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/" + n))
    for k, (col, met, rough) in COLOURS.items():
        out[k] = {"name": k, "mapTo": k, "class": "Material", "version": 1.5, "persistentId": pid(k),
                  "Stages": [{"baseColorFactor": [*col, 1.0], "metallicFactor": met, "roughnessFactor": rough},
                             {}, {}, {}]}
    out[GLASS] = {"name": GLASS, "mapTo": GLASS, "class": "Material", "version": 1.5, "persistentId": pid(GLASS),
                  # the game reads the see-through amount from opacityFactor, not the colour's alpha (the alpha alone
                  # left the panes opaque and near white in game), and blends it with LerpAlpha, as traffic.materials.json
                  "Stages": [{"baseColorFactor": [*GLASS_RGBA[:3], 1.0], "opacityFactor": GLASS_RGBA[3],
                              "metallicFactor": 0.0, "roughnessFactor": 0.1}, {}, {}, {}],
                  "translucent": True, "translucentBlendOp": "LerpAlpha", "translucentZWrite": False,
                  "castShadows": False, "doubleSided": True}
    out[ICONS] = {"name": ICONS, "mapTo": ICONS, "class": "Material", "version": 1.5, "persistentId": pid(ICONS),
                  "Stages": [{"baseColorMap": "/levels/beamng_earth/art/shapes/beamngEarth/bne_au_amen_icons.png",
                              "metallicFactor": 0.0, "roughnessFactor": 0.4}, {}, {}, {}]}
    # the post box's body: its own paint texture, matte (painted steel; the old flat red at roughness 0.4 blew out)
    out[PB_TEX] = {"name": PB_TEX, "mapTo": PB_TEX, "class": "Material", "version": 1.5, "persistentId": pid(PB_TEX),
                   "Stages": [{"baseColorMap": "/levels/beamng_earth/art/shapes/beamngEarth/" + PB_TEX + ".png",
                               "metallicFactor": 0.0, "roughnessFactor": 0.6}, {}, {}, {}]}
    icons_png(os.path.join(OUT, "bne_au_amen_icons.png"))
    postbox_png(os.path.join(OUT, PB_TEX + ".png"))
    with open(os.path.join(OUT, "au_street_amenities.materials.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)


def main():
    materials()
    for name, lods, col in (("bne_au_payphone", [(4, payphone())], collision(0.45, 0.40, 2.2)),
                            ("bne_au_postbox", [(48, postbox()), (4, postbox(16, 3))], collision(0.26, 0.23, 1.27))):
        path = os.path.join(OUT, name + ".dae")
        write_dae(path, name, lods, col)
        print(path, os.path.getsize(path), "bytes", [sum(len(t) for t in m.tri.values()) for _, m in lods], "triangles")


if __name__ == "__main__":
    main()
