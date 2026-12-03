"""build_au_catseyes.py: Australia's raised retroreflective pavement markers, cat's eyes (mod/.../art/shapes/beamngEarth/
bne_au_rpm_*.dae, au_catseyes.materials.json), placed by server/catseyes.py.

    python tools/build_au_catseyes.py

AS 1742.2 cl 5.6 / AS/NZS 1906.3: a 100 x 100 mm plastic stud about 18 mm high, its reflector on the face the traffic
sees. Z up from the road at its origin; the traffic it faces comes along local +X, so its reflector is on the -X face
(the guide posts' convention, build_au_guideposts.py). One-way (uni-directional) studs carry a reflector on that face
only: white beside lane lines, red on the left edge line, yellow on the right edge of a divided road; the yellow
two-way (bi-directional) stud of a centre line carries one on both faces. The reflector is the whole sloped face,
retroreflectivity 1.0 (the materials file: set at runtime it does not show, 2026-12-04 in-game test).
Nothing to hit: the wheels roll over them (no collision mesh).
"""
import json
import os
import uuid

import numpy as np

from build_rail_crossing_props import OUT, Mesh, write_dae

SIZE = 0.10                 # m: along the traffic and across it
HEIGHT = 0.018
FACE = 0.02                 # m: the sloped reflector face's run along the traffic
BODY = "bne_au_rpm_body"
COLOURS = {
    BODY: ((0.80, 0.80, 0.78), 0.0, 0.55),                      # white plastic, matte
    "bne_au_rpm_white": ((0.95, 0.95, 0.92), 0.1, 0.2),
    "bne_au_rpm_red": ((0.80, 0.03, 0.03), 0.1, 0.2),
    "bne_au_rpm_yellow": ((0.98, 0.70, 0.05), 0.1, 0.2),
}
REFLECT = ("bne_au_rpm_white", "bne_au_rpm_red", "bne_au_rpm_yellow")
STUDS = {   # model: (front reflector, back reflector or None)
    "bne_au_rpm_white": ("bne_au_rpm_white", None),
    "bne_au_rpm_red": ("bne_au_rpm_red", None),
    "bne_au_rpm_yellow": ("bne_au_rpm_yellow", None),
    "bne_au_rpm_yellow2": ("bne_au_rpm_yellow", "bne_au_rpm_yellow"),
}


def stud(front, back):
    """A stud: a flat top, two sloped ends (-X front, +X back) and plain sides; the ends carry the reflectors."""
    m = Mesh(4)
    h, a, t = SIZE / 2, SIZE / 2 - FACE, HEIGHT
    m.face(BODY, [(-a, -h, t), (a, -h, t), (a, h, t), (-a, h, t)])
    m.face(front or BODY, [(-h, -h, 0.0), (-a, -h, t), (-a, h, t), (-h, h, 0.0)])     # faces -X (and up)
    m.face(back or BODY, [(h, -h, 0.0), (h, h, 0.0), (a, h, t), (a, -h, t)])         # faces +X
    m.face(BODY, [(-h, -h, 0.0), (h, -h, 0.0), (a, -h, t), (-a, -h, t)])            # faces -Y
    m.face(BODY, [(-a, h, t), (a, h, t), (h, h, 0.0), (-h, h, 0.0)])                # faces +Y
    return m


def materials():
    out = {}
    pid = lambda n: str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/" + n))     # noqa: E731
    for k, (col, met, rough) in COLOURS.items():
        out[k] = {"name": k, "mapTo": k, "class": "Material", "version": 1.5, "persistentId": pid(k),
                  "Stages": [{"baseColorFactor": [*col, 1.0], "metallicFactor": met, "roughnessFactor": rough},
                             {}, {}, {}]}
    for k in REFLECT:       # retroreflective prisms: light up in headlights, no light source
        out[k]["Stages"][0]["retroreflectivity"] = 1.0
    with open(os.path.join(OUT, "au_catseyes.materials.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


def main():
    materials()
    for name, (front, back) in STUDS.items():
        path = os.path.join(OUT, name + ".dae")
        m = stud(front, back)
        write_dae(path, name, [(4, m)], Mesh(4))
        print(path, os.path.getsize(path), "bytes", sum(len(t) for t in m.tri.values()), "triangles")


if __name__ == "__main__":
    np.seterr(all="raise")
    main()
