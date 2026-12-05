"""Australia's detached houses on outlines that are no rectangle (Xavier, Yeppoon 2026-12-05): the skeleton roof keeps its
eaves, and the gutters, fascia, solar panels and vents come from that roof, not from the footprint's box (a gutter round
the empty corner of an L, a gable's outline over a hipped roof); gable ends in the house's gable look."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import buildings as bld  # noqa: E402

LAT, LON = -23.106, 150.735
L_RING = np.array([(0.0, 0), (20, 0), (20, 14), (9, 14), (9, 8), (0, 8)])


def _in_tris(pts, T):
    """Which points (k, 2) lie in one of the triangles T (t, 3, 2) (xy)."""
    pts = np.asarray(pts, np.float64)
    a, b, c = T[:, 0][None], T[:, 1][None], T[:, 2][None]
    p = pts[:, None, :]

    def cr(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])
    d1, d2, d3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
    neg = (d1 < -1e-9) | (d2 < -1e-9) | (d3 < -1e-9)
    pos = (d1 > 1e-9) | (d2 > 1e-9) | (d3 > 1e-9)
    return (~(neg & pos)).any(1)


def houses(roof, n=60, ring=L_RING):
    out = []
    for i in range(3000):
        s = bld.plan(ring, {"class": "house", "seed_id": f"t{i}"}, lat=LAT, lon=LON)
        if s.roof == roof and s.qld and s.skel:
            out.append(s)
            if len(out) >= n:
                break
    return out


class AuSkeletonRoofTest(unittest.TestCase):
    def test_nothing_floats_over_the_empty_corner_of_an_l(self):
        for roof in ("hipped", "gabled"):
            specs = houses(roof, 25)
            self.assertGreater(len(specs), 5, roof)
            for s in specs:
                P = bld.build([(s, 0.0, 0.0)])[0]
                eave = bld.QLD_EAVE_M[0] + bld.QLD_EAVE_M[1] + bld.GUTTER_M + 0.1
                corner = (P[:, 0] < 9.0 - eave) & (P[:, 1] > 8.0 + eave) & (P[:, 2] > 0.5)
                self.assertFalse(corner.any(), (roof, s.seed, P[corner][:3]))

    def test_a_hipped_l_has_eaves_all_round(self):
        for s in houses("hipped", 10):
            m = bld.Mesh()
            info = bld._roof(m, s, np.asarray(s.ring, np.float64), s.height, bld._Looks(s.seed))
            self.assertIsInstance(info, bld._AuRoof)
            self.assertTrue((info.dist > 0.4).all(), "the house's own eaves on every edge")
            self.assertLess(info.ze, s.height, "the eave line under the wall top")

    def test_gable_ends_take_the_gable_look_not_the_window_sheet(self):
        for s in houses("gabled", 15):
            m = bld.Mesh()
            info = bld._roof(m, s, np.asarray(s.ring, np.float64), s.height, bld._Looks(s.seed))
            self.assertIsInstance(info, bld._AuRoof)
            self.assertTrue(len(info.gab), "gables")
            self.assertTrue((info.dist == 0).any() and (info.dist > 0).any(), "gable ends on their walls, eaves elsewhere")
            P, _uv, T, M, C = m.arrays()
            want = bld._Looks(s.seed)[s.gable[0]]
            P = np.asarray(P, np.float64)
            nrm = [np.cross(P[T[t][1]] - P[T[t][0]], P[T[t][2]] - P[T[t][0]]) for t in range(len(T))]
            vertical = [t for t in range(len(T)) if np.ptp(P[T[t]][:, 2]) > 0.3 and
                        abs(nrm[t][2]) < 1e-3 * np.linalg.norm(nrm[t])]
            self.assertTrue(vertical)
            for t in vertical:
                self.assertEqual((int(M[t]), tuple(int(v) for v in C[T[t][0]])), want)

    def test_solar_panels_lie_on_the_roof(self):
        n = 0
        for s in houses("hipped", 60) + houses("gabled", 60):
            if not s.qld["solar"]:
                continue
            m = bld.Mesh()
            info = bld._roof(m, s, np.asarray(s.ring, np.float64), s.height, bld._Looks(s.seed))
            pm = bld.Mesh()
            if not bld._au_face_solar(pm, s, info, bld._Looks(s.seed)):
                continue
            n += 1
            P = pm.arrays()[0]
            tri = info.tri.reshape(-1, 3, 3)
            inside = _in_tris(P[:, :2], tri[:, :, :2])
            self.assertTrue(inside.all(), s.seed)
            self.assertLess(float(P[:, 2].max()), float(tri[:, :, 2].max()) + 0.2)
        self.assertGreater(n, 3)

    def test_other_countries_keep_their_skeleton_roof(self):
        s = bld.plan(L_RING, {"class": "house", "roof_shape": "hipped", "seed_id": "x"}, lat=48.1, lon=11.6)
        if s.skel:
            self.assertIsNone(s.qld)
            self.assertIsNone(bld._roof(bld.Mesh(), s, np.asarray(s.ring, np.float64), s.height, bld._Looks(s.seed)))


if __name__ == "__main__":
    unittest.main()
