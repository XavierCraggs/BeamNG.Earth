"""auroadside: Australia's guide posts: where they stand, which colour they show."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auroadside  # noqa: E402
import guardrails  # noqa: E402
import roads  # noqa: E402


class Frame:
    enu_to_geodetic = staticmethod(lambda x, y, z: (y, x, z))
    geodetic_to_enu = staticmethod(lambda la, lo, h: (lo, la, h))


BOX = (-2000.0, -2000.0, 2000.0, 2000.0)


def line(n=1000.0):
    return np.c_[np.linspace(0.0, n, 50), np.zeros(50), np.zeros(50)]


AU = roads.Spec(9.0, "paved", False, "primary", False)
RED, WHITE = guardrails.GROUPS.index("au_guidepost_red"), guardrails.GROUPS.index("au_guidepost_white")


def au_rows(near, mapped=(), box=BOX):
    got = auroadside.furniture_rows(Frame, auroadside.read(near), box, lambda la, lo: la * 0 + 5.0, mapped)
    return np.array([r for r in got if r[0] in (RED, WHITE)]).reshape(-1, 17)


class GuidePostTest(unittest.TestCase):
    def test_both_sides_150_m_apart_one_metre_off_the_edge(self):
        r = au_rows([("a", AU, line(), 12.0)])
        self.assertEqual(sorted(set(r[:, 2])), [-5.5, 5.5])
        self.assertEqual(len(r), 14)
        self.assertEqual(sorted(set(np.round(np.diff(np.sort(r[r[:, 2] > 0, 1])), 3))), [150.0])
        self.assertEqual(set(r[:, 3]), {5.0}, "on the ground")
        self.assertEqual(set(r[:, 6]), {1.05})

    def test_red_on_the_left_white_on_the_right_the_reflector_faces_the_traffic(self):
        r = au_rows([("a", AU, line(), 12.0)])
        left, right = r[r[:, 2] > 0], r[r[:, 2] < 0]        # (left of a way along +X: +Y)
        self.assertTrue((left[:, 0] == RED).all() and (right[:, 0] == WHITE).all())
        # the model's front (-X) face shows the traffic along the way; its back face the colour of the other lane's
        self.assertTrue((r[:, 8] > 0.99).all(), "facing the traffic along +X")

    def test_a_one_way_road_runs_against_its_geometry(self):
        r = au_rows([("a", AU._replace(oneway=True, dir=-1), line(), 12.0)])
        self.assertTrue((r[:, 8] < -0.99).all(), "its traffic comes along -X")
        self.assertTrue((r[r[:, 2] > 0, 0] == WHITE).all(), "+Y is the driver's right going -X")
        self.assertTrue((r[r[:, 2] < 0, 0] == RED).all())

    def test_closer_in_a_bend(self):
        a = np.linspace(0.0, 1.0, 60)                   # a 300 m radius, 3000 m (the same length) and 40 m
        bend = np.c_[300 * np.sin(a), 300 * (1 - np.cos(a)), a * 0]
        wide = np.c_[3000 * np.sin(a / 10), 3000 * (1 - np.cos(a / 10)), a * 0]
        tight = np.c_[40 * np.sin(a * 7.5), 40 * (1 - np.cos(a * 7.5)), a * 0]
        counts = [len(au_rows([("a", AU, g, 12.0)])) for g in (wide, bend, tight)]
        self.assertGreater(counts[1], 2.5 * counts[0])
        self.assertGreater(counts[2], 3 * counts[1])
        gaps = np.diff(np.sort(au_rows([("a", AU, bend, 12.0)])[:, 1]))
        self.assertLess(np.median(gaps), 60.0, "tens of metres on a bend, not 150")

    def test_only_rural_sealed_roads_in_australia(self):
        self.assertEqual(len(au_rows([("a", AU._replace(urban=True), line(), 12.0)])), 0, "an urban kerbed street")
        for sp in (AU._replace(kmh=60.0), AU._replace(kind="gravel"), AU._replace(cls="residential"),
                   AU._replace(cls="service"), AU._replace(sides=(1, -1))):
            self.assertEqual(len(au_rows([("a", sp, line(), 12.0)])), 0, str(sp))
        for sp in (AU._replace(cls="tertiary"), AU._replace(kmh=100.0), AU._replace(cls="unclassified")):
            self.assertGreater(len(au_rows([("a", sp, line(), 12.0)])), 0, str(sp))

    def test_none_at_a_junction(self):
        side = roads.Spec(6.0, "paved", False, "residential", False)
        cross = np.c_[np.full(2, 450.0), [-200.0, 200.0], [0.0, 0.0]]
        got = au_rows([("a", AU, line(), 12.0), ("b", side, cross, 12.0)])
        self.assertEqual(len(got), 12)
        self.assertGreater(np.abs(got[:, 1] - 450.0).min(), 50.0)

    def test_same_posts_from_any_tile(self):
        whole = au_rows([("a", AU, line(), 12.0)])
        parts = []
        for box in ((-10.0, -50.0, 333.0, 50.0), (333.0, -50.0, 1100.0, 50.0)):
            parts += au_rows([("a", AU, line(), 12.0)], box=box).tolist()
        self.assertEqual(sorted(map(tuple, whole[:, 1:3].tolist())), sorted(tuple(r[1:3]) for r in parts))

    def test_the_groups_agree_with_the_mod_and_the_old_ones_did_not_move(self):
        self.assertEqual(guardrails.GROUPS[RED], "au_guidepost_red")
        self.assertEqual(guardrails.GROUPS[WHITE], "au_guidepost_white")
        self.assertEqual(guardrails.GROUPS.index("kantstolpe"), 9)
        self.assertEqual(guardrails.GROUPS.index("se_a19"), 22)


if __name__ == "__main__":
    unittest.main()
