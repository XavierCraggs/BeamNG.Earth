"""catseyes: Australia's cat's eyes on the lines of its main roads: colour, facing, spacing."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catseyes  # noqa: E402
import guardrails  # noqa: E402
import roads  # noqa: E402


class Frame:
    enu_to_geodetic = staticmethod(lambda x, y, z: (y, x, z))
    geodetic_to_enu = staticmethod(lambda la, lo, h: (lo, la, h))


BOX = (-2000.0, -2000.0, 2000.0, 2000.0)
TWO_WAY = roads.Spec(9.0, "paved", False, "primary", False)._replace(kmh=100.0)
G = {g: guardrails.GROUPS.index("au_rpm_" + g) for g in ("white", "red", "yellow", "yellow2")}


def line(n=1200.0):
    return np.c_[np.linspace(0.0, n, 61), np.zeros(61), np.zeros(61)]


def arc(radius, n=61, sweep=1.5):
    a = np.linspace(0.0, sweep, n)
    return np.c_[radius * np.sin(a), radius * (1 - np.cos(a)), np.zeros(n)]


def rows(near, country="AU"):
    got = catseyes.tile_rows(Frame, near, BOX, lambda la, lo: la * 0 + 5.0, country)
    return np.array(got).reshape(-1, 17)


class ColourTest(unittest.TestCase):
    def test_two_way_road_red_edges_yellow_centre(self):
        r = rows([("a", TWO_WAY, line(), 150.0)])
        groups = set(r[:, 0].astype(int))
        self.assertEqual(groups, {G["red"], G["yellow2"]})
        centre = r[r[:, 0] == G["yellow2"]]
        self.assertTrue(np.allclose(centre[:, 2], roads.driving_offset(TWO_WAY)))
        edges = r[r[:, 0] == G["red"]]
        self.assertEqual(len(set(np.sign(edges[:, 2]))), 2, "both edges")

    def test_red_faces_the_traffic_with_that_edge_on_its_left(self):
        r = rows([("a", TWO_WAY, line(), 150.0)])
        red = r[r[:, 0] == G["red"]]
        left, right = red[red[:, 2] > 0], red[red[:, 2] < 0]
        self.assertTrue(np.allclose(left[:, 8], 1.0), "left of the geometry: traffic along it (+X along +x)")
        self.assertTrue(np.allclose(right[:, 8], -1.0), "right: the other way")

    def test_divided_road_white_lanes_red_left_yellow_median(self):
        sp = roads.Spec(11.0, "paved", False, "motorway", True, 2.5, 1, 110.0)._replace(lanes=2)
        r = rows([("a", sp, line(), 150.0)])
        g = r[:, 0].astype(int)
        self.assertEqual(set(g), {G["white"], G["red"], G["yellow"]})
        self.assertGreater(r[g == G["red"], 2].min(), r[g == G["white"], 2].max(), "red on the traffic's left (+y)")
        self.assertLess(r[g == G["yellow"], 2].max(), r[g == G["white"], 2].min(), "yellow on its right")
        self.assertTrue(np.allclose(r[:, 8], 1.0), "all face the one way")

    def test_against_the_geometry_mirrors(self):
        sp = roads.Spec(11.0, "paved", False, "motorway", True, 2.5, -1, 110.0)._replace(lanes=2)
        r = rows([("a", sp, line(), 150.0)])
        g = r[:, 0].astype(int)
        self.assertLess(r[g == G["red"], 2].max(), 0.0)
        self.assertTrue(np.allclose(r[:, 8], -1.0))


class SpacingTest(unittest.TestCase):
    def test_24_m_on_a_straight(self):
        r = rows([("a", TWO_WAY, line(), 150.0)])
        c = np.sort(r[r[:, 0] == G["yellow2"], 1])
        self.assertEqual(set(np.round(np.diff(c), 3)), {24.0})

    def test_12_m_on_a_bend(self):
        r = rows([("a", TWO_WAY, arc(300.0), 150.0)])
        c = r[r[:, 0] == G["yellow2"]]
        d = np.hypot(*np.diff(c[np.argsort(np.arctan2(c[:, 1], 300.0 - c[:, 2]))][:, 1:3], axis=0).T)
        self.assertLess(np.median(d), 13.0)

    def test_on_the_ground_at_1_to_1(self):
        r = rows([("a", TWO_WAY, line(), 150.0)])
        self.assertTrue(np.allclose(r[:, 3], 5.005))
        self.assertTrue(np.allclose(r[:, 6], catseyes.HEIGHT_M))


class ScopeTest(unittest.TestCase):
    def test_only_australia(self):
        self.assertEqual(len(rows([("a", TWO_WAY, line(), 150.0)], "NZ")), 0)

    def test_no_minor_roads_or_links(self):
        self.assertEqual(len(rows([("a", TWO_WAY._replace(cls="residential"), line(), 150.0)])), 0)
        self.assertEqual(len(rows([("a", TWO_WAY._replace(link=True), line(), 150.0)])), 0)

    def test_none_inside_a_crossing_road(self):
        cross = roads.Spec(9.0, "paved", False, "primary", False)
        across = np.c_[np.full(41, 600.0), np.linspace(-300, 300, 41), np.zeros(41)]
        r = rows([("a", TWO_WAY, line(), 150.0), ("b", cross, across, 150.0)])
        self.assertGreater(len(r), 0)
        self.assertFalse(((np.abs(r[:, 1] - 600.0) < 4.5) & (np.abs(r[:, 2]) <= 4.5)).any())

    def test_groups_in_the_catalog(self):
        for g in G.values():
            self.assertTrue(guardrails.GROUPS[g].startswith("au_rpm_"))
        self.assertTrue(math.isclose(catseyes.STRAIGHT_M / catseyes.GRID_M, 2.0))


if __name__ == "__main__":
    unittest.main()
