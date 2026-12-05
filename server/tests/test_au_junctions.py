"""Australia's junction paint, secondary signal heads and pedestrian posts (aujunctions.py; furniture.junction_props'
secondaries; markings.arrows' AU spacing). Other countries keep their paint and props."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import aujunctions  # noqa: E402
import furniture  # noqa: E402
import markings  # noqa: E402
import roads  # noqa: E402

BOX = (-80.0, -80.0, 80.0, 80.0)


def way(fid, cls, end, width=10.0):
    sp = roads.Spec(width, "paved", True, cls, False)
    return (fid, sp, np.array([(0.0, 0.0, 0.0), (*end, 0.0)], np.float64), 153.0)


def cross(cls="primary", width=10.0):
    return [way("e", cls, (70, 0), width), way("n", cls, (0, 70), width), way("w", cls, (-70, 0), width),
            way("s", cls, (0, -70), width)]


def tee(stem="residential"):
    return [way("e", "residential", (70, 0), 8.0), way("n", stem, (0, 70), 8.0), way("w", "residential", (-70, 0), 8.0)]


def crosswalks_of(rs):
    """Two crosswalk dicts per arm 12 m out (as junctions.find's: a, b kerb to kerb, w along the road) and a kernel
    stop line on each."""
    out = []
    for _f, sp, pts, _l in rs:
        u = pts[1, :2] / np.hypot(*pts[1, :2])
        n = np.array([-u[1], u[0]])
        c = u * 12.0
        out.append({"a": np.r_[c - n * sp.width / 2, 0.0], "b": np.r_[c + n * sp.width / 2, 0.0], "w": 3.0})
        s = u * 14.0
        out.append({"a": np.r_[s, 0.0], "b": np.r_[s + n * sp.width / 2, 0.0], "w": 0.45, "stop": True})
    return out


SIGNAL = np.array([[0.0, 0.0]])


class PaintTest(unittest.TestCase):
    def test_signalised_crosswalks_are_two_broken_lines(self):
        rs = cross()
        kept, quads, cuts = aujunctions.paint(rs, crosswalks_of(rs), {}, SIGNAL, "AU", None, True)
        walks = [c for c in kept if not c.get("stop")]
        self.assertEqual(len(walks), 4)
        self.assertTrue(all(c["au"] and c["paint"] is False for c in walks), "their bars are not drawn")
        per = len(aujunctions.crosswalk_quads(walks[0]))
        self.assertEqual(per, 2 * 8, "two lines, 8 x 0.9 m dashes 0.3 m apart across 10 m each")
        q = aujunctions.crosswalk_quads(walks[0])[0]
        self.assertAlmostEqual(float(np.hypot(*(q[1] - q[0])[:2])), aujunctions.CROSS_DASH, places=6)
        self.assertAlmostEqual(float(np.hypot(*(q[0] - q[3])[:2])), aujunctions.CROSS_LINE_W, places=6)
        stops = [c for c in kept if c.get("stop")]
        self.assertEqual(len(stops), 4, "a stop line on every arm coming in")
        self.assertTrue(all(s["w"] == aujunctions.SIGNAL_STOP_W for s in stops))
        self.assertEqual(sorted(cuts), ["e", "n", "s", "w"], "the road lines end at them")

    def test_no_crosswalk_and_no_stop_line_without_signals(self):
        rs = cross("residential", 8.0)
        kept, quads, _ = aujunctions.paint(rs, crosswalks_of(rs), {}, np.zeros((0, 2)), "AU", None, True)
        self.assertFalse([c for c in kept if not c.get("stop")], "no zebra at an unsignalised junction")
        self.assertFalse([c for c in kept if c.get("stop")], "no stop line without a STOP sign")

    def test_give_way_line_at_the_stem_of_a_town_t(self):
        rs = tee()
        kept, quads, cuts = aujunctions.paint(rs, crosswalks_of(rs), {}, np.zeros((0, 2)), "AU", None, True)
        self.assertEqual(list(cuts), ["n"], "the Give Way line where junction_controls signs one")
        self.assertTrue(quads)
        for q in quads:
            self.assertAlmostEqual(float(np.hypot(*(q[1] - q[0])[:2])), aujunctions.GIVE_DASH, places=6)
            self.assertAlmostEqual(float(np.hypot(*(q[0] - q[3])[:2])), aujunctions.GIVE_W, places=6)
        mid = np.mean([q.mean(0) for q in quads], 0)
        self.assertGreater(mid[1], 4.0, "across the north arm")
        self.assertGreater(mid[0], 0.0, "on its half coming in: the east (left-hand traffic heading south)")

    def test_mapped_stop_sign_gets_a_solid_line(self):
        rs = tee()
        prio = np.array([[0.0, 9.0, 1.0]])
        kept, quads, _ = aujunctions.paint(rs, [], {}, np.zeros((0, 2)), "AU", prio, True)
        stops = [c for c in kept if c.get("stop")]
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0]["w"], aujunctions.STOP_W)
        self.assertFalse(quads)

    def test_pedestrian_posts_at_both_ends_facing_across(self):
        rs = cross()
        kept, _, _ = aujunctions.paint(rs, crosswalks_of(rs), {}, SIGNAL, "AU", None, True)
        rows = aujunctions.ped_rows(kept, rs, BOX)
        self.assertEqual(len(rows), 8)
        self.assertEqual({r[0] for r in rows}, {aujunctions.PED_GROUP})
        east = [r for r in rows if r[1] > 8.0 and abs(r[2]) > 5.0]      # (the east arm's crosswalk, x 12 m)
        self.assertEqual(len(east), 2)
        for r in east:
            self.assertGreater(abs(r[2]), 5.0 + aujunctions.PED_BACK_M - 0.01, "behind the kerb")
            self.assertLess(r[1], 12.0, "toward the junction")
            # the lantern's local -Y toward the far end: yaw turns local +x to (-f.y, f.x)
            f = np.array([0.0, -np.sign(r[2])])
            a = np.radians(r[4])
            self.assertAlmostEqual(np.cos(a), -f[1], places=6)
            self.assertAlmostEqual(np.sin(a), f[0], places=6)


class SignalTest(unittest.TestCase):
    def props(self, rs, country="AU"):
        return furniture.junction_props(rs, BOX, left_hand=country == "AU", country=country, signals=SIGNAL)

    def test_each_approach_gets_a_secondary_back_to_back_with_the_opposite_primary(self):
        rows = self.props(cross("primary", 7.0))
        self.assertEqual(len(rows), 8)
        prim, sec = rows[:4], rows[4:]
        self.assertTrue(all(r[0] == furniture.G_SIGNAL_AU for r in sec))
        for p, s in zip(prim, sec):
            self.assertAlmostEqual(p[4], s[4], msg="facing the same drivers")
            o = next(q for q in prim if abs((q[4] - p[4]) % 360 - 180) < 1)     # (the primary across)
            self.assertEqual((s[1], s[2], s[3]), (o[1], o[2], o[3]), "on the opposite arm's primary post")

    def test_stem_of_a_t_gets_its_secondary_on_the_far_kerb(self):
        rs = [way("e", "primary", (70, 0), 7.0), way("n", "primary", (0, 70), 7.0), way("w", "primary", (-70, 0), 7.0)]
        rows = self.props(rs)
        north = [r for r in rows if abs(r[4] - 180.0) < 1.0]
        self.assertEqual(len(north), 2)
        far = [r for r in north if r[2] < 0]
        self.assertEqual(len(far), 1, "across the through road, south of it")
        self.assertLess(far[0][1], 0.0, "on the drivers' right: west")

    def test_other_countries_keep_one_head(self):
        self.assertEqual(len(self.props(cross("primary", 7.0), "US")), 4)


class ArrowTest(unittest.TestCase):
    def test_australian_turn_lanes_get_three_arrows_through_lanes_two(self):
        pts = np.array([(0.0, 0.0, 0.0), (0.0, 120.0, 0.0)])
        osm = {"turn:lanes": "left|through|right"}
        us = markings.arrows(osm, pts, False, 9.0, 3, True)
        au = markings.arrows(osm, pts, False, 9.0, 3, True, au=True)
        self.assertEqual(len(us), 6)
        kinds = [k for _, _, k in au]
        self.assertEqual((kinds.count("left"), kinds.count("through"), kinds.count("right")), (3, 2, 3))


if __name__ == "__main__":
    unittest.main()
