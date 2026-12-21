"""How much work Australia's scenery does, counted rather than timed (the same numbers on every machine). Each part is at
its floor: it looks a thing up once per thing there is to look up, asks the ground in one go, and touches nothing that is
out of reach. A count that grows with the samples, posts, houses or far roads where it did not before fails here."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auroadside  # noqa: E402
import buildings  # noqa: E402
import climate  # noqa: E402
import fast  # noqa: E402
import guardrails  # noqa: E402
import roads  # noqa: E402
import surface  # noqa: E402


def block(lat, lon, n, m=1024.0):
    """Coordinates of an n x n terrain block of side m metres about a point."""
    d = (np.arange(n) - (n - 1) / 2) * m / (n - 1)
    x, y = np.meshgrid(d / (111320.0 * np.cos(np.radians(lat))), d / 110574.0)
    return lat + y, lon + x


class TerrainWorkTest(unittest.TestCase):
    PLACES = {"Cunninghams Gap": (-28.0525, 152.394), "Alice Springs": (-23.70, 133.88), "Cairns": (-16.92, 145.77),
              "Hobart": (-42.88, 147.33)}

    def test_a_climate_cell_is_looked_up_once_however_many_samples_lie_in_it(self):
        for name, at in self.PLACES.items():
            fine, coarse = (surface._au_plan(*block(*at, n)) for n in (512, 64))
            la, lo = block(*at, 512)
            # the floor: each cell of the 0.01 degree vegetation grid the block meets has to be read at least once (its lines
            # and the 0.1 degree climate grid's coincide)
            floor = (len(np.unique(np.floor(la * 100 + 1e-9))) * len(np.unique(np.floor(lo * 100 + 1e-9))))
            self.assertEqual(fine.samples, 512 * 512)
            self.assertLessEqual(abs(fine.cells - floor), 3, (name, fine.cells, floor))
            self.assertEqual(fine.cells, coarse.cells, "64 times the samples, the same lookups")
            self.assertGreater(fine.samples / fine.cells, 10000, name)

    def test_the_state_outlines_are_settled_for_the_whole_block(self):
        for name in ("Cunninghams Gap", "Alice Springs"):
            self.assertEqual(surface._au_plan(*block(*self.PLACES[name], 128)).states, "all", name)
        for name in ("Cairns", "Hobart"):
            self.assertEqual(surface._au_plan(*block(*self.PLACES[name], 128)).states, "mixed", "the coast: asked per sample")
        self.assertIsNone(surface._au_plan(*block(-41.31, 174.78, 64)), "New Zealand: no plan, no work")


class Frame:
    enu_to_geodetic = staticmethod(lambda x, y, z: (y, x, z))
    geodetic_to_enu = staticmethod(lambda la, lo, h: (lo, la, h))


class Ground:
    """A hillside that counts what is asked of it."""

    def __init__(self):
        self.asked = []

    def __call__(self, la, lo):
        self.asked.append(len(la))
        return 5.0 - 0.5 * np.maximum(la - 6.0, 0.0)


SPEC = roads.Spec(9.0, "paved", False, "primary", False)._replace(kmh=100.0, sides=())
BOX = (0.0, -128.0, 256.0, 128.0)


def winding(y=0.0, n=600):
    """A road along +X of n points 5 m apart, swinging from side to side in bends of about 130 m radius."""
    x = np.arange(n) * 5.0 - 1200.0
    return np.c_[x, y + 45.0 * np.sin(x / 78.0), np.zeros(n)]


class RoadsideWorkTest(unittest.TestCase):
    def tile(self, near):
        ground, r = Ground(), auroadside.read(near)
        rails = auroadside.barrier_rows(Frame, r, BOX, ground)
        rest = auroadside.furniture_rows(Frame, r, BOX, ground, rails)
        return r, ground.asked, rails, rest

    def test_the_ground_is_asked_twice_however_much_stands_on_it(self):
        for k in (1, 3):
            near = [(f"r{i}", SPEC, winding(40.0 * i), 12.0) for i in range(k)]
            _, asked, rails, rest = self.tile(near)
            self.assertGreater(len(rails), 10 * k)
            self.assertGreater(len(rest), 5)
            self.assertEqual(len(asked), 2, "the barriers' places depend on it, so once for them and once for the rest")
            self.assertEqual(asked[1], len(rest), "one height a post or sign")

    def test_a_line_is_read_once_for_every_rule(self):
        line = winding()
        length = float(np.hypot(*np.diff(line[:, :2], axis=0).T).sum())
        r, _, _, rest = self.tile([("a", SPEC, line, 12.0)])
        groups = {guardrails.GROUPS[x[0]] for x in rest}
        self.assertTrue(any(g.startswith("au_chevron") for g in groups), groups)
        self.assertTrue(any(g.startswith("au_guidepost") for g in groups), groups)
        # the barriers' 2.8 m modules and one 5 m grid that posts, warnings and chevrons share
        once = int(np.ceil(length / guardrails.MODULE_STEP_M) + np.ceil(length / 5.0))
        self.assertEqual(r.work[0], once)
        auroadside.furniture_rows(Frame, r, BOX, Ground())
        self.assertEqual(r.work[0], once, "and not again")

    def test_roads_out_of_reach_are_never_measured(self):
        near = [("a", SPEC, winding(), 12.0), ("b", SPEC._replace(cls="tertiary"), np.array([(40.0, -90.0, 0.0), (45.0, 90.0, 0.0)]), 8.0)]
        far = [(f"f{i}", SPEC._replace(cls="tertiary"), winding(3000.0 + 50.0 * i), 8.0) for i in range(200)]
        (few, _, rails, rest), (many, _, rails2, rest2) = self.tile(near), self.tile(near + far)
        self.assertGreater(few.work[1], 0)
        self.assertEqual(many.work[1], few.work[1], "200 more roads, not one more distance")
        self.assertEqual((rails, rest), (rails2, rest2))


class Looks(buildings._Looks):
    def __init__(self, seed):
        super().__init__(seed)
        self.names = []

    def __getitem__(self, name):
        self.names.append(name)
        return super().__getitem__(name)


class Counting:
    """The native module, noting the names of Australia's kernels as they are asked for."""

    def __init__(self, real):
        self.real, self.calls = real, []

    def __getattr__(self, name):
        if name.startswith(("au_", "Au")):
            self.calls.append(name)
        return getattr(self.real, name)


class HouseWorkTest(unittest.TestCase):
    def houses(self, n):
        ring = np.array([(0.0, 0.0), (12.0, 0.0), (12.0, 9.0), (0.0, 9.0)])
        got = [buildings.plan(ring, {"class": "house", "seed_id": i}, lat=-27.47, lon=153.03) for i in range(n)]
        return [s for s in got if s.qld]

    def test_a_house_is_one_call_whatever_it_has(self):
        """One native call a house, that names each material once: 4 vertices a quad, no more than the shape needs."""
        hs = self.houses(60)
        kinds = {tuple(bool(s.qld[k]) for k in ("solar", "whirly", "awn")) for s in hs}
        self.assertGreater(len(kinds), 4, "houses with and without each extra")
        real = fast._ef
        fast._ef = counted = Counting(real)
        try:
            for s in hs:
                m, looks = buildings.Mesh(), Looks(s.seed)
                buildings._qld_extras(m, s, buildings.drawn_ring(s), 3.0, 0.0, 0.0, None, looks)
                self.assertLessEqual(len(looks.names), 7)
                self.assertLessEqual(len(looks.names) - len(set(looks.names)), 1)
                self.assertEqual(len(m.T) // 3, len(m.M))
        finally:
            fast._ef = real
        self.assertEqual(counted.calls, ["au_house_extras"] * len(hs))

    def test_a_street_is_two_calls_a_house_at_most(self):
        """What it stands on (only when raised) and what is fixed to it: nothing per stump, stair step or window."""
        hs = self.houses(60)
        raised = sum(buildings._hs_floor(s, 0.0, 2.0) is not None for s in hs)
        self.assertGreater(raised, 10)
        real = fast._ef
        fast._ef = counted = Counting(real)
        try:
            buildings.build([(s, 0.0, 2.0) for s in hs])
        finally:
            fast._ef = real
        self.assertEqual({k: counted.calls.count(k) for k in set(counted.calls)},
                         {"AuRaised": raised, "au_house_extras": len(hs)})


if __name__ == "__main__":
    unittest.main()
