"""airportgrade: runways graded into a DEM sampler. Away from airports the DEM bit for bit; on a runway the
graded field (runwaygeom), the same whichever box asks first (plans per group, cached); the wrapped DEM
(far tiles) gives the same heights as apply."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import airportfixtures as fx  # noqa: E402
import airportgrade  # noqa: E402
import runwaygeom  # noqa: E402


class PlaneDem:
    """dem.Dem-like: a bumpy plane (zoom ignored); counts calls."""

    def __init__(self):
        self.fn = fx.plane(100.0, 0.01, -0.005, bumps=3.0)
        self.calls = 0

    def sample(self, lat, lon, zoom, progress=None):
        self.calls += 1
        return self.fn(lat, lon)


class AirportGradeTest(unittest.TestCase):
    def setUp(self):
        self.db = fx.db()
        self.dem = PlaneDem()
        self.ag = airportgrade.AirportGrader(self.db, self.dem)

    def grid(self, lat0, lon0, half=0.01, n=81):
        la, lo = np.meshgrid(np.linspace(lat0 - half, lat0 + half, n), np.linspace(lon0 - half, lon0 + half, n), indexing="ij")
        return la, lo

    def test_runway_pads_cover_the_paved_runways_end_to_end(self):
        # (GitHub #337: only the markings were drawn; the runway's own surface came from the photo alone)
        import geodesy
        la, lo = self.grid(45.0, 7.0)
        pads = self.ag.runway_pads(la, lo)
        rws = [r for g in self.ag._groups(la, lo) for r in g if r.paved and not r.closed and r.surface != "water"]
        self.assertEqual(len(pads), len(rws))
        self.assertTrue(rws)
        for (pla, plo), rw in zip(pads, rws):
            f = geodesy.EnuFrame(float(np.mean(pla)), float(np.mean(plo)), 0.0)
            e, n, _ = f.geodetic_to_enu(pla, plo, np.zeros(4))
            sides = np.hypot(np.diff(np.r_[e, e[:1]]), np.diff(np.r_[n, n[:1]]))
            self.assertAlmostEqual(float(max(sides)), rw.length_m, delta=1.0)
            self.assertAlmostEqual(float(min(sides)), rw.width_m + 2 * airportgrade.RUNWAY_PAD_SHOULDER_M, delta=0.5)
        self.assertEqual(self.ag.runway_pads(*self.grid(46.0, 8.0)), [], "no runway: no pads")

    def test_far_from_airports_untouched(self):
        la, lo = self.grid(46.0, 8.0)
        z = self.dem.fn(la, lo)
        out = self.ag.apply(la, lo, z)
        self.assertIs(out, z)
        self.assertEqual(self.ag.stats["plans"], 0)

    def test_runway_graded_and_cached(self):
        la, lo = self.grid(45.0, 7.0)
        z = self.dem.fn(la, lo)
        out = self.ag.apply(la, lo, z)
        self.assertGreater(np.abs(out - z).max(), 0.1, "the bumps are graded away on the runways")
        plans = self.ag.stats["plans"]
        self.assertGreater(plans, 0)
        # the same as runwaygeom with the group's plans, on the ground smoothed round the airport (airportsmooth)
        groups = self.ag._groups(la, lo)
        zs = z
        for g in groups:
            self.ag.plans_for(g)
            zs = self.ag._surfaces[frozenset(r.id for r in g)].apply(la, lo, zs)
        want = runwaygeom.apply([p for g in groups for p in self.ag.plans_for(g)], la, lo, zs)[0]
        np.testing.assert_array_equal(out, want)
        # a smaller box over the same runway: same heights there, no new plans
        sub = self.ag.apply(la[30:50, 30:50], lo[30:50, 30:50], z[30:50, 30:50])
        np.testing.assert_array_equal(sub, out[30:50, 30:50])
        self.assertEqual(self.ag.stats["plans"], plans)

    def test_marking_chunks(self):
        """A runway's markings as road chunks: white / yellow line materials, pieces of at most
        MARK_PIECE_M, each in exactly one road tile (its midpoint's), z from the elevation function."""
        import geodesy
        import roads
        frame = geodesy.EnuFrame(45.0, 7.0)
        elev = lambda la, lo: self.ag.apply(la, lo, self.dem.fn(la, lo))     # noqa: E731
        tiles = [(tx, ty) for tx in range(-8, 8) for ty in range(-8, 8)]
        per = {t: self.ag.tile_chunks(frame, *t, elev, roads.tile_bbox) for t in tiles}
        allc = [c for cs in per.values() for c in cs]
        self.assertGreater(len(allc), 50)
        self.assertLessEqual({c["m"] for c in allc}, {"line_runway_white", "line_runway_yellow"})
        for (tx, ty), cs in per.items():
            x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
            for c in cs:
                n = np.array(c["n"])
                L = float(np.hypot(*(n[-1, :2] - n[0, :2])))
                self.assertLessEqual(L, airportgrade.MARK_PIECE_M + 1e-6)
                mx, my = (n[0, :2] + n[-1, :2]) / 2
                self.assertTrue(x0 - 0.01 <= mx < x1 + 0.01 and y0 - 0.01 <= my < y1 + 0.01)
        c = allc[0]
        la, lo, _ = frame.enu_to_geodetic(np.array([c["n"][0][0]]), np.array([c["n"][0][1]]), np.zeros(1))
        _, _, z = frame.geodetic_to_enu(la, lo, elev(la, lo))
        self.assertAlmostEqual(c["n"][0][2], float(z[0]), places=2)
        far = self.ag.tile_chunks(frame, 400, 400, elev, roads.tile_bbox)
        self.assertEqual(far, [], "no runway, no markings")

    def test_wrapped_dem(self):
        la, lo = self.grid(45.0, 7.0, half=0.004, n=41)
        src = self.ag.wrap(self.dem)
        np.testing.assert_array_equal(src.sample(la, lo, 15), self.ag.apply(la, lo, self.dem.fn(la, lo)))

    def test_crossing_runways_share_the_raw_dem_plane(self):
        import geodesy
        group = self.ag._groups(np.array([45.0]), np.array([7.005]))[0]
        main = runwaygeom.geometry(min(group, key=runwaygeom.order_key))
        frame = main.frame

        def terrain(lat, lon):
            s, t = main.st(lat, lon, frame)
            x = s / main.length
            return 70.0 + 20.0 * np.sin(np.pi * x) + 0.2 * t + 80.0 * (np.abs(x - 0.5) < 0.001)

        self.dem.fn = terrain
        la, lo = main.latlon(np.linspace(0.1, 0.9, 33) * main.length, 0.0)
        expected = np.median(frame.geodetic_to_enu(la, lo, terrain(la, lo))[2])
        other = geodesy.EnuFrame(main.lat_c + 0.01, main.lon_c - 0.01, 50.0)
        for rw in group:
            g = runwaygeom.geometry(rw)
            for step in (1, 2):
                stations = np.r_[-2.0, np.arange(0, g.length, step), g.length, g.length + 2]
                for t in (0, -g.paved_half, g.paved_half + 2):
                    lat, lon = g.latlon(stations, t)
                    z = terrain(lat, lon) + 30.0
                    cut = len(z) // 2
                    out = np.r_[self.ag.protect(lat[:cut], lon[:cut], z[:cut]),
                                self.ag.protect(lat[cut:], lon[cut:], z[cut:])]
                    np.testing.assert_allclose(frame.geodetic_to_enu(lat, lon, out)[2], expected, atol=1e-6, rtol=0)
                    e, n, u = other.geodetic_to_enu(lat, lon, out)
                    lat2, lon2, z2 = other.enu_to_geodetic(e, n, u)
                    np.testing.assert_allclose(frame.geodetic_to_enu(lat2, lon2, z2)[2], expected, atol=1e-5, rtol=0)
        lat, lon = main.latlon([main.length / 2], [main.paved_half + 12])
        z = terrain(lat, lon)
        self.assertIs(self.ag.protect(lat, lon, z), z)

    def test_failed_raw_dem_does_not_memoize_a_fallback_plane(self):
        import revisit
        group = self.ag._groups(np.array([45.0]), np.array([7.005]))[0]
        main = min(group, key=runwaygeom.order_key)
        frame = runwaygeom.geometry(main).frame
        expected = np.median([frame.geodetic_to_enu(e.lat, e.lon, e.elev_m)[2] for e in (main.le, main.he)])
        sample = self.dem.sample

        def missing(lat, lon, zoom):
            revisit.fault(here=True)
            return np.full_like(lat, np.nan)

        self.dem.sample = missing
        with revisit.scope() as scope:
            provisional = self.ag.plans_for(group)
        self.assertFalse(scope.complete)
        self.assertAlmostEqual(provisional[0].level.up, expected)
        self.dem.sample = sample
        recovered = self.ag.plans_for(group)
        self.assertNotAlmostEqual(recovered[0].level.up, expected)
        self.assertIs(recovered, self.ag.plans_for(group))

    def test_lattice_encoding_and_l0_keep_the_same_surface(self):
        import tempfile
        from unittest.mock import patch
        import heightmap

        group = self.ag._groups(np.array([45.0]), np.array([7.005]))[0]
        main = self.ag.plans_for(group)[0]
        g, level = main.geom, main.level
        frame = level.frame
        raw = lambda lat, lon: self.dem.fn(lat, lon) - 18.0
        arch = self.ag.protect_sampler(lambda lat, lon: raw(lat, lon) + 35.0)
        size = 2 * heightmap.CHUNK
        with tempfile.TemporaryDirectory() as d:
            for square in (1.0, 2.0):
                with patch.object(heightmap, "SQUARE", square):
                    chunks = heightmap.ChunkCache()
                    for cx in (-size * square / 2, size * square / 2):
                        for sampler, post, cache in (
                            (arch, None, chunks),
                            (raw, self.ag.protect_block_post(frame, lambda u, keep: u + 35.0), None),
                            (raw, self.ag.protect_block_post(frame, None), None),
                        ):
                            keep = {}
                            info = heightmap.generate(frame, sampler, str(Path(d) / "block.png"), cx=cx,
                                                      size=size, keep=keep, post=post, chunks=cache)
                            lat, lon = keep["lat"], keep["lon"]
                            core = runwaygeom.level_pad_dist(g, lat, lon) == 0.0
                            self.assertTrue(core.any())
                            decoded = info["zBase"] + keep["qgrid"] * info["q"]
                            np.testing.assert_allclose(decoded[core], level.up, atol=info["q"] + 0.01, rtol=0)
                            holes = np.ones_like(core)
                            masked = self.ag.without_level_holes(lat, lon, holes, square)
                            self.assertFalse(masked[core].any())
                            self.assertTrue(masked[0, 0])

    def test_water_closed_and_reference_only_runways_stay_untouched(self):
        import airports
        aps = [fx.airport(i, ident, 45.0, lon)
               for i, (ident, lon) in enumerate((("WATR", 7.0), ("CLSD", 7.1), ("RFPT", 7.2)), 1)]
        rows = [fx.runway(1, aps[0], 45.0, 7.0, 90.0, 900.0, surface="WATER"),
                fx.runway(2, aps[1], 45.0, 7.1, 90.0, 900.0, closed=1),
                fx.runway(3, aps[2], 45.0, 7.2, 90.0, 900.0, ends=())]
        db = airports.AirportDB.from_csv(fx.to_csv(aps, fx.AIRPORT_COLS), fx.to_csv(rows, fx.RUNWAY_COLS))
        ag = airportgrade.AirportGrader(db, self.dem)
        for rw in db.runways:
            la, lo = (np.array([v]) for v in rw.center)
            z = self.dem.fn(la, lo)
            self.assertIs(ag.apply(la, lo, z), z)
            self.assertIs(ag.protect(la, lo, z), z)


if __name__ == "__main__":
    unittest.main()
