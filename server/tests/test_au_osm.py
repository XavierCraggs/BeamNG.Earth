"""Australia's OpenStreetMap layers on by default there (Xavier, 2026-12-01: "mapped wins, AU rules fill gaps, coverage
check decides"): the mapped trees and ground (natural.at), the calming, road ends and barriers (drivefeat.at), the
Australian genera (natural_tree_info au), the rooftop solar (buildings.rooftop_solar)."""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import buildings  # noqa: E402
import drivefeat  # noqa: E402
import fast  # noqa: E402
import geodesy  # noqa: E402
import mapgeom  # noqa: E402
import natural  # noqa: E402
import vegetation as veg  # noqa: E402

BRISBANE, DUBBO, AUCKLAND, BALTIMORE = (-27.47, 153.03), (-32.25, 148.6), (-36.85, 174.76), (39.29, -76.61)


class SwitchesTest(unittest.TestCase):
    def test_natural_on_in_australia_only(self):
        for place in (BRISBANE, DUBBO):
            fl = natural.at(*place)
            self.assertTrue(fl.trees and fl.ground and fl.au, place)
            self.assertTrue(natural.veg_key(fl).startswith("-nat"), "its own cells' folder")
        for place in (AUCKLAND, BALTIMORE):
            self.assertEqual(natural.at(*place), natural.flags(), place)
        self.assertEqual(natural.veg_key(natural.flags()), natural.veg_key(), "elsewhere the folders as before")

    def test_drive_features_on_in_australia_only(self):
        fl = drivefeat.at(*BRISBANE)
        self.assertTrue(fl.calming and fl.ends and fl.barriers and fl.shards)
        self.assertFalse(fl.unpaved, "upstream keeps the unpaved grades off")
        self.assertEqual(drivefeat.at(*BALTIMORE), drivefeat.flags())
        frame = geodesy.EnuFrame(*BRISBANE, 0.0)
        self.assertTrue(drivefeat.at_xy(frame, np.array([[0.0, 0.0], [200.0, 100.0]])).calming)

    def test_global_keys_unchanged(self):
        if not (drivefeat.SHARDS or drivefeat.COUNTRY):     # (Australia's own are not in MapData.versions())
            self.assertIsNone(drivefeat.identity(object()))


class GeneraTest(unittest.TestCase):
    def info(self, tags, au):
        fast.require(703, "natural_tree_info au")
        return list(fast._ef.natural_tree_info([json.dumps(t) for t in tags], au)[0])

    def test_australian_genera(self):
        tags = [{"genus": "Ficus"}, {"species": "Melaleuca quinquenervia"}, {"species": "Melaleuca thymifolia"},
                {"genus": "Allocasuarina"}, {"species": "Avicennia marina"}, {"genus": "Eucalyptus"},
                {"genus": "Lophostemon"}, {"genus": "Acacia"}]
        au = [natural.AU_SPECIES[s] for s in self.info(tags, True)]
        self.assertEqual(au, ["au_rainforest", "au_box", "au_scrub", "au_sheoak", "au_mangrove", "eucalyptus", "au_box",
                              "au_scrub"])
        self.assertEqual([natural.AU_GROUP[n] for n in au],
                         ["dry_rainforest", "eucalypt", "scrub", "pine_west", "mangrove", "eucalypt", "eucalypt", "scrub"])
        for name in natural.AU_GROUP.values():
            self.assertIn(name, veg.BASE_GROUPS, "an Australian tile's list holds every group it uses")
        # elsewhere: as before (a named genus without a slot: the generic broadleaf)
        self.assertEqual(self.info(tags, False), [0, 0, 0, 0, 0, 14, 0, 0])
        self.assertEqual(self.info(tags, False), list(fast._ef.natural_tree_info([json.dumps(t) for t in tags])[0]))

    def test_defaults_cover_every_slot(self):
        self.assertEqual(len(natural.AU_SPECIES), 20)
        self.assertTrue(all(s in natural.DEFAULT_H for s in natural.AU_SPECIES))


class SolarTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(*BRISBANE, 0.0)

    def infra(self, pts):
        xy = np.asarray(pts, np.float64)
        lat, lon, _ = self.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
        n = len(xy)
        tags = json.dumps({"power": "generator", "generator:source": "solar", "generator:method": "photovoltaic",
                           "location": "roof"})
        return mapgeom.Features(
            layer="infrastructure", ids=np.array([f"pv{i}" for i in range(n)]), kind=np.full(n, mapgeom.POINT, np.uint8),
            part_off=np.arange(n + 1, dtype=np.int64), ring_off=np.arange(n + 1, dtype=np.int64),
            coord_off=np.arange(n + 1, dtype=np.int64), lonlat=np.column_stack((lon, lat)),
            attrs={"subtype": np.array(["power"] * n), "class": np.array(["generator"] * n),
                   "tags": np.array([tags] * n)})

    def blds(self, n):
        return type("B", (), {"ids": np.array([f"b{i}" for i in range(n)]), "kind": np.full(n, 3, np.uint8)})()

    def test_mapped_arrays_and_the_coverage_check(self):
        pts = [[10.0 + 20 * k, 10.0] for k in range(6)]
        got = buildings.rooftop_solar(self.frame, [self.infra(pts)], [self.blds(40)], 0.0, 0.0)
        self.assertIsNotNone(got)
        self.assertEqual(len(got[0]), 6)
        self.assertTrue(got[1], "6 arrays on 40 buildings: the map covers it")
        self.assertFalse(buildings.rooftop_solar(self.frame, [self.infra(pts)], [self.blds(400)], 0.0, 0.0)[1])
        self.assertIsNone(buildings.rooftop_solar(geodesy.EnuFrame(*BALTIMORE, 0.0), [self.infra(pts)],
                                                  [self.blds(40)], 0.0, 0.0), "Australia only")
        ring = np.array([[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]])
        self.assertTrue(buildings._pv_on(ring, got[0]))
        self.assertFalse(buildings._pv_on(ring + 200.0, got[0]))

    def test_a_house_takes_the_map(self):
        ring = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0]])
        n_on = n_hash = 0
        for i in range(60):
            for solar in ((np.array([[6.0, 5.0]]), True), (np.array([[500.0, 500.0]]), True),
                          (np.array([[500.0, 500.0]]), False)):
                spec = buildings.plan(ring, {"class": "house", "seed_id": i}, lat=BRISBANE[0], lon=BRISBANE[1])
                if spec.qld is None:
                    break
                hashed = spec.qld["solar"]
                mapped = buildings._pv_on(ring, solar[0])
                got = mapped or (not solar[1] and hashed)
                if solar[0][0, 0] == 6.0:
                    self.assertTrue(got, "a mapped array: panels")
                    n_on += 1
                elif solar[1]:
                    self.assertFalse(got, "the map is complete here: none")
                else:
                    n_hash += got
        self.assertGreater(n_on, 10)
        self.assertGreater(n_hash, 5, "sparse mapping: the hashed share fills in")


if __name__ == "__main__":
    unittest.main()
