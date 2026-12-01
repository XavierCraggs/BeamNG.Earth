"""Australia's council tree inventories (streettrees): names, numbers, the per-cell requests and their cache, the
dedupe against mapped trees, and the switch (natural.at's council flag, its own vegetation folder)."""
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import natural  # noqa: E402
import streettrees as st  # noqa: E402

MELBOURNE_CBD, DUBBO, BALTIMORE = (-37.8136, 144.9631), (-32.25, 148.6), (39.29, -76.61)


class _Resp:
    def __init__(self, body):
        self.body = body


class FakeNet:
    """Answers every URL with doc (a dict: GeoJSON) and counts the requests; fail: raises instead."""

    def __init__(self, doc, fail=False):
        self.doc, self.fail, self.urls = doc, fail, []

    def get(self, url, kind="demand", max_bytes=None):
        self.urls.append(url)
        if self.fail:
            raise OSError("offline")
        return _Resp(json.dumps(self.doc).encode())


def _fc(points):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [x, y]}, "properties": p}
        for x, y, p in points]}


class NamesTest(unittest.TestCase):
    def test_botanical(self):
        cases = {"Lophostemon confertus": "Lophostemon confertus",
                 "Eucalyptus sp.": "Eucalyptus",
                 "Platanus x acerifolia": "Platanus acerifolia",
                 "Ulmus procera 'Louis van Houtte'": "Ulmus procera",
                 "Corymbia citriodora (Lemon-scented Gum)": "Corymbia citriodora",
                 "Vacant site": "", "": "", "Unknown": ""}
        for raw, want in cases.items():
            self.assertEqual(st.botanical(raw), want, raw)
        self.assertEqual(st.botanical(None, "Ficus", "macrophylla"), "Ficus macrophylla")
        self.assertEqual(st.botanical(None, "Ficus", "Ficus microcarpa"), "Ficus microcarpa")
        # (Adelaide and Gold Coast write every word with a capital)
        self.assertEqual(st.botanical("Platanus X Acerifolia"), "Platanus acerifolia")
        self.assertEqual(st.botanical(None, "Livistona", "Australis"), "Livistona australis")

    def test_split_names_and_units(self):
        src = st.Source("t", "t", "arcgis", "", (0, 0, 0, 0), "", "", genus="GENUS", species="SPECIES",
                        dbh="DBH", dbh_scale=100.0)
        a = st._rows(src, [(150.0, -30.0, {"GENUS": "Ficus", "SPECIES": "Benjamina", "DBH": ".3"})])
        self.assertEqual(str(a["name"][0]), "Ficus benjamina")       # (not the guessed "species" field alone)
        self.assertAlmostEqual(float(a["dbh"][0]), 30.0, places=3)

    def test_csv_wkt_mercator(self):
        src = st.Source("t", "t", "file", "", (0, 0, 0, 0), "", "", sci="Species")
        recs = st._csv_records('"Species","Geometry"\n"Celtis Australis","POINT (15427858.19 -4150952.54)"\n', src)
        x, y, _ = recs[0]
        self.assertAlmostEqual(x, 138.5908, places=3)
        self.assertAlmostEqual(y, -34.9048, places=3)

    def test_numbers(self):
        self.assertEqual(st._num("12"), 12.0)
        self.assertEqual(st._num("12.5 m"), 12.5)
        self.assertEqual(st._num("6-10"), 8.0)
        self.assertTrue(math.isnan(st._num("")))
        self.assertTrue(math.isnan(st._num(None)))

    def test_tags(self):
        t = json.loads(st.tree_tags("Ficus macrophylla", 14.0, 80.0, 12.0))
        self.assertEqual(t["species"], "Ficus macrophylla")
        self.assertEqual(t["height"], "14.0")
        self.assertAlmostEqual(float(t["circumference"]), math.pi * 0.8, places=2)
        self.assertEqual(t["diameter_crown"], "12.0")
        t = json.loads(st.tree_tags("", math.nan, 900.0, math.nan))       # (out of range: left out)
        self.assertEqual(t, {"natural": "tree"})


class CellTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        st._mem.clear()
        st._whole.clear()
        st._down.clear()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        st._down.clear()

    def _melb_cell(self):
        n = 2 ** 14
        x = int((MELBOURNE_CBD[1] + 180.0) / 360.0 * n)
        lr = math.radians(MELBOURNE_CBD[0])
        y = int((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n)
        return x, y

    def test_one_request_a_cell_then_the_cache(self):
        x, y = self._melb_cell()
        w, s, e, n = st.cell_box(x, y, 14)
        mid = ((w + e) / 2, (s + n) / 2)
        doc = _fc([(mid[0], mid[1], {"scientific_name": "Platanus x acerifolia", "diameter_breast_height": 60}),
                   (mid[0] + 1.0, mid[1], {"scientific_name": "Ficus macrophylla"})])     # (outside the cell)
        net = FakeNet(doc)
        lon, lat, tags, ok = st.cell_trees(x, y, 14, self.dir, net)
        self.assertTrue(ok)
        self.assertEqual(len(lon), 1)
        self.assertEqual(json.loads(tags[0])["species"], "Platanus acerifolia")
        self.assertEqual(len(net.urls), 1)
        self.assertIn("in_bbox%28geolocation", net.urls[0])
        st._mem.clear()
        lon2, _, _, ok2 = st.cell_trees(x, y, 14, self.dir, FakeNet(doc, fail=True))     # (from the disk)
        self.assertTrue(ok2)
        self.assertEqual(len(lon2), 1)

    def test_a_failed_source_marks_the_cell_incomplete(self):
        x, y = self._melb_cell()
        net = FakeNet({}, fail=True)
        lon, _, _, ok = st.cell_trees(x, y, 14, self.dir, net)
        self.assertFalse(ok)
        self.assertEqual(len(lon), 0)
        st.cell_trees(x, y, 14, self.dir, net)          # (asked once a session)
        self.assertEqual(len(net.urls), 1)

    def test_no_source_no_request(self):
        net = FakeNet(_fc([]))
        lon, _, _, ok = st.cell_trees(14000, 9000, 14, self.dir, net)
        self.assertTrue(ok)
        self.assertEqual((len(lon), len(net.urls)), (0, 0))


class DedupeTest(unittest.TestCase):
    def test_mapped_wins_and_councils_once(self):
        have = np.array([[0.0, 0.0]])
        new = np.array([[1.0, 1.0], [10.0, 0.0], [11.0, 0.5], [30.0, 0.0]])
        self.assertEqual(st.dedupe(have, new, 4.0).tolist(), [False, True, False, True])
        self.assertEqual(st.dedupe(np.zeros((0, 2)), new, 4.0).tolist(), [True, True, False, True])

    def test_tree_inputs_takes_them_with_their_genera(self):
        to3857 = lambda lon, lat: (np.asarray(lon) * 111320.0, np.asarray(lat) * 111320.0)    # noqa: E731
        extra = ([0.0, 0.001], [0.0, 0.0], [st.tree_tags("Ficus macrophylla", 15.0), st.tree_tags("Eucalyptus")])
        got = natural.tree_inputs([], to3857, au=True, extra=extra)
        pts, slot, h = got[0], got[1], got[2]
        self.assertEqual(len(pts), 2)
        self.assertEqual(natural.AU_SPECIES[slot[0]], "au_rainforest")
        self.assertEqual(natural.AU_SPECIES[slot[1]], "eucalyptus")
        self.assertEqual(float(h[0]), 15.0)


class SwitchTest(unittest.TestCase):
    def test_flag_and_folder(self):
        fl = natural.at(*MELBOURNE_CBD)
        self.assertEqual(fl.council, st.ON)
        if st.ON:
            self.assertIn(f"s{st.VERSION}", natural.veg_key(fl))
        for place in (DUBBO, BALTIMORE):            # (no council there: their folders as before)
            fl = natural.at(*place)
            self.assertFalse(fl.council, place)
            self.assertNotIn("s", natural.veg_key(fl).replace("-nat", ""), place)


if __name__ == "__main__":
    unittest.main()
