"""Australia's council tree inventories read straight into the generator, as NVIS is (vegclass), not imported to OSM
(Xavier, 2026-12-01). Each council (or territory) that publishes its street and park trees with a position and a
botanical name is one Source: a cell (mapcells.ZOOM) inside a source's box asks that source for the trees in the cell
alone (one request, its own query by box: ArcGIS, Opendatasoft, Socrata), keeps the answer in the cache
(<cache_dir>/streettrees/v<VERSION>/<source>/<x>/<y>.npz) and never asks again; a source that only hands out whole
files (CKAN CSV / GeoJSON) is fetched once, kept whole, and clipped per cell. Cells outside every source's box do
nothing at all (natural.at's flag off: their vegetation files as before).

The trees go in as mapped trees (natural.tree_inputs): their botanical names take natural_tree_info's slots (Australia's
genera too, au_genus_slot), their measured height / trunk girth / crown spread are kept, the canopy's tops within a
tree's crown are that tree (natural_trees' keep_tops: a guessed tree replaced one for one), and an OSM tree within
DEDUPE_M of one is the same tree (OSM's wins: mapped first, councils fill).

Switch: BNE_STREET_TREES (on by default; off: no council trees, no requests). The licence and the attribution each
source asks for are in its Source (CREDITS.md lists them all).
"""
import json
import logging
import math
import os
import threading
from collections import OrderedDict
from typing import NamedTuple, Optional
from urllib.parse import quote

import numpy as np

log = logging.getLogger("streettrees")

VERSION = 2                 # (the sources or their parsing changed: every covered cell's vegetation built again)
ON = os.environ.get("BNE_STREET_TREES", "on").strip().lower() in ("on", "1", "true", "yes")
DEDUPE_M = 4.0              # a council tree this near a mapped (OSM) tree, or an earlier source's, is that tree
PAGE = 2000                 # ArcGIS records a request (its servers' usual maxRecordCount)
MAX_BYTES = 64 << 20        # a whole-file source's size cap
MEM_CELLS = 256             # cells kept in memory


class Source(NamedTuple):
    """One council inventory. kind: "arcgis" (url: a FeatureServer layer), "ods" (url: an Opendatasoft dataset's
    /api/explore/v2.1/catalog/datasets/<id>, geo: its geo_point field), "socrata" (url: .../resource/<id>, geo: its
    point column), "file" (url: a whole CSV / GeoJSON). box: (south, north, west, east). Field names: None reads the
    usual names (_FIELD_GUESS); sci: the botanical name (or genus + species when split); height m, dbh cm, crown m."""
    name: str
    title: str
    kind: str
    url: str
    box: tuple
    licence: str
    attribution: str
    geo: str = ""
    sci: Optional[str] = None
    genus: Optional[str] = None
    species: Optional[str] = None
    height: Optional[str] = None
    dbh: Optional[str] = None
    crown: Optional[str] = None
    dbh_scale: float = 1.0          # (the dbh field's unit to cm: 100 when it is in metres)


# (endpoints checked by tools/probe_street_trees.py; a source that stops answering is logged once a session and its
# cells are built without it, not kept)
SOURCES = (
    Source("act", "ACT Government tree assets (Canberra)", "arcgis",
           "https://services1.arcgis.com/E5n4f1VY84i0xSjy/ArcGIS/rest/services/ACTGOV_Tree_Assets/FeatureServer/0",
           (-35.95, -35.10, 148.75, 149.42), "CC BY 4.0", "Trees: ACT Government, CC BY 4.0"),
    Source("melbourne", "City of Melbourne urban forest", "ods",
           "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/"
           "trees-with-species-and-dimensions-urban-forest",
           (-37.86, -37.77, 144.89, 145.01), "CC BY 4.0", "Trees: City of Melbourne, CC BY 4.0",
           geo="geolocation", sci="scientific_name", genus="genus", dbh="diameter_breast_height"),
    Source("sydney", "City of Sydney street and park trees", "arcgis",
           "https://services1.arcgis.com/cNVyNtjGVZybOQWZ/ArcGIS/rest/services/Trees/FeatureServer/0",
           (-33.93, -33.85, 151.17, 151.24), "CC BY 4.0", "Trees: City of Sydney, CC BY 4.0",
           dbh="DBH_in_cm", crown="TreeCanopyNS"),
    # (data.sa.gov.au's resource only redirects here; Geometry is a Web Mercator WKT point; the girth is a band)
    Source("adelaide", "City of Adelaide street trees", "file",
           "https://s3.ap-southeast-2.amazonaws.com/dmzweb.adelaidecitycouncil.com/OpenData/Street_Trees/"
           "Street_Trees.csv",
           (-34.96, -34.89, 138.56, 138.64), "CC BY", "Trees: City of Adelaide, CC BY",
           sci="Species Name (Inspection)", height="Height (Inspection)"),
    Source("perth", "City of Perth trees in the city", "arcgis",
           "https://services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services/PKS_AST_TREESMASTER_PV/FeatureServer/0",
           (-31.99, -31.94, 115.81, 115.89), "CC BY 4.0", "Trees: City of Perth, CC BY 4.0"),
    # (Brisbane City Council publishes no street tree points, only a species list: none here)
    Source("goldcoast", "City of Gold Coast urban forest", "arcgis",
           "https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Urban_Forest/FeatureServer/0",
           (-28.25, -27.69, 153.17, 153.56), "CC BY 3.0", "Trees: City of Gold Coast, CC BY 3.0",
           genus="GENUS", species="SPECIES", height="TREE_HEIGHT", dbh="DIAMETER_BREAST_HEIGHT",
           crown="CANOPY_SPREAD_NORTH_TO_SOUTH", dbh_scale=100.0),
)

# the usual names, lower case, first found wins
_FIELD_GUESS = {
    "sci": ("scientific_name", "scientificname", "botanical_name", "botanicalname", "botanical", "species_name",
            "speciesname", "botanic_name", "tree_species", "taxon", "sci_name", "species", "latin_name"),
    "genus": ("genus",),
    "species": ("species_epithet", "spp", "species"),
    "height": ("height", "tree_height", "treeheight", "height_m", "heightm", "ht"),
    "dbh": ("dbh", "diameter_breast_height", "dbh_cm", "trunk_diameter", "diameter"),
    "crown": ("canopy", "canopy_width", "canopywidth", "crown", "crown_width", "spread", "canopy_spread", "canopy_m"),
    "lat": ("latitude", "lat", "y", "point_y"),
    "lon": ("longitude", "long", "lon", "lng", "x", "point_x"),
}
_JUNK = {"", "unknown", "vacant", "vacant site", "stump", "dead", "not specified", "n/a", "na", "none", "null",
         "unidentified", "various", "mixed", "-"}

_lock = threading.Lock()
_mem = OrderedDict()            # (source, x, y) -> arrays
_whole = {}                     # source name -> whole-file arrays
_down = set()                   # sources that failed this session (asked again next session)


def covers(lat, lon):
    """Whether a source's box holds (lat, lon) (a cell's middle; natural.at's flag)."""
    if not ON:
        return False
    return any(s.box[0] <= lat <= s.box[1] and s.box[2] <= lon <= s.box[3] for s in SOURCES)


def sources_over(lon0, lat0, lon1, lat1):
    return [s for s in SOURCES if not (s.box[1] < lat0 or s.box[0] > lat1 or s.box[3] < lon0 or s.box[2] > lon1)]


# --- the names and numbers -------------------------------------------------------------------------------------------
def _num(v):
    """The first number in v (a float, a string "12", "12.5 m", "6-10" (its mean)), nan when none."""
    if v is None:
        return math.nan
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else math.nan
    s = str(v).strip().lower().replace(",", ".")
    out, cur = [], ""
    for ch in s:
        if ch.isdigit() or (ch == "." and "." not in cur):         # (".3": Gold Coast's girth in metres)
            cur += ch
        else:
            if cur:
                out.append(cur)
            cur = ""
            if len(out) == 2:
                break
    if cur and len(out) < 2:
        out.append(cur)
    out = [t for t in out if t.strip(".")]
    try:
        vals = [float(t) for t in out]
    except ValueError:
        return math.nan
    if not vals:
        return math.nan
    return sum(vals[:2]) / len(vals[:2]) if "-" in s or " to " in s else vals[0]


def botanical(sci, genus="", species=""):
    """A clean botanical name, "Genus epithet" (cultivars, quotes, 'x' and 'sp.' dropped), "" when none."""
    name = str(sci or "").strip()
    if not name or name.lower() in _JUNK:
        g, sp = str(genus or "").strip(), str(species or "").strip()
        if not g or g.lower() in _JUNK:
            return ""
        if sp.lower().startswith(g.lower()):
            sp = sp[len(g):]
        name = f"{g} {sp}".strip()
    if " " in name and "'" not in name and '"' not in name and name == name.title():
        name = name[:1] + name[1:].lower()      # ("Platanus X Acerifolia": all capitals, not a cultivar after it)
    words = []
    for w in name.replace("'", " ' ").replace('"', " ' ").replace("(", " ' ").split():
        if w == "'" or w[:1].isupper() and words:       # (a cultivar or a common name after it)
            break
        lw = w.lower().strip(".,;")
        if lw in ("x", "×"):
            continue
        if lw in ("sp", "spp", "species", "var", "subsp", "cv", "hybrid"):
            break
        words.append(lw)
        if len(words) == 2:
            break
    if not words or not words[0].isalpha() or words[0] in _JUNK:
        return ""
    return " ".join([words[0].capitalize()] + words[1:])


def tree_tags(sci, height=math.nan, dbh_cm=math.nan, crown_m=math.nan):
    """natural_tree_info's tags (an OSM natural=tree's JSON) of one council tree."""
    t = {"natural": "tree"}
    if sci:
        t["species"] = sci
    if 1.0 <= height <= 80.0:
        t["height"] = f"{height:.1f}"
    if 3.0 <= dbh_cm <= 400.0:
        t["circumference"] = f"{math.pi * dbh_cm / 100.0:.2f}"
    if 0.5 <= crown_m <= 40.0:
        t["diameter_crown"] = f"{crown_m:.1f}"
    return json.dumps(t, separators=(",", ":"))


def _pick(props, src, key):
    """The value of src's field key (its own name, else the usual names: _FIELD_GUESS)."""
    name = getattr(src, key, None) if key in Source._fields else None
    if name:
        return props.get(name)
    low = {str(k).lower(): k for k in props}
    for cand in _FIELD_GUESS[key]:
        if cand in low:
            return props[low[cand]]
    return None


def _rows(src, records):
    """(lon, lat, props) records -> the cache's arrays: lon, lat (f64), name (U), height, dbh, crown (f32)."""
    lon, lat, name, h, d, c = [], [], [], [], [], []
    for x, y, p in records:
        if not (math.isfinite(x) and math.isfinite(y)) or not (-45.0 < y < -9.0 and 112.0 < x < 155.0):
            continue
        split = src is not None and src.genus and not src.sci      # (genus + species only: no guessed "species")
        sci = botanical(None if split else _pick(p, src, "sci"), _pick(p, src, "genus"), _pick(p, src, "species"))
        lon.append(x)
        lat.append(y)
        name.append(sci)
        h.append(_num(_pick(p, src, "height")))
        d.append(_num(_pick(p, src, "dbh")) * (src.dbh_scale if src is not None else 1.0))
        c.append(_num(_pick(p, src, "crown")))
    return {"lon": np.asarray(lon, np.float64), "lat": np.asarray(lat, np.float64),
            "name": np.asarray(name, dtype="U48"), "height": np.asarray(h, np.float32),
            "dbh": np.asarray(d, np.float32), "crown": np.asarray(c, np.float32)}


def _empty():
    return _rows(None, [])


def _geojson_records(doc):
    out = []
    for f in doc.get("features") or ():
        g = f.get("geometry") or {}
        co = g.get("coordinates")
        if g.get("type") == "MultiPoint" and co:
            co = co[0]
        if not co or len(co) < 2:
            continue
        try:
            out.append((float(co[0]), float(co[1]), f.get("properties") or {}))
        except (TypeError, ValueError):
            continue
    return out


def _csv_records(text, src):
    import csv
    import io
    out = []
    for p in csv.DictReader(io.StringIO(text)):
        x, y = _num(_pick(p, src, "lon")), _num(_pick(p, src, "lat"))
        if math.isnan(x) or math.isnan(y):
            wkt = next((v for v in p.values() if v and str(v).lstrip().upper().startswith("POINT")), None)
            if wkt:
                try:
                    a, b = (float(t.strip("()")) for t in wkt.split("(", 1)[-1].split()[:2])
                except ValueError:
                    a = b = math.nan
                if abs(a) > 180.0 or abs(b) > 90.0:         # (Web Mercator metres)
                    a = math.degrees(a / 6378137.0)
                    b = math.degrees(2.0 * math.atan(math.exp(b / 6378137.0)) - math.pi / 2.0)
                x, y = a, b
        if math.isnan(x) or math.isnan(y):
            pt = next((v for k, v in p.items() if k and "geo" in k.lower() and v and "," in v), None)
            if pt:
                a, b = (_num(t) for t in pt.split(",")[:2])
                y, x = (a, b) if a < 0 else (b, a)
        out.append((x, y, p))
    return out


# --- the requests ----------------------------------------------------------------------------------------------------
def cell_box(x, y, z):
    """(lon0, lat0, lon1, lat1) of tile (z, x, y)."""
    n = 2 ** z
    lat = lambda r: math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * r / n))))   # noqa: E731
    return x / n * 360.0 - 180.0, lat(y + 1), (x + 1) / n * 360.0 - 180.0, lat(y)


def query_urls(src, box, offset=0):
    """The request for src's trees in box (lon0, lat0, lon1, lat1)."""
    w, s, e, n = box
    if src.kind == "arcgis":
        return (f"{src.url}/query?where=1%3D1&geometry={w:.6f},{s:.6f},{e:.6f},{n:.6f}"
                f"&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=*"
                f"&returnGeometry=true&outSR=4326&f=geojson&resultOffset={offset}&resultRecordCount={PAGE}")
    if src.kind == "ods":
        where = quote(f"in_bbox({src.geo},{s:.6f},{w:.6f},{n:.6f},{e:.6f})")
        return f"{src.url}/exports/geojson?where={where}"
    if src.kind == "socrata":
        where = quote(f"within_box({src.geo},{n:.6f},{w:.6f},{s:.6f},{e:.6f})")
        return f"{src.url}.geojson?$where={where}&$limit=50000"
    return src.url


def _get(net, url, max_bytes=None):
    return net.get(url, kind="demand", max_bytes=max_bytes).body


def fetch_box(src, box, net):
    """src's trees in box, fetched (the cache's arrays). Raises on a failed request."""
    if src.kind == "arcgis":
        recs, off = [], 0
        while True:
            doc = json.loads(_get(net, query_urls(src, box, off)).decode("utf-8"))
            if "error" in doc:
                raise RuntimeError(f"{src.name}: {doc['error']}")
            got = _geojson_records(doc)
            recs += got
            more = doc.get("exceededTransferLimit") or (doc.get("properties") or {}).get("exceededTransferLimit")
            if not got or not more:
                break
            off += len(got)
        return _rows(src, recs)
    if src.kind in ("ods", "socrata"):
        return _rows(src, _geojson_records(json.loads(_get(net, query_urls(src, box)).decode("utf-8"))))
    body = _get(net, src.url, MAX_BYTES)
    if body.lstrip()[:1] == b"{":
        return _rows(src, _geojson_records(json.loads(body.decode("utf-8"))))
    return _rows(src, _csv_records(body.decode("utf-8-sig", errors="replace"), src))


def _clip(a, box):
    w, s, e, n = box
    m = (a["lon"] >= w) & (a["lon"] < e) & (a["lat"] > s) & (a["lat"] <= n)
    return {k: v[m] for k, v in a.items()}


def _load_npz(p):
    try:
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    except Exception as e:      # (damaged: fetched again)
        log.debug("streettrees: %s: %s", p, e)
        return None


def _save_npz(p, a):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **a)
    os.replace(tmp, p)


def _source_cell(src, x, y, z, cache_dir, net):
    key = (src.name, x, y)
    with _lock:
        if key in _mem:
            _mem.move_to_end(key)
            return _mem[key]
    box = cell_box(x, y, z)
    root = os.path.join(cache_dir, "streettrees", f"v{VERSION}", src.name) if cache_dir else None
    a = None
    if src.kind == "file":
        with _lock:
            whole = _whole.get(src.name)
        if whole is None:
            p = os.path.join(root, "whole.npz") if root else None
            whole = _load_npz(p) if p and os.path.exists(p) else None
            if whole is None:
                whole = fetch_box(src, None, net)
                if p:
                    _save_npz(p, whole)
            with _lock:
                _whole[src.name] = whole
        a = _clip(whole, box)
    else:
        p = os.path.join(root, str(x), f"{y}.npz") if root else None
        if p and os.path.exists(p):
            a = _load_npz(p)
        if a is None:
            a = _clip(fetch_box(src, box, net), box)
            if p:
                _save_npz(p, a)
    with _lock:
        _mem[key] = a
        while len(_mem) > MEM_CELLS:
            _mem.popitem(last=False)
    return a


def cell_trees(x, y, z, cache_dir, net):
    """The council trees in cell (z, x, y): (lon, lat, tags) with tags natural_tree_info's JSON, earlier sources
    first; complete=False when a source could not answer (the cell then serves the session but is not kept)."""
    if not ON:
        return np.zeros(0), np.zeros(0), [], True
    box = cell_box(x, y, z)
    srcs = sources_over(*box)
    lon, lat, tags, complete = [], [], [], True
    for src in srcs:
        if src.name in _down:
            complete = False
            continue
        try:
            a = _source_cell(src, x, y, z, cache_dir, net)
        except Exception as e:          # (offline, moved, refused: this session goes on without it)
            log.warning("street trees: %s did not answer (%s: %s); its cells are built without it this session",
                        src.name, type(e).__name__, e)
            _down.add(src.name)
            complete = False
            continue
        lon.append(a["lon"])
        lat.append(a["lat"])
        tags += [tree_tags(str(nm), float(h), float(d), float(c))
                 for nm, h, d, c in zip(a["name"], a["height"], a["dbh"], a["crown"])]
    if not lon:
        return np.zeros(0), np.zeros(0), [], complete
    return np.concatenate(lon), np.concatenate(lat), tags, complete


def dedupe(have_xy, new_xy, radius):
    """The rows of new_xy (n, 2) farther than radius from every point of have_xy and from every earlier kept row of
    new_xy (the same units): a grid of radius-sized buckets, 3 x 3 looked at."""
    keep = np.zeros(len(new_xy), bool)
    if not len(new_xy):
        return keep
    r2 = radius * radius
    buckets = {}

    def add(px, py):
        buckets.setdefault((math.floor(px / radius), math.floor(py / radius)), []).append((px, py))

    for px, py in np.asarray(have_xy, np.float64).reshape(-1, 2):
        add(float(px), float(py))
    for i, (px, py) in enumerate(np.asarray(new_xy, np.float64)):
        px, py = float(px), float(py)
        bx, by = math.floor(px / radius), math.floor(py / radius)
        hit = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for qx, qy in buckets.get((bx + dx, by + dy), ()):
                    if (qx - px) ** 2 + (qy - py) ** 2 < r2:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if not hit:
            keep[i] = True
            add(px, py)
    return keep


def credit_id(lat, lon):
    """The data credits' id of the source covering (lat, lon) (credits.py's FEATURES), "" none."""
    if not ON:
        return ""
    for s in SOURCES:
        if s.box[0] <= lat <= s.box[1] and s.box[2] <= lon <= s.box[3]:
            return f"veg:council-{s.name}"
    return ""


def credits():
    """[(title, licence, attribution)] of every source (the overlay, CREDITS.md)."""
    return [(s.title, s.licence, s.attribution) for s in SOURCES]
