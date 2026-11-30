"""Runways graded into the ground (docs/research/2026-10-11-airports.md §6; ROADMAP quick win 4).

    ag = AirportGrader(db, dem)                 # db: airports.AirportDB, dem: dem.Dem
    z = ag.apply(lat, lon, z_dem)               # the DEM with the runways near (lat, lon) graded in
    src = ag.wrap(dem)                          # a dem.Dem-like sampler: sample(lat, lon, zoom) graded

The groups of runways (AirportDB.groups_in_cell) touching the map-data cells of the points' box are
planned once (runwaygeom.plan_group) and cached by their runway ids and the data snapshot. A plan's
profile samples the DEM at PLAN_ZOOM_M pixels (dem.zoom_for at the group's first runway), whichever block,
tile or process asks first, so every process grades a runway the same way and the physics block and the
mesh tiles meet. Points away from every plan's box keep the DEM bit for bit (runwaygeom.apply).
"""
import logging
import threading

import numpy as np
import dnp

import airportsmooth
import dem as demmod
import geodesy
import geotiles
import mapcells
import revisit
import runwaygeom
import runwaymarks

log = logging.getLogger("earthd.airportgrade")

PLAN_ZOOM_M = 2.0           # m: target raw DEM resolution for the plane
RUNWAY_LEVEL_VERSION = 1
MAX_CELLS = 64              # a box spanning more map-data cells (a far tile) asks only its corners' cells
# Markings as road-tile chunks (roads.build_tile's format; the road mesh draws them like the lane lines)
MARK_PIECE_M = 50.0         # strokes cut into pieces this long, each in the tile of its midpoint
MARK_NODE_M = 10.0          # ... with a node this often (they follow the graded ground)
RUNWAY_PAD_SHOULDER_M = 1.5    # m of paved shoulder painted each side of a runway (runway_pads)
MARK_LOOK = {"white": {"m": "line_runway_white", "tl": 6.4, "p": 2},      # mod: levels/beamng_earth/art/runway
             "yellow": {"m": "line_runway_yellow", "tl": 6.4, "p": 2},
             "black": {"m": "line_runway_black", "tl": 6.4, "p": 2},      # (the stand marks' borders and lettering, taxiwaymarks)
             "text": {"m": "line_runway_text", "tl": 6.4, "p": 2},
             "box": {"m": "line_runway_box", "tl": 6.4, "p": 2},          # (opaque yellow: the stands' number and label boxes)        # (black too, drawn after the yellow: the taxiways' name boxes, over their centreline)
             # (the lettering: the font sheet's opacity over a solid colour, drawn last: tools/make_font_atlas.py, standmarks.text_quads)
             "font_black": {"m": "line_runway_font_black", "tl": 6.4, "p": 2},
             "font_yellow": {"m": "line_runway_font_yellow", "tl": 6.4, "p": 2},
             "font_white": {"m": "line_runway_font_white", "tl": 6.4, "p": 2},
             "red": {"m": "line_runway_red", "tl": 6.4, "p": 2}}          # (the equipment restraint lines and the bridges' hatching)


class AirportGrader:
    def __init__(self, db, dem):
        self.db, self.dem = db, dem
        self._plans = {}                # frozenset of runway ids -> [Plan]
        self._surfaces = {}             # frozenset of runway ids -> airportsmooth.Surface
        self._group_locks = {}          # frozenset of runway ids -> the lock its planning holds
        self._mark_cache = {}           # runway id -> its markings in lat/lon (_marks)
        self._pad_cache = {}            # runway id -> its rectangle in lat/lon (runway_pads)
        self._lock = threading.Lock()
        self.stats = {"plans": 0, "graded_calls": 0}

    def _groups(self, lat, lon):
        la0, la1 = float(np.min(lat)), float(np.max(lat))
        lo0, lo1 = float(np.min(lon)), float(np.max(lon))
        try:
            keys = mapcells.cells_for_bbox(la0, lo0, la1, lo1, max_cells=MAX_CELLS)
        except ValueError:          # a very large box: its corners' and centre's cells (within the map cells' rows)
            if la0 > mapcells.MAX_LAT or la1 < -mapcells.MAX_LAT:
                return []
            m = mapcells.MAX_LAT - 1e-9
            la0, la1 = max(la0, -m), min(la1, m)
            keys = list(dict.fromkeys(mapcells.cell_of(a, o) for a, o in
                                      ((la0, lo0), (la0, lo1), (la1, lo0), (la1, lo1), ((la0 + la1) / 2, (lo0 + lo1) / 2))))
        out = {}
        for k in keys:
            for g in self.db.groups_in_cell(k):
                out.setdefault(frozenset(r.id for r in g), g)
        return [land for k in sorted(out, key=min) if (land := [r for r in out[k] if r.ground_model is not None])]

    def plans_for(self, group):
        return self._group_plan(group)[0]

    def _group_plan(self, group):
        key = frozenset(r.id for r in group)
        with self._lock:
            p = self._plans.get(key)
            if p is not None:
                return p, self._surfaces[key]
            lock = self._group_locks.setdefault(key, threading.Lock())
        with lock:                      # one thread plans a group; the others wait for it
            with self._lock:
                p = self._plans.get(key)
            if p is not None:
                return p, self._surfaces[key]
            return self._plan(key, group)

    def _plan(self, key, group):
        rw = min(group, key=runwaygeom.order_key)
        geom = runwaygeom.geometry(rw)
        frame = geom.frame
        zoom = demmod.zoom_for(geom.lat_c, PLAN_ZOOM_M)
        raw = lambda la, lo: self.dem.sample(la, lo, zoom)
        with revisit.scope() as build:
            lat, lon = geom.latlon(np.linspace(0.1, 0.9, 33) * geom.length, 0.0)
            z = np.asarray(raw(lat, lon), np.float64)
            good = np.isfinite(z)
            if good.any():
                up = float(np.median(frame.geodetic_to_enu(lat[good], lon[good], z[good])[2]))
            else:
                up = self._fallback_up(rw, frame)
            level = runwaygeom.LevelPlane(frame, up)
            surf = airportsmooth.Surface(group, raw)
            p = runwaygeom.plan_group(group, lambda la, lo: surf.apply(la, lo, raw(la, lo)), level=level)
        if build.complete:
            with self._lock:
                self._surfaces[key] = surf
                self._plans[key] = p
                self.stats["plans"] += 1
            log.info("airports: planned %s (%d runway(s))", ", ".join(sorted({r.airport_ident for r in group})), len(group))
        return p, surf

    @staticmethod
    def _fallback_up(rw, frame):
        for source in ("data", "airport"):
            ends = [e for e in (rw.le, rw.he)
                    if e.elev_source == source and e.elev_m is not None and np.isfinite(e.elev_m)]
            if ends:
                if source == "airport":
                    return float(ends[0].elev_m)
                return float(np.median([frame.geodetic_to_enu(e.lat, e.lon, e.elev_m)[2] for e in ends]))
        return 0.0

    def apply(self, lat, lon, z):
        """z (the DEM at lat, lon) with the runways near graded in; z itself when there are none."""
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        if lat.size == 0:
            return z
        groups = self._groups(lat, lon)
        if not groups:
            return z
        plans = []
        self.stats["graded_calls"] += 1
        for g in groups:            # (the ground round each airport smoothed first: airportsmooth)
            p, surf = self._group_plan(g)
            z = surf.apply(lat, lon, z)
            plans.extend(p)
        return runwaygeom.apply(plans, lat, lon, z)[0]

    def protect(self, lat, lon, z):
        return self._protect(lat, lon, z)

    def _protect(self, lat, lon, z, frame=None):
        """Protect the runway pavement after all other terrain shaping."""
        lat, lon = np.asarray(lat), np.asarray(lon)
        if not lat.size:
            return z
        groups = sorted(self._groups(lat, lon), key=lambda g: min(map(runwaygeom.order_key, g)))
        return runwaygeom.apply_level_core((p for g in groups for p in self.plans_for(g)), lat, lon, z, frame=frame)

    def protect_sampler(self, elev):
        """Finish a geodetic terrain sampler without changing its upstream shaping."""
        def sample(lat, lon):
            return self.protect(lat, lon, elev(lat, lon))
        return sample

    def protect_block_post(self, frame, post):
        """Compose the provisional height grid's post hook after its L0 road pass."""
        def finish(u, keep):
            if post is not None:
                u = post(u, keep)
            return self._protect(keep["lat"], keep["lon"], u, frame)
        return finish

    def _level_geoms(self, lat, lon):
        return (runwaygeom.geometry(r) for group in self._groups(lat, lon) for r in group)

    def intersects_level(self, lat, lon):
        """Whether the sampled bounds can touch the protected runway pavement."""
        la0, lo0, la1, lo1 = np.min(lat), np.min(lon), np.max(lat), np.max(lon)
        for geom in self._level_geoms(lat, lon):
            a, b, c, d = runwaygeom.level_bounds(geom)
            if a <= la1 and c >= la0 and b <= lo1 and d >= lo0:
                return True
        return False

    def without_level_holes(self, lat, lon, holes, square):
        """Suppress terrain holes whose lattice squares can intersect the padded runway."""
        if holes is None or not holes.any():
            return holes
        ids = np.flatnonzero(holes)
        la, lo = np.asarray(lat).flat[ids], np.asarray(lon).flat[ids]
        for geom in self._level_geoms(la, lo):
            # The terrain index can be at a corner of the removed square.
            covered = runwaygeom.level_pad_dist(geom, la, lo) <= np.sqrt(2.0) * square
            holes.flat[ids[covered]] = False
        return holes

    def cache_key(self):
        return str(getattr(self.db, "snapshot", "?")), RUNWAY_LEVEL_VERSION

    def tile_chunks(self, frame, tx, ty, elev, tile_bbox):
        """The runway markings (runwaymarks) inside road tile (tx, ty) of `frame`, as road chunks
        ({"m", "w", "tl", "p", "n": [[x, y, z], ...]}): every stroke near a runway touching the tile's
        map-data cells, cut into MARK_PIECE_M pieces, each in the tile of its midpoint; z from elev (the
        graded ground) at nodes MARK_NODE_M apart. tile_bbox(tx, ty) -> (x0, y0, x1, y1)."""
        box = tile_bbox(tx, ty)
        x0, y0, x1, y1 = box
        la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), np.zeros(4))
        pieces = []
        for g in self._groups(la, lo):
            for rw in g:
                strokes = self._marks(rw)
                if not strokes:
                    continue
                pts = np.array([[a, b, c, d] for a, b, c, d, *_ in strokes])
                ex, ny, _ = frame.geodetic_to_enu(pts[:, [0, 2]].ravel(), pts[:, [1, 3]].ravel(), np.zeros(2 * len(pts)))
                ex, ny = np.asarray(ex).reshape(-1, 2), np.asarray(ny).reshape(-1, 2)
                for (sx0, sx1), (sy0, sy1), st in zip(ex, ny, strokes):
                    L = float(dnp.hypot(sx1 - sx0, sy1 - sy0))
                    n = max(1, int(np.ceil(L / MARK_PIECE_M)))
                    for i in range(n):
                        a, b = i / n, (i + 1) / n
                        mx, my = sx0 + (sx1 - sx0) * (a + b) / 2, sy0 + (sy1 - sy0) * (a + b) / 2
                        if not geotiles.box_owns(box, mx, my):
                            continue
                        k = max(1, int(np.ceil(L * (b - a) / MARK_NODE_M)))
                        f = np.linspace(a, b, k + 1)
                        pieces.append((sx0 + (sx1 - sx0) * f, sy0 + (sy1 - sy0) * f, st))
        if not pieces:
            return []
        # one elevation call for every node (the road grader's cost is per call, roads.build_tile)
        xs = np.concatenate([p[0] for p in pieces])
        ys = np.concatenate([p[1] for p in pieces])
        nla, nlo, _ = frame.enu_to_geodetic(xs, ys, np.zeros_like(xs))
        _, _, zs = frame.geodetic_to_enu(nla, nlo, np.asarray(elev(nla, nlo), np.float64))
        out, i = [], 0
        for px, py, st in pieces:
            m = len(px)
            look = MARK_LOOK.get(st[6], MARK_LOOK["white"])
            out.append({"m": look["m"], "w": round(float(st[4]), 2), "tl": look["tl"], "p": look["p"],
                        "n": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)]
                              for x, y, z in zip(px, py, zs[i:i + m])]})
            i += m
        return out

    def runways_in_box(self, lat0, lon0, lat1, lon1):
        """[(le lat, le lon, he lat, he lon, width m)] of the open runways whose map-data cells the box touches (runwaysnap.set_provider:
        the mapped runway lines and the taxiways' ends are laid onto these)."""
        out = []
        for g in self._groups(np.array([lat0, lat1]), np.array([lon0, lon1])):
            for rw in g:
                if not rw.closed and rw.surface != "water":
                    out.append((rw.le.lat, rw.le.lon, rw.he.lat, rw.he.lon, rw.width_m))
        return out

    def runway_pads(self, lat, lon):
        """[(lat (4,), lon (4,))]: the paved, open runways near the points (their map-data cells) as rectangles end to
        end and RUNWAY_PAD_SHOULDER_M wider each side than the runway, painted in like the gas stations' forecourts
        (surface.Surface.extra_pads: the ground's asphalt layer and the photo). Only the markings were drawn: where
        the photo is soft or pale the runway looked unpaved (Tallinn, GitHub #337)."""
        out = []
        for g in self._groups(lat, lon):
            for rw in g:
                if not rw.paved or rw.closed or rw.surface == "water":
                    continue
                with self._lock:
                    pad = self._pad_cache.get(rw.id)
                if pad is None:
                    geo = runwaygeom.geometry(rw)
                    f = geodesy.EnuFrame(geo.lat_c, geo.lon_c, 0.0)
                    hl, hw = geo.length / 2, geo.width / 2 + RUNWAY_PAD_SHOULDER_M
                    ue, un = geo.ue, geo.un
                    e = np.array([-hl * ue - hw * -un, hl * ue - hw * -un, hl * ue + hw * -un, -hl * ue + hw * -un])
                    n = np.array([-hl * un - hw * ue, hl * un - hw * ue, hl * un + hw * ue, -hl * un + hw * ue])
                    la, lo, _ = f.enu_to_geodetic(e, n, np.zeros(4))
                    pad = (np.asarray(la, np.float64), np.asarray(lo, np.float64))
                    with self._lock:
                        self._pad_cache[rw.id] = pad
                out.append(pad)
        return out

    def _marks(self, rw):
        """runwaymarks.to_world of a runway, cached: [(lat0, lon0, lat1, lon1, width, kind, color)]."""
        with self._lock:
            m = self._mark_cache.get(rw.id)
        if m is None:
            m = runwaymarks.to_world(runwaygeom.geometry(rw), runwaymarks.markings(rw).strokes)
            with self._lock:
                self._mark_cache[rw.id] = m
        return m

    def wrap(self, dem, *, core_only=False):
        return GradedRunwayDem(dem, self.protect if core_only else self.apply)


class GradedRunwayDem:
    """A dem.Dem-like sampler with the runways graded in (for farfield.build_tile, grading.GradedDem)."""

    def __init__(self, dem, apply):
        self.dem, self.apply = dem, apply

    def sample(self, lat, lon, zoom, progress=None):
        z = self.dem.sample(lat, lon, zoom, progress) if progress is not None else self.dem.sample(lat, lon, zoom)
        return self.apply(lat, lon, z)

    def __getattr__(self, name):        # everything else (zoom limits, stats...) is the DEM's
        return getattr(self.dem, name)
