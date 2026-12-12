"""Hybrid road geometry: road surfaces and double edges for vehicular classes, single centerlines for paths.

Runs off the interface thread (``HybridBuilder.build``): it uses ``qgis.core`` geometry, CRS and raster-provider
classes only, never the project, layers' renderers or widgets.

Pipeline
--------
1. The centerlines are taken into a metric working CRS (the raster's own when it is projected in metres, else the
   local UTM zone; imagery is reprojected on the fly with ``QgsRasterProjector``).
2. Double-edge classes: the working extent is cut into chunks (``CHUNK_PX`` square at the analysis resolution, plus a
   margin as wide as the widest road searched) so any image size is handled one block at a time.  Each centerline
   piece inside a chunk is measured with ``road_edges.measure`` against that chunk's pixels; each side becomes a
   half-strip polygon (centerline to measured edge).  Pieces overlap at chunk seams, so the union is seamless.
3. All half-strips are unioned: road surfaces merge at junctions, overlapping and internal lines vanish.  A small
   morphological closing rounds junction corners; holes smaller than ``min_hole_m2`` (cars, shadows) are filled and
   larger ones (medians, traffic islands) stay.  Divided carriageways stay apart wherever the imagery shows the median.
4. ``Road_Boundaries`` are the rings of that surface, split where the nearest centerline or its side changes, so each
   piece carries the road it bounds (``road_id``, ``class``), its ``side`` (left/right of the line's direction),
   ``ring`` (outer, or inner for medians/islands) and ``method`` (detected from the imagery, or estimated where the
   class fallback width had to be used).
5. Single-line classes: duplicates are dropped, lines are noded and merged at their connections, and short dangling
   branches are removed.  Curvature is untouched.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from qgis.core import (Qgis, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsCoordinateTransformContext,
                       QgsFeature, QgsGeometry, QgsPointXY, QgsRasterLayer, QgsRasterProjector, QgsRectangle,
                       QgsSpatialIndex, QgsUnitTypes)

from . import hybrid_config as hc
from . import road_edges
from .types import TaskCancelled

CHUNK_PX = 1024
MIN_GSD_M = 0.15
DEFAULT_GSD_M = 0.5
MIN_RUN_M = 3.0
STRAIGHT_TOL_M = 0.3   # the fitted road middle may stray this far from the straight segments that replace it

_DTYPES = {
    Qgis.DataType.Byte: np.uint8, Qgis.DataType.UInt16: np.uint16, Qgis.DataType.Int16: np.int16,
    Qgis.DataType.UInt32: np.uint32, Qgis.DataType.Int32: np.int32, Qgis.DataType.Float32: np.float32,
    Qgis.DataType.Float64: np.float64, Qgis.DataType.ARGB32: np.uint32,
    Qgis.DataType.ARGB32_Premultiplied: np.uint32,
}
if hasattr(Qgis.DataType, "Int8"):
    _DTYPES[Qgis.DataType.Int8] = np.int8


@dataclass
class InputLine:
    line_id: int
    class_id: int
    class_name: str
    geom: QgsGeometry
    length_m: float = 0.0


@dataclass
class OutFeature:
    geom: QgsGeometry
    attrs: Dict[str, Any]


@dataclass
class HybridResult:
    layers: Dict[str, List[OutFeature]] = field(default_factory=dict)
    crs_wkt: str = ""
    stats: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def working_crs(crs: QgsCoordinateReferenceSystem, centre_lonlat: Tuple[float, float]) -> QgsCoordinateReferenceSystem:
    """``crs`` itself when it is projected in metres (and not Web Mercator, whose metres are not ground metres), else
    the UTM zone of ``centre_lonlat``."""
    if (crs.isValid() and not crs.isGeographic() and crs.mapUnits() == QgsUnitTypes.DistanceUnit.DistanceMeters
            and crs.authid() not in ("EPSG:3857", "EPSG:900913")):
        return crs
    lon, lat = centre_lonlat
    zone = int(min(60, max(1, math.floor((lon + 180.0) / 6.0) + 1)))
    return QgsCoordinateReferenceSystem(f"EPSG:{(32600 if lat >= 0 else 32700) + zone}")


class ImageReader:
    """Reads imagery blocks in the working CRS from a raster layer's provider (cloned, so it can be used off the main
    thread; file, WMS, WMTS and XYZ sources alike)."""

    def __init__(self, layer: QgsRasterLayer, work_crs, context: QgsCoordinateTransformContext):
        self.provider = layer.dataProvider().clone()
        self.src_crs = layer.crs()
        self.input = self.provider
        self.projector = None
        if self.src_crs.isValid() and self.src_crs != work_crs:
            self.projector = QgsRasterProjector()
            self.projector.setInput(self.provider)
            self.projector.setCrs(self.src_crs, work_crs, context)
            self.input = self.projector
        self.bands = self._bands()
        tr = QgsCoordinateTransform(self.src_crs, work_crs, context)
        try:
            ext = tr.transformBoundingBox(layer.extent())
        except Exception:
            ext = layer.extent()
        self.extent = ext
        w = layer.width() if self.provider.capabilities() & Qgis.RasterInterfaceCapability.Size else 0
        self.native_gsd = (ext.width() / w) if w else 0.0

    def _bands(self) -> List[int]:
        n = self.provider.bandCount()
        if n >= 1 and self.provider.dataType(1) in (Qgis.DataType.ARGB32, Qgis.DataType.ARGB32_Premultiplied):
            return [1]
        return list(range(1, min(n, 3) + 1))

    def read(self, rect: QgsRectangle, w: int, h: int) -> Optional[np.ndarray]:
        planes = []
        for b in self.bands:
            block = self.input.block(b, rect, w, h)
            if block is None or not block.isValid():
                return None
            dt = block.dataType()
            dtype = _DTYPES.get(dt)
            raw = bytes(block.data())
            if dtype is None or len(raw) < w * h * np.dtype(dtype).itemsize:
                return None
            a = np.frombuffer(raw, dtype=dtype, count=w * h).reshape(h, w)
            if dt in (Qgis.DataType.ARGB32, Qgis.DataType.ARGB32_Premultiplied):
                alpha = (a >> 24) & 0xFF
                rgb = np.stack([(a >> 16) & 0xFF, (a >> 8) & 0xFF, a & 0xFF], axis=2).astype(np.float32)
                rgb[alpha == 0] = np.nan
                return rgb
            a = a.astype(np.float32)
            if block.hasNoDataValue():
                a[a == np.float32(block.noDataValue())] = np.nan
            planes.append(a)
        img = np.stack(planes, axis=2)
        img[np.all(img == 0, axis=2)] = np.nan  # black padding outside the image
        return img


def _poly(points: List[Tuple[float, float]]) -> QgsGeometry:
    ring = [QgsPointXY(x, y) for x, y in points]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    g = QgsGeometry.fromPolygonXY([ring])
    if not g.isGeosValid():
        g = g.makeValid()
    return g


def _parts(g: QgsGeometry, kind) -> List[QgsGeometry]:
    if g is None or g.isNull() or g.isEmpty():
        return []
    out = []
    for p in g.asGeometryCollection():
        if p.type() == kind and not p.isEmpty():
            out.append(p)
    return out


def _polygons(g: QgsGeometry) -> List[QgsGeometry]:
    return _parts(g, Qgis.GeometryType.Polygon)


def _lines(g: QgsGeometry) -> List[QgsGeometry]:
    return _parts(g, Qgis.GeometryType.Line)


def _union(geoms: List[QgsGeometry]) -> QgsGeometry:
    geoms = [g for g in geoms if g is not None and not g.isNull() and not g.isEmpty()]
    if not geoms:
        return QgsGeometry()
    u = QgsGeometry.unaryUnion(geoms)
    if u.isNull():  # a GEOS failure on some invalid input: retry with every piece made valid
        u = QgsGeometry.unaryUnion([g.makeValid() for g in geoms])
    return u


def _drop_small(g: QgsGeometry, min_hole: float, min_part: float) -> QgsGeometry:
    out = []
    for p in _polygons(g):
        rings = p.asPolygon()
        if not rings:
            continue
        keep = [rings[0]] + [r for r in rings[1:] if abs(QgsGeometry.fromPolygonXY([r]).area()) >= min_hole]
        q = QgsGeometry.fromPolygonXY(keep)
        if q.area() >= min_part:
            out.append(q)
    return QgsGeometry.collectGeometry(out) if out else QgsGeometry()


class HybridBuilder:
    def __init__(self, cfg: hc.HybridConfig, lines: List[InputLine], in_crs: QgsCoordinateReferenceSystem,
                 raster: Optional[QgsRasterLayer] = None, clip: Optional[QgsGeometry] = None,
                 context: Optional[QgsCoordinateTransformContext] = None, fallback_gsd_m: float = DEFAULT_GSD_M):
        """Main thread: everything the build needs is copied here (the raster's provider is cloned)."""
        self.cfg = cfg
        self.lines = lines
        self.in_crs = in_crs
        self.context = context or QgsCoordinateTransformContext()
        self.clip_in = QgsGeometry(clip) if clip is not None and not clip.isNull() else None
        ext = QgsRectangle()
        for ln in lines:
            ext.combineExtentWith(ln.geom.boundingBox())
        to_wgs = QgsCoordinateTransform(in_crs, QgsCoordinateReferenceSystem("EPSG:4326"), self.context)
        try:
            c = to_wgs.transform(ext.center()) if not ext.isEmpty() else QgsPointXY(0, 0)
        except Exception:
            c = QgsPointXY(0, 0)
        self.work_crs = working_crs(raster.crs() if raster is not None else in_crs, (c.x(), c.y()))
        self.to_work = QgsCoordinateTransform(in_crs, self.work_crs, self.context)
        self.to_out = QgsCoordinateTransform(self.work_crs, in_crs, self.context)
        self.reader = ImageReader(raster, self.work_crs, self.context) if raster is not None else None
        native = self.reader.native_gsd if self.reader else 0.0
        if cfg.analysis_gsd_m > 0:
            self.gsd = max(MIN_GSD_M, cfg.analysis_gsd_m)
        else:
            self.gsd = max(MIN_GSD_M, native or fallback_gsd_m or DEFAULT_GSD_M)
        self.progress: Callable[[float, str], None] = lambda f, m="": None
        self.cancelled: Callable[[], bool] = lambda: False

    # ----------------------------------------------------------------------------------------------------------- utils
    def _check(self) -> None:
        if self.cancelled():
            raise TaskCancelled()

    def _work(self, g: QgsGeometry) -> QgsGeometry:
        g = QgsGeometry(g)
        if self.to_work.sourceCrs() != self.to_work.destinationCrs():
            g.transform(self.to_work)
        return g

    def _out(self, g: QgsGeometry) -> QgsGeometry:
        g = QgsGeometry(g)
        if self.to_out.sourceCrs() != self.to_out.destinationCrs():
            g.transform(self.to_out)
        return g

    # ----------------------------------------------------------------------------------------------------------- build
    def build(self) -> HybridResult:
        t0 = time.time()
        cfg = self.cfg
        res = HybridResult(crs_wkt=self.in_crs.toWkt())
        self.clip = self._work(self.clip_in) if self.clip_in is not None else None
        work = []
        for ln in self.lines:
            role = cfg.role(ln.class_id)
            if role == hc.EXCLUDE and cfg.mode != hc.MODE_ORIGINAL:
                continue
            g = self._work(ln.geom)
            if g.isNull() or g.isEmpty():
                continue
            work.append((ln, g, role))
        if cfg.mode == hc.MODE_ORIGINAL:
            res.layers[hc.LAYER_ORIGINAL] = [
                OutFeature(QgsGeometry(ln.geom), {"line_id": ln.line_id, "class": ln.class_name, "class_id": ln.class_id,
                                                  "length_m": round(g.length(), 2)})
                for ln, g, role in work if cfg.role(ln.class_id) != hc.EXCLUDE]
            res.stats["original_lines"] = len(res.layers[hc.LAYER_ORIGINAL])
            return res
        roads = [(ln, g) for ln, g, role in work if role == hc.DOUBLE] if cfg.wants_roads() else []
        if roads and cfg.straight_edges:
            roads = [(ln, part) for ln, g in roads for part in _straighten(g, cfg.straighten_m)]
        paths = [(ln, g) for ln, g, role in work if role == hc.SINGLE] if cfg.wants_paths() else []
        boundaries: List[OutFeature] = []
        if roads:
            if self.reader is None:
                res.warnings.append("No imagery was chosen: every road edge is estimated from its class width.")
            elif self.gsd > 2.0:
                res.warnings.append(f"The imagery is coarse ({self.gsd:.1f} m per pixel): narrow road edges can't be "
                                    "seen and are estimated.")
            surface, detected, est, roads = self._road_surface(roads, res)
            self._check()
            self.progress(0.75, "Tracing road edges")
            surf_feats, boundaries = self._edges(surface, detected, est, roads)
            res.layers[hc.LAYER_SURFACE] = surf_feats
            res.layers[hc.LAYER_BOUNDARIES] = boundaries
        path_feats: List[OutFeature] = []
        if paths:
            self.progress(0.9, "Cleaning paths")
            path_feats = self._paths(paths)
            res.layers[hc.LAYER_PATHS] = path_feats
        if cfg.mode == hc.MODE_HYBRID:
            net = []
            for f in boundaries:
                a = f.attrs
                net.append(OutFeature(f.geom, {"role": "road_edge", "class": a["class"], "class_id": a["class_id"],
                                               "side": a["side"], "method": a["method"],
                                               "source_ids": str(a["road_id"]), "length_m": a["length_m"]}))
            for f in path_feats:
                a = f.attrs
                net.append(OutFeature(f.geom, {"role": "path_centerline", "class": a["class"],
                                               "class_id": a["class_id"], "side": "", "method": "model",
                                               "source_ids": a["source_ids"], "length_m": a["length_m"]}))
            for i, f in enumerate(net, 1):
                f.attrs = dict(feature_id=i, **f.attrs)
            res.layers[hc.LAYER_HYBRID] = net
        res.stats.update(road_lines=len(roads), path_lines=len(paths), analysis_gsd_m=round(self.gsd, 3),
                         working_crs=self.work_crs.authid(), runtime_s=round(time.time() - t0, 1))
        return res

    # -------------------------------------------------------------------------------------------------- road surfaces
    def _road_surface(self, roads, res: HybridResult):
        cfg, gsd = self.cfg, self.gsd
        det_parts: List[QgsGeometry] = []
        est_parts: List[QgsGeometry] = []
        ext = QgsRectangle()
        for _ln, g in roads:
            ext.combineExtentWith(g.boundingBox())
        max_hw_m = max(cfg.rules[ln.class_id].max_w for ln, _ in roads) / 2.0
        margin_px = int(math.ceil(max_hw_m / gsd)) + 8
        side = CHUNK_PX * gsd
        x0, y1 = ext.xMinimum() - gsd, ext.yMaximum() + gsd
        nx = max(1, int(math.ceil((ext.xMaximum() + gsd - x0) / side)))
        ny = max(1, int(math.ceil((y1 - (ext.yMinimum() - gsd)) / side)))
        index = QgsSpatialIndex()
        for i, (_ln, g) in enumerate(roads):
            f = QgsFeature(i)
            f.setGeometry(g)
            index.addFeature(f)
        step_m = max(1.0, 2.0 * gsd)
        total, done, measured, detected_samples = nx * ny, 0, 0, 0.0
        straight = cfg.straight_edges
        samples: Dict[int, List[np.ndarray]] = {}
        for r in range(ny):
            for c in range(nx):
                self._check()
                done += 1
                self.progress(0.05 + 0.65 * done / total, f"Measuring road edges ({done}/{total})")
                cx0, cy1 = x0 + c * side, y1 - r * side
                core = QgsRectangle(cx0, cy1 - side, cx0 + side, cy1)
                ids = index.intersects(core)
                if not ids:
                    continue
                ov = 2 * step_m
                piece_rect = QgsRectangle(core.xMinimum() - ov, core.yMinimum() - ov,
                                          core.xMaximum() + ov, core.yMaximum() + ov)
                read_rect = QgsRectangle(core.xMinimum() - margin_px * gsd, core.yMinimum() - margin_px * gsd,
                                         core.xMaximum() + margin_px * gsd, core.yMaximum() + margin_px * gsd)
                npx = CHUNK_PX + 2 * margin_px
                img = None
                if self.reader is not None and self.reader.extent.intersects(read_rect):
                    raw = self.reader.read(read_rect, npx, npx)
                    if raw is not None and np.isfinite(raw).any():
                        img = road_edges.normalise_image(raw)
                ox, oy = read_rect.xMinimum(), read_rect.yMaximum()
                clip_geom = QgsGeometry.fromRect(piece_rect)
                for i in ids:
                    ln, g = roads[i]
                    rule = cfg.rules[ln.class_id]
                    pieces = [g] if piece_rect.contains(g.boundingBox()) else _lines(g.intersection(clip_geom))
                    for piece in pieces:
                        for part in (piece.asMultiPolyline() if piece.isMultipart() else [piece.asPolyline()]):
                            if len(part) < 2:
                                continue
                            px = np.array([((p.x() - ox) / gsd, (oy - p.y()) / gsd) for p in part])
                            if img is not None:
                                prof = road_edges.measure(
                                    img, px, rule.min_w / 2 / gsd, rule.max_w / 2 / gsd, rule.fallback_w / 2 / gsd,
                                    threshold=cfg.edge_threshold, step_px=step_m / gsd, max_gap=cfg.max_gap_m / gsd,
                                    colour_window=20.0 / gsd)
                            else:
                                pts, nrm = road_edges.resample(px, step_m / gsd)
                                hw = np.full(len(pts), rule.fallback_w / 2 / gsd)
                                est = np.ones(len(pts), bool)
                                prof = road_edges.EdgeProfile(pts, nrm, hw, hw.copy(), est, est.copy())
                            if len(prof.pts) < 2:
                                continue
                            measured += len(prof.pts)
                            detected_samples += prof.detected_fraction * len(prof.pts)
                            if straight:
                                samples.setdefault(i, []).append(_road_samples(g, prof, ox, oy, gsd))
                                continue
                            for sgn in (1, -1):
                                est = prof.est_pos if sgn > 0 else prof.est_neg
                                for a, b, is_est in _runs(est):
                                    if is_est and not cfg.use_fallback:
                                        continue
                                    b2 = min(b + 1, len(prof.pts) - 1)
                                    if b2 <= a:
                                        continue
                                    cen = prof.pts[a:b2 + 1]
                                    edge = prof.side_points(sgn)[a:b2 + 1]
                                    ring = np.vstack([cen, edge[::-1]])
                                    poly = _poly([(ox + x * gsd, oy - y * gsd) for x, y in ring])
                                    (est_parts if is_est else det_parts).append(poly)
        if straight:
            self.progress(0.7, "Fitting straight road edges")
            roads = self._fit_roads(roads, samples, det_parts, est_parts)
        self.progress(0.72, "Merging road surfaces")
        detected = _union(det_parts)
        estimated = _union(est_parts)
        surface = _union([detected, estimated])
        r = cfg.closing_m
        if r > 0 and not surface.isEmpty():
            surface = surface.buffer(r, 4).buffer(-r, 4)
        tol = 0.02 if straight else 0.25 * gsd
        surface = surface.simplify(tol)
        if not surface.isGeosValid():
            surface = surface.makeValid()
        if self.clip is not None:
            surface = surface.intersection(self.clip)
        surface = _drop_small(surface, cfg.min_hole_m2, max(4.0, cfg.min_hole_m2 / 2))
        pct = 100.0 * detected_samples / measured if measured else 0.0
        res.stats["road_edges_detected_pct"] = round(pct, 1)
        if measured and pct < 50 and self.reader is not None:
            res.warnings.append(f"Only {pct:.0f}% of road edges could be seen in the imagery; the rest are estimated.")
        return surface, detected, estimated, roads

    def _fit_roads(self, roads, samples, det_parts: List[QgsGeometry], est_parts: List[QgsGeometry]):
        """Straight-edge roads: each road gets one width and a smooth move to the road's middle
        (``road_edges.regularise``), then becomes a flat-ended strip around its corrected centerline, so both edges
        are exactly parallel to it.  Returns the roads with their corrected centerlines (used to label the edges)."""
        cfg = self.cfg
        out = []
        for i, (ln, g) in enumerate(roads):
            self._check()
            rule = cfg.rules[ln.class_id]
            length = g.length()
            if length <= 0:
                continue
            arr = np.vstack(samples[i]) if samples.get(i) else np.empty((0, 5))
            fit = road_edges.regularise(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3] > 0, arr[:, 4] > 0,
                                        rule.min_w / 2, rule.max_w / 2, rule.fallback_w / 2, length,
                                        smooth_len=cfg.shift_smooth_m)
            if fit.estimated and not cfg.use_fallback:
                out.append((ln, g))
                continue
            centre = QgsGeometry(g)
            if not fit.estimated:
                centre = _shift_line(g, fit)
            strip = centre.buffer(fit.half_width, 8, Qgis.EndCapStyle.Flat, Qgis.JoinStyle.Round, 2.0)
            if not strip.isGeosValid():
                strip = strip.makeValid()
            (est_parts if fit.estimated else det_parts).append(strip)
            out.append((ln, centre))
        return out

    def _edges(self, surface: QgsGeometry, detected: QgsGeometry, estimated: QgsGeometry, roads):
        gsd = self.gsd
        index = QgsSpatialIndex(QgsSpatialIndex.Flag.FlagStoreFeatureGeometries)
        geoms = {}
        for i, (ln, g) in enumerate(roads):
            f = QgsFeature(i)
            f.setGeometry(g)
            index.addFeature(f)
            geoms[i] = (ln, g)
        tol = max(1.5 * gsd, 0.5) + self.cfg.closing_m
        if estimated.isNull() or estimated.isEmpty():
            est_only = QgsGeometry()
        elif detected.isNull() or detected.isEmpty():
            est_only = QgsGeometry(estimated)
        else:
            est_only = estimated.difference(detected.buffer(tol, 4))
        est_engine = est_area = None
        if not est_only.isEmpty():
            est_area = est_only.buffer(tol, 4)
            est_engine = QgsGeometry.createGeometryEngine(est_area.constGet())
            est_engine.prepareGeometry()
        surfaces: List[OutFeature] = []
        edges: List[OutFeature] = []
        densify = max(1.0, 2.0 * gsd)
        min_run = max(MIN_RUN_M, 3 * densify)
        det_area = detected if not (detected.isNull() or detected.isEmpty()) else None
        for sid, part in enumerate(_polygons(surface), 1):
            self._check()
            ids = index.intersects(part.boundingBox())
            by_class: Dict[int, float] = {}
            line_ids = []
            total_len = 0.0
            for i in ids:
                ln, g = geoms[i]
                inside = g.intersection(part).length()
                if inside > 0:
                    by_class[ln.class_id] = by_class.get(ln.class_id, 0.0) + inside
                    line_ids.append(ln.line_id)
                    total_len += inside
            cid = max(by_class, key=by_class.get) if by_class else 0
            cname = next((ln.class_name for ln, _ in roads if ln.class_id == cid), "")
            area = part.area()
            det_pct = 100.0 * det_area.intersection(part).area() / area if det_area is not None and area else 0.0
            method = "detected" if det_pct >= 95 else "estimated" if det_pct <= 5 else "mixed"
            surfaces.append(OutFeature(self._out(part), {
                "surface_id": sid, "class": cname, "class_id": cid,
                "class_ids": ",".join(str(k) for k in sorted(by_class)),
                "road_ids": ",".join(str(k) for k in sorted(set(line_ids))),
                "method": method, "detect_pct": round(det_pct, 1), "area_m2": round(area, 1),
                "width_m": round(area / total_len, 2) if total_len > 0 else None}))
            rings = part.asPolygon()
            for k, ring in enumerate(rings):
                ring_kind = "outer" if k == 0 else "inner"
                rg = QgsGeometry.fromPolylineXY(ring).densifyByDistance(densify)
                pts = rg.asPolyline()
                if len(pts) < 4:
                    continue
                pts = pts[:-1]
                labels = []
                for p in pts:
                    near = index.nearestNeighbor(p, 1)
                    best = None
                    for i in near:
                        ln, g = geoms[i]
                        d2, _pt, _after, left = g.closestSegmentWithContext(p)
                        if best is None or d2 < best[0]:
                            best = (d2, i, "left" if left < 0 else "right")
                    is_est = False
                    if est_engine is not None:
                        pg = QgsGeometry.fromPointXY(p)  # held: the engine reads the C++ geometry it owns
                        is_est = bool(est_engine.intersects(pg.constGet()))
                    labels.append((best[1], best[2], is_est) if best else (-1, "", is_est))
                for a, b, lab in _ring_runs(pts, labels, min_run):
                    seq = [pts[j % len(pts)] for j in range(a, b + 1)]
                    if len(seq) < 2:
                        continue
                    line = QgsGeometry.fromPolylineXY(seq).simplify(0.25 * gsd)
                    i, side, is_est = lab
                    ln = geoms[i][0] if i in geoms else None
                    edges.append(OutFeature(self._out(line), {
                        "edge_id": len(edges) + 1, "surface_id": sid,
                        "road_id": ln.line_id if ln else None,
                        "class": ln.class_name if ln else cname, "class_id": ln.class_id if ln else cid,
                        "side": side, "ring": ring_kind, "method": "estimated" if is_est else "detected",
                        "length_m": round(line.length(), 2)}))
        return surfaces, edges

    # ---------------------------------------------------------------------------------------------------------- paths
    def _paths(self, paths) -> List[OutFeature]:
        cfg = self.cfg
        kept: List[Tuple[InputLine, QgsGeometry]] = []
        index = QgsSpatialIndex()
        for ln, g in sorted(paths, key=lambda t: -t[1].length()):
            self._check()
            if self.clip is not None:
                g = g.intersection(self.clip)
                if g.isEmpty() or g.length() <= 0:
                    continue
            length = g.length()
            near = index.intersects(g.boundingBox().buffered(cfg.dedupe_m))
            if near and length > 0:
                cover = _union([kept[i][1] for i in near]).buffer(cfg.dedupe_m, 4)
                if g.intersection(cover).length() >= 0.8 * length:
                    continue
            f = QgsFeature(len(kept))
            f.setGeometry(g)
            index.addFeature(f)
            kept.append((ln, g))
        out: List[OutFeature] = []
        for cid in sorted({ln.class_id for ln, _ in kept}):
            members = [(ln, g) for ln, g in kept if ln.class_id == cid]
            cname = members[0][0].class_name
            noded = _union([g for _, g in members])
            segs = [s for s in _explode_lines(noded) if s.length() > 0]
            for _ in range(3):
                segs, removed = _prune_spurs(segs, cfg.spur_m)
                if not removed:
                    break
            if not segs:
                continue
            merged = QgsGeometry.collectGeometry(segs).mergeLines()
            src_index = QgsSpatialIndex(QgsSpatialIndex.Flag.FlagStoreFeatureGeometries)
            for j, (ln, g) in enumerate(members):
                f = QgsFeature(j)
                f.setGeometry(g)
                src_index.addFeature(f)
            for part in _explode_lines(merged):
                if part.length() < cfg.spur_m and _isolated(part, segs):
                    continue
                buf = part.buffer(0.5, 2)
                src = sorted({members[j][0].line_id for j in src_index.intersects(part.boundingBox())
                              if members[j][1].intersects(buf)})
                out.append(OutFeature(self._out(part), {
                    "path_id": len(out) + 1, "class": cname, "class_id": cid,
                    "source_ids": ",".join(str(s) for s in src), "length_m": round(part.length(), 2)}))
        return out


def _straighten(g: QgsGeometry, tol: float) -> List[QgsGeometry]:
    """Each part of a centerline with its small wiggles taken out: simplified (straight stretches become one
    segment) and its corners rounded (Chaikin), ends kept where they are so junctions still meet."""
    out = []
    for part in _explode_lines(g):
        if tol > 0:
            s = part.simplify(tol)
            if not s.isEmpty() and s.length() > 0:
                part = s
            sm = part.smooth(3, 0.25, -1.0, 180.0)
            if not sm.isEmpty() and sm.length() > 0:
                part = sm
        out.append(part)
    return out


def _road_samples(g: QgsGeometry, prof, ox: float, oy: float, gsd: float) -> np.ndarray:
    """One chunk's measurements along road ``g`` as rows (s, left half-width, right half-width, left seen, right
    seen) in metres: s is the distance along ``g``, left/right relative to ``g``'s direction."""
    rows = np.empty((len(prof.pts), 5))
    for k, ((x, y), (nx, ny)) in enumerate(zip(prof.pts, prof.normal)):
        p = QgsPointXY(ox + x * gsd, oy - y * gsd)
        s = g.lineLocatePoint(QgsGeometry.fromPointXY(p))
        a = g.interpolateAngle(s)                      # clockwise from north
        left = (-math.cos(a), math.sin(a))
        pos_is_left = nx * left[0] + (-ny) * left[1] > 0   # the profile's +normal, taken to map axes (y up)
        wp, wn = prof.w_pos[k] * gsd, prof.w_neg[k] * gsd
        okp, okn = not prof.est_pos[k], not prof.est_neg[k]
        rows[k] = (s, wp, wn, okp, okn) if pos_is_left else (s, wn, wp, okn, okp)
    return rows


def _shift_line(g: QgsGeometry, fit, smooth_m: float = 10.0) -> QgsGeometry:
    """``g`` moved sideways by ``fit.shift`` (to the left where positive) onto the road's middle, then smoothed along
    its length (a centred mean over ``smooth_m``, applied twice, then ``_straighten``): the middle of a straight road becomes a straight
    line and a curve a clean arc, whatever the jitter of the model's line or of single width measurements.  The window
    shrinks towards the ends so they stay where they are measured and junctions still meet."""
    pl = g.asPolyline()
    if len(pl) < 2:
        return QgsGeometry(g)
    pts, left = road_edges.resample(np.array([(p.x(), p.y()) for p in pl]), 1.0)   # map axes: the normal is left
    if len(pts) < 2:
        return QgsGeometry(g)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    moved = pts + left * np.interp(s, fit.s, fit.shift)[:, None]
    k = max(1, int(round(smooth_m / 2)))
    for _ in range(2):
        moved = _centred_mean(moved, k)
    line = QgsGeometry.fromPolylineXY([QgsPointXY(x, y) for x, y in moved])
    straight = _straighten(line, STRAIGHT_TOL_M)       # a straight stretch becomes one segment, corners stay round
    line = straight[0] if len(straight) == 1 else line
    return line if not line.isEmpty() and line.length() > 0 else QgsGeometry(g)


def _centred_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean of rows i-r..i+r with r = min(k, i, n-1-i): a symmetric window that shrinks to nothing at the ends."""
    n = len(a)
    cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
    i = np.arange(n)
    r = np.minimum(k, np.minimum(i, n - 1 - i))
    return (cs[i + r + 1] - cs[i - r]) / (2 * r + 1)[:, None]


def _runs(flags: np.ndarray):
    """(start, end, value) for each run of equal values."""
    n = len(flags)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and flags[j + 1] == flags[i]:
            j += 1
        yield i, j, bool(flags[i])
        i = j + 1


def _ring_runs(pts, labels, min_run: float):
    """Split a closed ring (vertices without the repeated end) into runs of equal label.  Runs shorter than
    ``min_run`` take their neighbour's label so a ring is not cut into crumbs at every junction corner.  Yields
    (start, end, label) with indices that may pass the end (taken modulo the vertex count); consecutive runs share
    their end vertex so the pieces stay connected."""
    n = len(pts)
    seg = [pts[i].distance(pts[(i + 1) % n]) for i in range(n)]
    labels = list(labels)
    for _ in range(3):
        runs = _cyclic_runs(labels)
        if len(runs) <= 1:
            break
        changed = False
        for a, b, lab in runs:
            length = sum(seg[j % n] for j in range(a, b + 1))
            if length < min_run:
                prev = labels[(a - 1) % n]
                for j in range(a, b + 1):
                    labels[j % n] = prev
                changed = True
                break
        if not changed:
            break
    runs = _cyclic_runs(labels)
    if len(runs) == 1:
        yield 0, n, runs[0][2]
        return
    for a, b, lab in runs:
        yield a, b + 1, lab


def _cyclic_runs(labels):
    n = len(labels)
    start = next((i for i in range(n) if labels[i] != labels[i - 1]), None)
    if start is None:
        return [(0, n - 1, labels[0])]
    runs = []
    i = start
    end = start + n
    while i < end:
        j = i
        while j + 1 < end and labels[(j + 1) % n] == labels[i % n]:
            j += 1
        runs.append((i, j, labels[i % n]))
        i = j + 1
    return runs


def _explode_lines(g: QgsGeometry) -> List[QgsGeometry]:
    out = []
    for p in _lines(g):
        for pl in (p.asMultiPolyline() if p.isMultipart() else [p.asPolyline()]):
            if len(pl) >= 2:
                out.append(QgsGeometry.fromPolylineXY(pl))
    return out


def _key(p: QgsPointXY) -> Tuple[float, float]:
    return (round(p.x(), 3), round(p.y(), 3))


def _degrees(segs: List[QgsGeometry]) -> Dict[Tuple[float, float], int]:
    deg: Dict[Tuple[float, float], int] = {}
    for s in segs:
        pl = s.asPolyline()
        for p in (pl[0], pl[-1]):
            deg[_key(p)] = deg.get(_key(p), 0) + 1
    return deg


def _prune_spurs(segs: List[QgsGeometry], spur_m: float):
    """Remove short noded segments with one free end and the other at a junction (degree 3 or more)."""
    if spur_m <= 0:
        return segs, 0
    deg = _degrees(segs)
    keep, removed = [], 0
    for s in segs:
        pl = s.asPolyline()
        a, b = deg[_key(pl[0])], deg[_key(pl[-1])]
        if s.length() < spur_m and ((a == 1 and b >= 3) or (b == 1 and a >= 3)):
            removed += 1
            continue
        keep.append(s)
    if removed:
        keep = _explode_lines(QgsGeometry.collectGeometry(keep).mergeLines())
    return keep, removed


def _isolated(part: QgsGeometry, segs: List[QgsGeometry]) -> bool:
    pl = part.asPolyline()
    deg = _degrees(segs)
    return deg.get(_key(pl[0]), 0) <= 1 and deg.get(_key(pl[-1]), 0) <= 1
