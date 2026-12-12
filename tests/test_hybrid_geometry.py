"""End-to-end hybrid geometry on a synthetic GeoTIFF (needs QGIS's Python).

Run: QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -t .
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from osgeo import gdal, osr  # noqa: E402
from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsGeometry, QgsPointXY,  # noqa: E402
                       QgsRasterLayer, QgsVectorLayer)

_APP = QgsApplication([], False)
_APP.initQgis()

from terrabyte_roads.core import hybrid_config as hc  # noqa: E402
from terrabyte_roads.core import hybrid_export  # noqa: E402
from terrabyte_roads.core.hybrid_geometry import HybridBuilder, InputLine  # noqa: E402

X0, Y0, GSD, N = 500000.0, 5000300.0, 0.5, 600
NAMES = {1: "Highway", 2: "Local road", 3: "Path"}


def px(c, r):
    return QgsPointXY(X0 + c * GSD, Y0 - r * GSD)


def line(lid, cid, pts):
    return InputLine(lid, cid, NAMES[cid], QgsGeometry.fromPolylineXY([px(c, r) for c, r in pts]))


def make_raster(path):
    rng = np.random.default_rng(7)
    img = np.empty((3, N, N), np.float32)
    for b, v in enumerate((70, 115, 50)):
        img[b] = v + rng.normal(0, 14, (N, N))
    def paint(sl, colour):
        for b, v in enumerate(colour):
            img[b][sl] = v + rng.normal(0, 5, img[b][sl].shape)
    paint(np.s_[142:158, :], (155, 152, 148))          # local road, 8 m, centre row 150
    paint(np.s_[0:300, 294:306], (150, 148, 145))      # local road, 6 m, centre col 300, meets at a crossroads
    paint(np.s_[380:394, :], (95, 95, 100))            # highway carriageway A, 7 m, centre 387
    paint(np.s_[404:418, :], (95, 95, 100))            # highway carriageway B, 7 m, centre 411 (5 m green median)
    ds = gdal.GetDriverByName("GTiff").Create(str(path), N, N, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((X0, GSD, 0, Y0, 0, -GSD))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32633)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(3):
        ds.GetRasterBand(b + 1).WriteArray(np.clip(img[b], 0, 255).astype(np.uint8))
    ds = None


def lines():
    return [
        line(1, 2, [(0, 150), (300, 150.5), (599, 150)]),
        line(2, 2, [(300, 0), (300.5, 150)]),
        line(3, 2, [(300.5, 150), (300, 299)]),
        line(4, 1, [(0, 387), (599, 387)]),
        line(5, 1, [(599, 411), (0, 411)]),
        line(6, 3, [(20, 20), (120, 60), (220, 100)]),
        line(7, 3, [(20, 21), (120, 61), (200, 93)]),        # near-duplicate of 6
        line(8, 3, [(120, 60), (124, 55)]),                  # 3 m spur off 6
        line(9, 3, [(220, 100), (260, 120)]),                # continuation of 6
    ]


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tif = Path(cls.tmp.name) / "scene.tif"
        make_raster(cls.tif)
        cls.raster = QgsRasterLayer(str(cls.tif), "scene")
        assert cls.raster.isValid()
        cls.crs = QgsCoordinateReferenceSystem("EPSG:32633")
        cls.res = HybridBuilder(hc.HybridConfig(), lines(), cls.crs, cls.raster).build()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_layers(self):
        self.assertEqual(set(self.res.layers),
                         {hc.LAYER_BOUNDARIES, hc.LAYER_SURFACE, hc.LAYER_PATHS, hc.LAYER_HYBRID})
        self.assertGreater(self.res.stats["road_edges_detected_pct"], 85)

    def test_crossroads_is_one_surface_with_real_width(self):
        surf = self.res.layers[hc.LAYER_SURFACE]
        junction = QgsGeometry.fromPointXY(px(300, 150))
        hit = [f for f in surf if f.geom.intersects(junction)]
        self.assertEqual(len(hit), 1)
        expected = 300 * 8 + 150 * 6 - 8 * 6        # m2: the 8 m road across the image + the 6 m road crossing it
        self.assertAlmostEqual(hit[0].geom.area() / expected, 1.0, delta=0.12)
        self.assertEqual(hit[0].attrs["method"], "detected")
        self.assertEqual(len(hit[0].geom.asPolygon()), 1, "no internal lines or holes at the junction")

    def test_divided_highway_keeps_its_median(self):
        surf = self.res.layers[hc.LAYER_SURFACE]
        median = QgsGeometry.fromPolylineXY([px(10, 399), px(590, 399)])
        self.assertFalse(any(f.geom.intersects(median) for f in surf))
        hw = [f for f in surf if f.attrs["class_id"] == 1]
        self.assertEqual(len(hw), 2)
        for f in hw:
            self.assertAlmostEqual(f.attrs["width_m"], 7.0, delta=1.0)

    def test_boundaries_are_left_and_right_edges(self):
        edges = self.res.layers[hc.LAYER_BOUNDARIES]
        road1 = [f for f in edges if f.attrs["road_id"] == 1]
        self.assertEqual({f.attrs["side"] for f in road1}, {"left", "right"})
        # line 1 runs west to east: its left edge is the north one (row 142 = y higher)
        left = [f for f in road1 if f.attrs["side"] == "left"]
        north_y = Y0 - 142 * GSD
        self.assertTrue(any(abs(f.geom.centroid().asPoint().y() - north_y) < 1.0 for f in left))
        self.assertTrue(all(f.attrs["method"] == "detected" for f in edges if f.attrs["class_id"] == 2))
        surf = [f.geom for f in self.res.layers[hc.LAYER_SURFACE]]
        inner = QgsGeometry.unaryUnion(surf).buffer(-0.5, 4)
        self.assertFalse(any(f.geom.intersects(inner) for f in edges), "no boundary runs inside a road surface")

    def test_paths_stay_single_clean_lines(self):
        paths = self.res.layers[hc.LAYER_PATHS]
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].geom.isMultipart())
        self.assertAlmostEqual(paths[0].geom.length(), lines()[5].geom.length() + lines()[8].geom.length(), delta=1)
        self.assertNotIn("7", paths[0].attrs["source_ids"].split(","))
        self.assertFalse(any(f.attrs.get("road_id") in (6, 7, 8, 9) for f in self.res.layers[hc.LAYER_BOUNDARIES]))

    def test_hybrid_network_has_both_roles(self):
        roles = {f.attrs["role"] for f in self.res.layers[hc.LAYER_HYBRID]}
        self.assertEqual(roles, {"road_edge", "path_centerline"})

    def test_without_imagery_everything_is_estimated(self):
        cfg = hc.HybridConfig(mode=hc.MODE_DOUBLE)
        res = HybridBuilder(cfg, lines()[:3], self.crs, None).build()
        self.assertTrue(res.warnings)
        self.assertTrue(all(f.attrs["method"] == "estimated" for f in res.layers[hc.LAYER_BOUNDARIES]))
        self.assertNotIn(hc.LAYER_PATHS, res.layers)

    def test_modes_and_exclusion(self):
        cfg = hc.HybridConfig(mode=hc.MODE_SINGLE)
        res = HybridBuilder(cfg, lines(), self.crs, self.raster).build()
        self.assertEqual(set(res.layers), {hc.LAYER_PATHS})
        cfg = hc.HybridConfig(mode=hc.MODE_ORIGINAL)
        cfg.rules[3].role = hc.EXCLUDE
        res = HybridBuilder(cfg, lines(), self.crs, self.raster).build()
        self.assertEqual(len(res.layers[hc.LAYER_ORIGINAL]), 5)

    def test_reprojected_imagery(self):
        """Lines in Web Mercator over a UTM raster: built in UTM, returned in Web Mercator."""
        from qgis.core import QgsCoordinateTransform, QgsProject
        merc = QgsCoordinateReferenceSystem("EPSG:3857")
        tr = QgsCoordinateTransform(self.crs, merc, QgsProject.instance())
        moved = []
        for ln in lines()[:3]:
            g = QgsGeometry(ln.geom)
            g.transform(tr)
            moved.append(InputLine(ln.line_id, ln.class_id, ln.class_name, g))
        res = HybridBuilder(hc.HybridConfig(mode=hc.MODE_DOUBLE), moved, merc, self.raster).build()
        self.assertEqual(res.stats["working_crs"], "EPSG:32633")
        surf = res.layers[hc.LAYER_SURFACE]
        self.assertEqual(len(surf), 1)
        self.assertGreater(res.stats["road_edges_detected_pct"], 85)

    def test_chunk_seams_do_not_show(self):
        """Small chunks put seams through the crossroads and the highway: the result must be the same surfaces."""
        from terrabyte_roads.core import hybrid_geometry
        saved = hybrid_geometry.CHUNK_PX
        hybrid_geometry.CHUNK_PX = 160
        try:
            res = HybridBuilder(hc.HybridConfig(mode=hc.MODE_DOUBLE), lines(), self.crs, self.raster).build()
        finally:
            hybrid_geometry.CHUNK_PX = saved
        a = sorted(round(f.geom.area()) for f in res.layers[hc.LAYER_SURFACE])
        b = sorted(round(f.geom.area()) for f in self.res.layers[hc.LAYER_SURFACE])
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x / y, 1.0, delta=0.02)

    def test_wobbly_centerline_gives_straight_parallel_edges(self):
        """A jittery, off-centre line along the straight 8 m road (rows 142-158): both edges come out dead straight,
        parallel and 8 m apart, on the road's real edges."""
        rng = np.random.default_rng(3)
        cols = np.arange(20, 581, 10)
        wob = [(c, 152.5 + rng.normal(0, 1.2)) for c in cols]          # 1 m off the middle, +-0.6 m jitter
        res = HybridBuilder(hc.HybridConfig(mode=hc.MODE_DOUBLE), [line(1, 2, wob)], self.crs, self.raster).build()
        edges = [f for f in res.layers[hc.LAYER_BOUNDARIES] if f.geom.length() > 100]
        self.assertEqual(len(edges), 2)
        ys = []
        for f in edges:
            pts = f.geom.densifyByDistance(2.0).asPolyline()
            y = np.array([p.y() for p in pts])
            x = np.array([p.x() for p in pts])
            inner = (x > X0 + 40 * GSD) & (x < X0 + 560 * GSD)       # away from the flat ends
            self.assertLess(np.ptp(y[inner]), 0.3, "edge is a straight line")
            v = [p for p in f.geom.asPolyline() if X0 + 40 * GSD < p.x() < X0 + 560 * GSD]
            ang = np.degrees(np.unwrap([np.arctan2(b.y() - a.y(), b.x() - a.x()) for a, b in zip(v, v[1:])]))
            self.assertLess(np.abs(np.diff(ang)).max(initial=0), 2.0, "no kinks or jitter along the edge")
            ys.append(np.median(y[inner]))
        ys.sort()
        self.assertAlmostEqual(ys[1] - ys[0], 8.0, delta=0.6)
        self.assertAlmostEqual(ys[1], Y0 - 142 * GSD, delta=0.5)
        self.assertAlmostEqual(ys[0], Y0 - 158 * GSD, delta=0.5)

    def test_legacy_measured_edges_still_available(self):
        cfg = hc.HybridConfig(mode=hc.MODE_DOUBLE)
        cfg.straight_edges = False
        res = HybridBuilder(cfg, lines()[:3], self.crs, self.raster).build()
        self.assertEqual(len(res.layers[hc.LAYER_SURFACE]), 1)
        self.assertFalse(hc.HybridConfig.from_json(cfg.to_json()).straight_edges)

    def test_export_formats(self):
        layers = hybrid_export.memory_layers(self.res, self.crs)
        for fmt in hybrid_export.available_formats():
            with tempfile.TemporaryDirectory() as d:
                written = hybrid_export.export(layers, d, "roads", fmt)
                self.assertTrue(written, fmt)
                for p in written:
                    self.assertTrue(Path(p.split("|")[0]).exists(), p)
                if fmt == "GeoPackage":
                    vl = QgsVectorLayer(written[0], "x", "ogr")
                    self.assertTrue(vl.isValid())
                    self.assertGreater(vl.featureCount(), 0)
                    self.assertIn("side", vl.fields().names())


if __name__ == "__main__":
    unittest.main()
