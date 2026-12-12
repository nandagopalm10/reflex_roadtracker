"""Edge measurement on synthetic imagery (NumPy only).  Run: python -m unittest discover -s tests"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "road_edges", Path(__file__).resolve().parents[1] / "terrabyte_roads" / "core" / "road_edges.py")
road_edges = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("road_edges", road_edges)
_spec.loader.exec_module(road_edges)


def scene(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((240, 400, 3), (80, 120, 55), float) + rng.normal(0, 12, (240, 400, 3))
    return img, rng


class EdgeTests(unittest.TestCase):
    def test_straight_road_off_centre(self):
        img, rng = scene()
        img[80:110, :] = (150, 150, 150) + rng.normal(0, 6, (30, 400, 3))
        prof = road_edges.measure(road_edges.normalise_image(img), np.array([[10, 93.0], [390, 93.0]]), 5, 40, 15)
        self.assertGreater(prof.detected_fraction, 0.95)
        widths = sorted([np.median(prof.w_pos), np.median(prof.w_neg)])
        self.assertAlmostEqual(widths[0], 13.0, delta=1.0)
        self.assertAlmostEqual(widths[1], 17.0, delta=1.0)

    def test_variable_width_and_curve(self):
        img, rng = scene(1)
        yy, xx = np.mgrid[0:240, 0:400]
        centre = 120 + 40 * np.sin(xx / 400 * np.pi * 2)
        half = 8 + 8 * xx / 400  # 16 px wide at the left, 32 at the right
        road = np.abs(yy + 0.5 - centre) < half
        img[road] = (160, 155, 150)
        x = np.linspace(5, 395, 200)
        line = np.column_stack([x, 120 + 40 * np.sin(x / 400 * np.pi * 2)])
        prof = road_edges.measure(road_edges.normalise_image(img), line, 4, 30, 10)
        self.assertGreater(prof.detected_fraction, 0.85)
        total = prof.w_pos + prof.w_neg
        self.assertLess(np.median(total[:20]), np.median(total[-20:]))

    def test_no_edge_falls_back_and_is_flagged(self):
        img, _ = scene(2)
        img[:, :] = (150, 150, 150)  # all "road": no edge anywhere
        prof = road_edges.measure(road_edges.normalise_image(img), np.array([[10, 120.0], [390, 120.0]]), 5, 30, 12)
        self.assertTrue(prof.est_pos.all() and prof.est_neg.all())
        self.assertTrue(np.allclose(prof.w_pos, 12))

    def test_car_on_road_is_bridged(self):
        img, rng = scene(3)
        img[80:110, :] = (150, 150, 150) + rng.normal(0, 5, (30, 400, 3))
        img[97:103, 200:212] = (20, 20, 25)
        prof = road_edges.measure(road_edges.normalise_image(img), np.array([[10, 95.0], [390, 95.0]]), 5, 40, 15)
        self.assertFalse(prof.est_pos.any())
        self.assertLess(np.abs(prof.w_pos - np.median(prof.w_pos)).max(), 2.5)


class RegulariseTests(unittest.TestCase):
    def test_one_width_and_a_smooth_shift(self):
        rng = np.random.default_rng(4)
        s = np.linspace(0, 200, 201)
        wl = 5.0 + rng.normal(0, 0.6, 201)          # the line sits 1 m right of the middle of an 8 m road
        wr = 3.0 + rng.normal(0, 0.6, 201)
        ok = np.ones(201, bool)
        ok[50:60] = False
        fit = road_edges.regularise(s, wl, wr, ok, ok, 1.0, 10.0, 3.0, 200.0)
        self.assertFalse(fit.estimated)
        self.assertAlmostEqual(fit.half_width, 4.0, delta=0.15)
        self.assertAlmostEqual(float(np.median(fit.shift)), 1.0, delta=0.15)
        self.assertLess(np.ptp(fit.shift[10:-10]), 0.8, "single measurements do not move it")

    def test_unseen_road_takes_the_fallback(self):
        s = np.linspace(0, 50, 51)
        fit = road_edges.regularise(s, s * 0 + 4, s * 0 + 4, s < 5, s < 5, 1.0, 10.0, 3.0, 50.0)
        self.assertTrue(fit.estimated)
        self.assertEqual(fit.half_width, 3.0)
        self.assertFalse(fit.shift.any())


if __name__ == "__main__":
    unittest.main()
