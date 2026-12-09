"""Unit tests for coin detection, scale standardization, and false-positive filtering."""

import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Detection import detect_coins, standardize_scale  # noqa: E402


class TestCoinDetection(unittest.TestCase):
    def test_scale_standardization_preserves_aspect_ratio(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        resized, scale = standardize_scale(img, target_width=800)
        self.assertEqual(resized.shape[:2], (600, 800))
        self.assertAlmostEqual(scale, 1.25, places=4)

    def test_filters_non_circular_and_small_noise(self) -> None:
        # Light background matching br-coins
        canvas = np.full((600, 800, 3), 210, dtype=np.uint8)
        # Two valid circular coins
        cv2.circle(canvas, (220, 300), 45, (60, 60, 60), -1)
        cv2.circle(canvas, (520, 300), 35, (80, 70, 50), -1)
        # Non-circular rectangle decoy (should be rejected by circularity rule)
        cv2.rectangle(canvas, (330, 100), (470, 180), (50, 50, 50), -1)
        # Tiny noise dot (should be rejected by area rule)
        cv2.circle(canvas, (100, 100), 5, (40, 40, 40), -1)

        _, coins, _ = detect_coins(canvas, target_width=800)
        self.assertEqual(len(coins), 2)

    def test_physical_calibration_estimates_radius_and_area_mm(self) -> None:
        canvas = np.full((600, 800, 3), 210, dtype=np.uint8)
        cv2.circle(canvas, (250, 300), 50, (60, 60, 60), -1)
        cv2.circle(canvas, (550, 300), 50, (60, 60, 60), -1)

        _, coins, mm_per_px = detect_coins(canvas, target_width=800, ref_diameter_mm=27.0)
        self.assertIsNotNone(mm_per_px)
        self.assertEqual(len(coins), 2)
        for coin in coins:
            self.assertAlmostEqual(coin["radius_mm"], 13.5, delta=0.8)
            expected_area = math.pi * (coin["radius_mm"] ** 2)
            self.assertAlmostEqual(coin["area_mm2"], expected_area, delta=2.0)


if __name__ == "__main__":
    unittest.main()
