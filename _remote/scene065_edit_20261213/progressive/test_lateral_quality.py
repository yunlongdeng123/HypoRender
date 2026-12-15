"""Deterministic synthetic CPU tests. No project assets are needed."""
import json
import unittest

import cv2
import numpy as np

from lateral_quality import evaluate


def texture():
    a = np.random.default_rng(65).integers(0, 190, (480, 832), dtype=np.uint8)
    a = cv2.GaussianBlur(a, (9, 9), 1.5)
    return np.repeat(a[..., None], 3, axis=-1)


def move(image, dx):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, 0]]),
                          image.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)


def pole(x, bend=0, gap=False):
    y = np.arange(480)
    centre = x - (y - 240) * .03 + bend * np.cos(y / 38)
    image = np.full((480, 832, 3), (70, 105, 140), np.uint8)
    image[np.abs(np.arange(832) - centre[:, None]) <= 10] = 218
    if gap:
        image[200:280] = (70, 105, 140)
    return image


class TestMotion(unittest.TestCase):
    def test_motion_retained_partial_collapsed_and_reversed(self):
        a = texture()
        before = move(a, 2) + 8
        for actual in (-38, -19, 0, 38):
            with self.subTest(actual=actual):
                result = evaluate(a, move(a, -38), before, move(before, actual),
                                  "front_right", 58)
                json.dumps(result, allow_nan=False)
                self.assertTrue(result["reliable"], result)
                self.assertAlmostEqual(result["retention"], actual / -38, delta=.04)
                self.assertAlmostEqual(result["epe_px"], abs(actual + 38), delta=.8)
                self.assertIsNone(result["pole"])

    def test_local_parallax(self):
        a = texture()
        b = np.vstack([move(a[:240], 12), move(a[240:], 46)])
        result = evaluate(a, b, a + 4, b + 5, "front", 40)
        self.assertTrue(result["reliable"], result)
        self.assertAlmostEqual(result["retention"], 1, delta=.02)
        self.assertLess(result["epe_px"], .3)

    def test_no_support(self):
        a = texture()
        blank = np.zeros_like(a)
        for b, out in [(a, a), (move(a, -38), blank)]:
            result = evaluate(a, b, a, out, "front", 0)
            self.assertIsNone(result["retention"])
            self.assertFalse(result["reliable"])
            self.assertEqual(result["n"], 0)
        with self.assertRaises(ValueError):
            evaluate(a[:, :400], a, a, a, "front", 0)

    def test_light_post_independent_of_background(self):
        a, b = pole(166), pole(128)
        for out, ratio in [(a, 0.), (b, 1.)]:
            result = evaluate(a, b, a, out, "front_left", 58)
            json.dumps(result, allow_nan=False)
            post = result["pole"]
            self.assertIsNone(result["retention"])
            self.assertTrue(post["reliable"], post)
            self.assertAlmostEqual(post["retention"], ratio, delta=.02)
            self.assertAlmostEqual(post["after"]["width_px"], 20, delta=1)
            self.assertLess(post["after"]["bend_px"], 1)
        post = evaluate(a, b, a, pole(128, 6, True), "front_left", 58)["pole"]
        self.assertGreater(post["after"]["bend_px"], 4)
        self.assertGreaterEqual(post["after"]["gap_px"], 60)
        ghost = np.maximum(a, b)
        post = evaluate(a, b, a, ghost, "front_left", 58)["pole"]
        self.assertTrue(post["after"]["ambiguous"])
        self.assertFalse(post["reliable"])
        post = evaluate(a, b, a, np.zeros_like(a), "front_left", 58)["pole"]
        self.assertIsNone(post["after"])
        self.assertFalse(post["reliable"])


if __name__ == "__main__":
    unittest.main()
