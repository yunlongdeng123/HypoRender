import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detail import measure, summary


class DetailTests(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(42).integers(0, 100, (32, 36, 3), dtype=np.uint8)
        self.body = np.ones(self.img.shape[:2], bool)

    def test_contrast_and_offset(self):
        r = measure(self.img, {"G10": self.img, "Omni40": self.img*2+20}, self.body, self.body)
        self.assertEqual(r["n"], (32-8)*(36-8))
        self.assertAlmostEqual(r["G10"]["rmse"], 0.)
        for k in ("gain", "rms_ratio"):
            self.assertAlmostEqual(r["Omni40"][k], 2.)
        self.assertAlmostEqual(r["Omni40"]["corr"], 1.)
        self.assertAlmostEqual(r["Omni40"]["orth_rmse"], 0.)
        self.assertAlmostEqual(r["Omni40"]["rmse"]**2, r["gt_energy"])

    def test_other_vehicle_excluded(self):
        self.body[:, :6] = False
        self.body[16, 20] = False
        pred = self.img.copy()
        pred[~self.body] = 255
        core = self.body.copy()
        core[8, 12] = False
        r = measure(self.img, {"pred": pred}, self.body, core)
        self.assertEqual(r["n"], 24*22 - 9*9 - 1)
        self.assertAlmostEqual(r["pred"]["rmse"], 0.)

    def test_sign_and_equal_view_weight(self):
        preds = {"G10": self.img, "Omni40": 255-self.img}
        a = measure(self.img, preds, self.body, self.body)
        self.assertAlmostEqual(a["Omni40"]["rms_ratio"], 1.)
        self.assertAlmostEqual(a["Omni40"]["corr"], -1.)
        self.assertAlmostEqual(a["Omni40"]["gain"], -1.)
        self.body[:16] = False
        b = measure(self.img, preds, self.body, self.body)
        b["G10"], b["Omni40"] = b["Omni40"], b["G10"]
        s = summary([a, b])
        self.assertEqual(s["G10"]["wins_rmse"], 1)
        self.assertAlmostEqual(s["Omni40"]["corr"], 0.)

    def test_empty_or_invalid_support(self):
        with self.assertRaises(ValueError):
            measure(self.img, {}, self.body, ~self.body)
        with self.assertRaises(ValueError):
            measure(self.img, {}, ~self.body, self.body)
        with self.assertRaises(ValueError):
            measure(self.img*0, {}, self.body, self.body)


if __name__ == "__main__":
    unittest.main()
