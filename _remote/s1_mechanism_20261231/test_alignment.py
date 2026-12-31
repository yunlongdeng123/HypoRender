import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alignment as a


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(123).integers(0, 256, (96, 128, 3), dtype='uint8')
        self.body = np.ones(self.p.shape[:2], dtype=bool)
        self.body[36:45, 66:78] = False

    def probe(self, gt, pred):
        result = a.probe(gt, pred, self.body, self.body)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result['ok'])
        return result

    def test_exact_and_limit(self):
        for x, y in [(0, 0), (3, -2), (-1, 1)]:
            result = self.probe(np.roll(self.p, (-y, -x), axis=(0, 1)), self.p)
            self.assertEqual(result['xy'], [[x, y]]*2)
            self.assertEqual(result['boundary'], 2 if x == 3 else 0)
            self.assertEqual(result['mse1'], 0)
            self.assertEqual(result['mse_int'], 0)
            self.assertAlmostEqual(result['grad1'], result['grad_gt'], places=6)

    def test_subpixel_and_exterior(self):
        target = a._shift(self.p, .875, -2.5)
        result = self.probe(target, self.p)
        self.assertEqual(result['xy'], [[.875, -2.5]]*2)
        self.assertLess(result['mse1'], .1)
        self.assertLess(result['mse1'], result['mse_int'])
        target[~self.body] = 0
        self.p[~self.body] = 255
        self.assertEqual(result, self.probe(target, self.p))

    def test_opposing_folds_keep_negative_transfer(self):
        yy, xx = np.indices(self.body.shape)
        use = (xx//a.BLOCK + yy//a.BLOCK) % 2 == 0
        target = np.where(use[..., None], a._shift(self.p, 1, 0), a._shift(self.p, -1, 0))
        result = self.probe(target, self.p)
        self.assertEqual(result['xy'], [[1, 0], [-1, 0]])
        self.assertEqual(result['mse_fit'], 0.)
        self.assertGreater(result['mse1'], 5000.)
        self.assertEqual(result['disagreement'], 2.)
        target[~use] = 0
        self.assertEqual(self.probe(target, self.p)['xy'][0], [1, 0])

    def test_blur_flat_and_missing(self):
        result = self.probe(self.p, cv2.GaussianBlur(self.p, (5, 5), 1.3))
        self.assertLess(result['grad_ratio'], .2)
        flat = np.full_like(self.p, 100)
        result = self.probe(flat, flat)
        self.assertIsNone(result['grad_ratio'])
        self.assertEqual(result['shift'], 0.)
        self.assertFalse(a.probe(flat, flat, self.body, None)['ok'])
        self.assertFalse(a.probe(flat[:8], flat[:8], self.body[:8], self.body[:8])['ok'])


if __name__ == '__main__':
    unittest.main()
