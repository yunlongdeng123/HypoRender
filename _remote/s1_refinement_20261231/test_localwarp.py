import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import localwarp as a


class WarpTests(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(9).integers(0, 256, (96, 144, 3), dtype='uint8')
        self.body = np.ones(self.p.shape[:2], dtype=bool)
        self.body[51:60, 61:82] = False

    def probe(self, gt, pred=None):
        r = a.probe(gt, self.p if pred is None else pred, self.body, self.body)
        json.dumps(r, allow_nan=False)
        self.assertTrue(r['ok'])
        return r

    def test_bilinear_cost_matches_direct(self):
        # Check all 2401 offsets against an independent OpenCV warp.
        gt = np.roll(self.p, 2, axis=1)
        y, x = np.indices((20, 24)).reshape(2, -1)+5
        label = 2*(x//16) + (x//12+y//12)%2
        c = a._costs(gt, self.p, y, x, label, 2)
        self.assertEqual(len(c), 49*49)
        self.assertEqual(len(a._INT), 49)
        pred = self.p.astype(np.float32)
        for idx, (dx, dy) in enumerate(a._XY):
            moved = cv2.remap(pred, np.float32(x+dx), np.float32(y+dy), cv2.INTER_LINEAR)
            e = (gt[y, x].astype(float) - moved.reshape(-1, 3))**2
            expected = np.bincount(label, weights=e.sum(1), minlength=4)
            self.assertTrue(np.array_equal(c[idx].ravel(), expected))

    def test_global_recovers_and_exterior_ignored(self):
        gt = np.roll(self.p, (-3, 1), axis=(0, 1))
        r = self.probe(gt)
        self.assertEqual(r['mse_local'], 0)
        self.assertEqual(r['mse_global_int'], 0)
        self.assertAlmostEqual(r['boundary_rate'], 1.)
        self.assertEqual(r['local_deviation'], 0.)
        gt[~self.body] = 0
        self.p[~self.body] = 255
        self.assertEqual(self.probe(gt), r)

    def test_piecewise_and_subpixel(self):
        y, x = np.indices(self.body.shape)
        for offset in [2, .875]:
            dx = np.where(x//48 == 1, offset, -offset)
            gt = cv2.remap(self.p, np.float32(x+dx), np.float32(y), cv2.INTER_LINEAR)
            r = self.probe(gt)
            self.assertLess(r['mse_local'], .11)
            self.assertGreater(r['mse_global'], 300.)
            self.assertGreater(r['local_deviation'], .1)
            if offset == 2:
                self.assertEqual(r['mse_local_int'], 0)
            else:
                self.assertGreater(r['mse_local_int'], 1.)

    def test_opposite_folds_never_pick_or_reject_using_held_gt(self):
        y, x = np.indices(self.body.shape)
        fit0 = (x//12+y//12)%2 == 0
        gt = np.where(fit0[..., None], np.roll(self.p, -1, 1), np.roll(self.p, 1, 1))
        r = self.probe(gt)
        self.assertGreater(r['mse_local'], 9000.)
        self.assertEqual(r['mse_global'], r['mse_local'])
        # Perturb only fold 1. Every fit on fold 0 must remain the same.
        cost = np.random.default_rng(99).random((2401, 6, 2))
        counts = np.array([[1, 999]]+[[100, 100]]*5)
        g, l = a._choose(cost, counts, np.arange(len(cost)))
        self.assertEqual(l[0, 0], g[0])
        cost[:, :, 1] *= -10
        g2, l2 = a._choose(cost, counts, np.arange(len(cost)))
        self.assertEqual(g[0], g2[0])
        self.assertTrue(np.array_equal(l[:, 0], l2[:, 0]))

    def test_empty_and_flat(self):
        flat = np.full_like(self.p, 77)
        self.assertEqual(self.probe(flat, flat)['shift_local'], 0.)
        small = a.probe(flat, flat, self.body, None)
        self.assertFalse(small['ok'])
        self.assertEqual(a.aggregate([small])['valid'], 0)
        self.assertEqual(a.aggregate([])['total'], 0)

    def test_clustered_estimate(self):
        r = self.probe(self.p)
        rows = [dict(r, actor=car, raw=t, mse_global=4., mse_local=3.)
                for car in ['a1', 'a10'] for t in range(10) for _ in range(2)]
        out = a.aggregate(rows)
        json.dumps(out, allow_nan=False)
        m = out['local_vs_global']
        self.assertEqual(m['wins'], 40)
        self.assertEqual(m['blocks'], 4)
        self.assertEqual(m['ci95_block'], [-1., -1.])
        self.assertEqual(m['fraction'], .25)
        self.assertIsNone(a.aggregate(rows[:7])['local_vs_global']['ci95_block'])


if __name__ == '__main__':
    unittest.main()
