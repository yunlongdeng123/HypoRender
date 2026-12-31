import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import choose


class RankTest(unittest.TestCase):
    def test_original_rankings(self):
        rng = np.random.default_rng(513)
        grad = rng.standard_normal((7, 34, 3))
        support = rng.uniform(0.1, 1., size=(7, 34))
        size = rng.uniform(0., 1., 34)
        support[:, :2] = 0
        size[:2] = 1000
        out = choose(range(7), grad, support, size)
        energy = np.sum(grad ** 2, axis=(0, 2))
        cross = np.sum(grad.sum(0) ** 2, axis=1) - energy
        denom = 1 + support.sum(0)
        for key, score in [('large', size), ('energy', energy / denom),
                           ('cross', cross / denom)]:
            np.testing.assert_array_equal(out[key], 2 + np.argsort(-score[2:])[:8])
        for ids in out.values():
            self.assertEqual(ids.shape, (8,))
            self.assertEqual(len(set(ids)), 8)
            self.assertGreaterEqual(min(ids), 2)

    def test_short_burst_and_sign_reversal(self):
        # The first point wins both legacy gradient rankings on a local
        # burst. The second transfers. The third reverses across blocks.
        g = np.zeros((4, 4, 3))
        g[:, :, 0] = [[9, 1, 6, 0], [9, 1, 6, 0], [0, 1, -6, 0], [0, 1, -6, 0]]
        out = choose([10, 12, 14, 16], g, np.ones((4, 4)), [1, 2, 3, 4])
        self.assertEqual({k: v.item() for k, v in out.items()},
                         dict(large=3, energy=0, cross=0, robust=1))

    def test_simultaneous_views_stay_together(self):
        g = np.zeros((4, 4, 3))
        g[:, :, 0] = [[6, 1, 0, 0], [6, 1, 0, 0], [6, 1, 0, 0], [0, 1, 0, 0]]
        out = choose([2, 2, 2, 5], g, np.ones((4, 4)), np.ones(4))
        self.assertEqual(out['robust'].item(), 1)
        one = choose([2, 2, 2, 2], g, np.ones((4, 4)), np.ones(4))
        np.testing.assert_array_equal(one['robust'], one['energy'])

    def test_stable_ties_and_eligibility(self):
        for n, mass, expected in [(0, 1., []), (4, 0., []), (3, .05, [0]), (9, 1., [0, 1])]:
            out = choose([0, 1], np.zeros((2, n, 3)), np.full((2, n), mass), np.zeros(n))
            for ids in out.values():
                np.testing.assert_array_equal(ids, expected)
                self.assertEqual(ids.dtype.kind, 'i')

    def test_numerics_and_bad_input(self):
        with np.errstate(all='raise'):
            g = np.full((2, 4, 3), 1.e308)
            v = np.array([[.1, 1.e308, .2, .4]] * 2)
            size = np.arange(4)
            self.assertEqual(len(choose([0, 1], g, v, size)['robust']), 1)
            with self.assertRaises(ValueError):
                choose([2, 1], g, v, size)
            with self.assertRaises(ValueError):
                choose([1, 2], g, -v, size)
            g[0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                choose([1, 2], g, v, size)


if __name__ == '__main__':
    unittest.main()
