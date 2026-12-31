import sys
import json
import unittest
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import evaluate, aggregate, _frame


def example(i, scale=1, dc=4):
    a = csr_matrix([[0.75, 0], [0.5, 0], [0, 0.75], [0, 0.5]])
    b = csr_matrix([[0.75, 0], [-0.5, 0], [0, 0.75], [0, -0.5]])
    y = np.array([[1., 0, 0], [-1., 0, 0], [-1., 0, 0], [1., 0, 0]]) * scale + dc
    return i, a, b, y


class ConsistencyTest(unittest.TestCase):
    def test_offset_cancels(self):
        first, second = (_frame(*example(0, dc=x)) for x in [0, 125])
        self.assertFalse(np.allclose(first[1][1], second[1][1]))
        np.testing.assert_allclose(first[2][0], [1.2, 1.2])
        np.testing.assert_allclose(first[2][1], second[2][1])
        self.assertAlmostEqual(first[2][1][0, 0], 1.2)

    def test_direction_change(self):
        row = evaluate('a1', 'left_only', [example(i, 1 if i < 3 else -1) for i in range(6)])
        detail = row['detail']
        self.assertAlmostEqual(detail['angles']['same1']['cosine'], 1)
        self.assertAlmostEqual(detail['angles']['same5']['cosine'], -1)
        self.assertAlmostEqual(detail['angles']['same1']['null'], -1)
        self.assertAlmostEqual(detail['angles']['same5']['negative'], 1)
        self.assertAlmostEqual(detail['support']['coherence'], 0)
        self.assertIsNone(detail['angles']['lag10plus']['cosine'])
        json.dumps(row, allow_nan=False)

    def test_aggregate(self):
        a = evaluate('a1', 'left_only', [example(i) for i in range(6)])
        b = evaluate('a2', 'left_only', [example(i, (-1)**i) for i in range(2)])
        out = aggregate([a, b])
        self.assertAlmostEqual(out['detail']['angles']['lag1']['cosine'], 4/6)
        self.assertAlmostEqual(out['detail']['support']['repeated3'], 6/8)
        self.assertEqual(out['detail']['angles']['same5']['sums']['pairs'], 2)
        self.assertEqual(out['n_views'], 8)
        json.dumps(out, allow_nan=False)

    def test_zero_and_sparse_times(self):
        row = evaluate('a1', 'left_only', [example(i, 0) for i in [0, 5]])
        self.assertIsNone(row['detail']['angles']['lag5plus']['cosine'])
        self.assertIsNone(row['dc']['angles']['same5']['cosine'])
        self.assertAlmostEqual(row['dc']['angles']['lag5plus']['cosine'], 1)
        json.dumps(row, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
