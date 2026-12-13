"""Independent checks for geometry.py. Requires only NumPy and the local source tables."""
from itertools import product
import json
import unittest

import numpy as np

import geometry as g


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = g.source()
        cls.log = json.loads((g.CHECKS/"profiles.json").read_bytes())["branches"]["log"]["rows"]
        cls.a9 = cls.src["boxes"][:, cls.src["names"].index("a9")]
        cls.px, _ = g.project(cls.src, cls.a9, np.zeros((g.N, 3)))

    def test_vertex_sat(self):
        """Direct intervals of box vertices on normal vectors, including oblique cases."""
        rng = np.random.default_rng(65)
        for pair in rng.uniform((-6, -6, -np.pi, 1, .5), (6, 6, np.pi, 6, 3), size=(120, 2, 5)):
            corners, normals = [], []
            for x, y, yaw, length, width in pair:
                c, s = np.cos(yaw), np.sin(yaw)
                R = np.array([[c, -s], [s, c]])
                normals.extend(R.T)
                corners.append([x, y] + np.array(list(product([-.5, .5], repeat=2)))*[length, width] @ R.T)
            a, b = [poly @ np.transpose(normals) for poly in corners]
            gap = max((a.min(0) - b.max(0)).max(), (b.min(0) - a.max(0)).max())
            self.assertAlmostEqual(gap, g.sat(*pair), places=11)

    def test_hidden_contact_and_no_label(self):
        a = np.tile([0., 0., 0., 2., 1.], (3, 1, 1))
        b = a.copy()
        b[:, 0, 0] = [-5., 5., np.nan]
        self.assertTrue((g.sat(a, b)[:2] > 0).all())
        lower, sample = g.swept(a, b)
        self.assertLess(lower[0, 0], 0.)
        self.assertLess(sample[0, 0], 0.)
        self.assertTrue(np.isnan(lower[1, 0]))

    def test_wrap_and_continuous_bound(self):
        a = np.tile([0., 0., 0., 5., 2.], (2, 1, 1))
        b = a.copy()
        b[:, 0, 1] = 3.
        b[:, 0, 2] = [np.pi-.03, -np.pi+.03]
        lower, _ = g.swept(a, b)
        self.assertGreater(lower[0, 0], .9)
        many = np.repeat(b[:1], 500, axis=0)
        many[:, 0, 2] = np.linspace(np.pi-.03, np.pi+.03, 500)
        self.assertLessEqual(lower[0, 0], g.sat(a[:1], many).min())

    def test_reference_clock_and_map_shift(self):
        invalid = [dict(r) for r in self.log]
        invalid[7]["time_s"] += .001
        with self.assertRaisesRegex(ValueError, "Retimed"):
            g.audit(self.src, invalid, self.px)
        invalid[7] = dict(self.log[7], ego_delta_map_m=[0., .1, 0.])
        with self.assertRaisesRegex(ValueError, "horizontal"):
            g.audit(self.src, invalid, self.px)

    def test_projection_inverse(self):
        """Construct 3D object poses separately and multiply by full inverse camera pose."""
        shifts = np.tile([2.3, .15, 0.], (g.N, 1))
        px, err = g.project(self.src, self.a9, shifts)
        self.assertLess(err, 1e-8)
        for i in (0, 30, 62, 80, 119, 127, 198):
            cx, cy, yaw, l, w = self.a9[i]
            world = np.eye(4)
            c, s = np.cos(yaw), np.sin(yaw)
            world[:2, :2] = [[c, -s], [s, c]]
            world[:3, 3] = [cx, cy, self.src["a9_z"][i]]
            camera = self.src["poses"][i, 1].copy()
            camera[:3, 3] += shifts[i]
            P = self.src["K"][i, 1] @ (np.linalg.inv(camera) @ world)[:3]
            points = []
            for corner in product([-.5, .5], repeat=3):
                u, v, d = P @ np.r_[np.multiply(corner, [l, w, self.src["a9_h"][i]]), 1.]
                points.append([u/d, v/d])
            np.testing.assert_allclose(px[i], np.r_[np.min(points, 0), np.max(points, 0)], atol=1e-7, rtol=0)

    def test_reference_and_limits(self):
        audit = g.audit(self.src, self.log, self.px)
        self.assertEqual(audit["summary"]["observed_pairs"], 13777)
        self.assertIsNone(audit["rows"][49]["a0_to_ego_m"])
        self.assertIsNotNone(audit["rows"][50]["a0_to_ego_m"])
        self.assertTrue(audit["summary"]["clear"])
        bounds = g.longitudinal_bounds(self.src)
        self.assertAlmostEqual(bounds["lower_m"], -1.37553, places=5)
        self.assertAlmostEqual(bounds["upper_m"], 1.65006, places=5)

    def test_exposure_digest(self):
        rows = json.loads((g.DATA/"geometry/views.json").read_bytes())
        target = g.camera_fingerprint(rows)
        rows.reverse()
        self.assertEqual(g.camera_fingerprint(rows), target)
        rows[9]["K"][0][2] += .1
        self.assertNotEqual(g.camera_fingerprint(rows), target)
        with self.assertRaisesRegex(ValueError, "Camera roster"):
            g.camera_fingerprint(rows[1:])


if __name__ == "__main__":
    unittest.main()
