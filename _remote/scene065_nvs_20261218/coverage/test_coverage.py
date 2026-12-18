"""Run from this directory with python -B -m unittest test_coverage."""
import json
import unittest

import numpy as np

from audit import HERE, blocked_by, inputs, observations, summary, foreground_screen


class Coverage(unittest.TestCase):
    def test_ray_box(self):
        eye=np.zeros(3)
        xyz=np.array([[5.,0,0],[10.,0,0],[10.,5.,0],[-5.,0,0]])
        hit=blocked_by(xyz, np.array([.3,0.,0.,1.]), np.ones_like(xyz), eye)
        self.assertEqual(np.argwhere(hit).tolist(), [[1,0]])
        self.assertTrue(np.array_equal(hit,blocked_by(xyz+42,np.array([.3,0.,0.,1.]),
                                                    np.ones_like(xyz),eye+42)))

    def test_replay(self):
        src=inputs(HERE.parents[2])
        actors,rows=observations(src)
        selected=json.loads((HERE/"coverage.json").read_bytes())
        self.assertEqual(selected["catalog"],actors)
        self.assertEqual(selected["static_foreground_log"],foreground_screen(rows["log"],src["static"]))
        for name,items in rows.items():
            self.assertEqual(summary(items,actors),selected["results"][name])
        car=[r for r in rows["log"] if r["name"]=="a27" and r["raw"]==184][0]
        np.testing.assert_allclose(car["centres"]["front_left"],[355.18,275.4],atol=.02)
        self.assertFalse(car["configured"])
        self.assertEqual(actors["a18"]["gaussians"],7)
        people=[r for r in rows["right10"] if r["name"]=="pedestrian_31" and r["raw"] in (51,58)]
        np.testing.assert_allclose([r["centres"]["front"] for r in people],
                                   [[99.59,283.96],[88.25,284.84]],atol=.02)
        self.assertTrue(all(r["clear"]==["front"] for r in people))


if __name__ == "__main__":
    unittest.main()
