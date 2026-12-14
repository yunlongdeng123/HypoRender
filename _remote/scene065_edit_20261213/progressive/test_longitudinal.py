"""Exercise scene-065 trajectory checks with real sensor metadata and corrupt copies."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longitudinal_cases as plans


class LongitudinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = plans.ego.read_scene()
        cls.src = plans.geo.source()
        cls.base = plans.geo.project(cls.src, cls.scene["a9"], np.zeros((199, 3)))[0]
        cls.plan = plans.build()
        cls.cases = cls.plan["branches"]

    def test_receipt_and_camera_source(self):
        saved = plans.OUT.read_bytes()
        self.assertEqual(saved, plans.payload(self.plan))
        self.assertEqual(len(json.loads(saved)["branches"]), 6)
        self.assertEqual(self.plan["cameras"]["count"], 597)
        self.assertEqual(self.plan["checkpoint_sha256"], plans.ego.speed.CHECKPOINT)
        self.assertEqual(set(self.cases), {k+s for k in ("creep", "stop_back", "stop_forward")
                                           for s in ("05", "10")})

    def test_unretimed_observations_and_one_edit(self):
        for key, case in self.cases.items():
            with self.subTest(key=key):
                rows = case["rows"]
                self.assertEqual([r["raw"] for r in rows], list(range(199)))
                self.assertEqual([r["timestamp_us"] for r in rows], self.src["stamps"])
                self.assertEqual([r["raw"] for r in rows if r["rear_gap_m"] is None], list(range(50)))
                self.assertEqual([r["raw"] for r in rows if r["a9_to_a20_m"] is None], [0])
                for actor, base in (("a9", self.scene["a9"]), ("ego", self.src["ego"])):
                    d = np.array([r[actor+"_delta_map_m"] for r in rows])
                    self.assertEqual(d.shape, (199, 3))
                    self.assertTrue(np.isfinite(d).all())
                    self.assertFalse(d[:, 2].any())
                    active = actor == case["control"]["actor"]
                    self.assertEqual(bool(d.any()), active)
                    posed = base.copy()
                    posed[:, :2] += d[:, :2]
                    np.testing.assert_allclose([r[actor+"_box"] for r in rows], posed, atol=6e-7, rtol=0)
                s = case["summary"]
                self.assertTrue(s["clear"] and s["two_m_longitudinal"])
                self.assertEqual((s["observed_pairs"], s["adjacent_pairs"]), (13777, 13678))
                self.assertEqual((s["contact_frames"], s["uncertified_intervals"]), (0, 0))
                self.assertGreater(s["swept_lower_m"], 0)
                self.assertGreaterEqual(min(s["min_forward_m"], s["min_rear_m"], s["min_a9_to_a20_m"]), 2)
                self.assertLess(s["rig_error_m"], 1e-8)

    def test_stationary_departure_and_hold(self):
        for suffix, d in plans.SIZES:
            rows = self.cases["creep"+suffix]["rows"]
            for i in (0, 130, 160, 198):
                self.assertEqual(rows[i]["speed_command_delta_mps"], 0.)
                self.assertEqual(rows[i]["accel_command_delta_mps2"], 0.)
            self.assertTrue(all(r["a9_longitudinal_delta_m"] == 0 for r in rows[:131]))
            self.assertTrue(all(r["a9_longitudinal_delta_m"] == d for r in rows[160:]))
            self.assertTrue(all(r["a9_speed_mps"] > 0 for r in rows[131:160]))
            self.assertAlmostEqual(rows[145]["speed_command_delta_mps"], .625*d, places=4)
            velocity = self.cases["creep"+suffix]["summary"]
            self.assertGreater(velocity["min_moving_interval_speed_mps"], 0.)
            self.assertLess(velocity["max_held_interval_abs_speed_mps"], .001)

    def test_matched_pairs_and_opposite_control(self):
        baseline = self.plan["reference_raw160"]
        self.assertAlmostEqual(baseline["a9_width_px"], 177.61, places=2)
        self.assertEqual(len(self.plan["matched_pairs"]), 2)
        for s, d in plans.SIZES:
            a9, back, forward = (self.cases[k+s]["rows"] for k in ("creep", "stop_back", "stop_forward"))
            for i in range(160, 199):
                self.assertLess(abs(a9[i]["gap_m"]-back[i]["gap_m"]), .00001)
                self.assertLess(abs(a9[i]["a9_width_px"]-back[i]["a9_width_px"]), .002)
                self.assertAlmostEqual(back[i]["a9_to_a20_m"]-a9[i]["a9_to_a20_m"], d, places=7)
                self.assertAlmostEqual(back[i]["gap_m"]-forward[i]["gap_m"], 2*d, places=7)
                self.assertLess(a9[i]["a9_width_px"], self.base[i, 2]-self.base[i, 0])
                self.assertGreater(forward[i]["a9_width_px"], self.base[i, 2]-self.base[i, 0])

    def test_reject_motion_on_already_moving_actor(self):
        corrupted = deepcopy(self.scene)
        corrupted["a9"][144, 0] += .3
        with self.assertRaisesRegex(ValueError, "a9 is moving"):
            plans._creep(corrupted, .5)
        with self.assertRaisesRegex(ValueError, "must advance"):
            plans._creep(self.scene, -.5)

    def test_reject_corrupt_rows(self):
        edits = [(130, "ego_delta_map_m", [1., 0., 0.]), (150, "timestamp_us", 0),
                 (145, "a9_delta_map_m", [0., 1., 0.]), (160, "speed_command_delta_mps", .1),
                 (198, "a9_longitudinal_delta_m", 0.), (160, "gap_m", 123.)]
        for i, key, value in edits:
            bad = deepcopy(self.cases["creep10"])
            bad["rows"][i][key] = value
            with self.subTest(raw=i, key=key), self.assertRaises(ValueError):
                plans._audit(bad, self.src, self.base)

    def test_interframe_overlap_even_when_endpoints_clear(self):
        # Two boxes crossing between successive exposures.
        left = np.array([[-3., 0, 0, 1, 1], [3., 0, 0, 1, 1]])
        right = left[::-1]
        self.assertTrue((plans.geo.sat(left, right) > 0).all())
        lower, sampled = plans.geo.swept(left, right)
        self.assertLess(lower[0], 0.)
        self.assertLess(sampled[0], 0.)

    def test_old_moving_only_guard_still_active(self):
        with self.assertRaisesRegex(ValueError, "stop or reversal"):
            plans.ego.speed.build(start_raw=130, end_raw=160, final_delta_m=.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
