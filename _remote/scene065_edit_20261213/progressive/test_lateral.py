"""Replay the stage-two CPU audit and check the independent camera and roster invariants."""
import gzip
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lateral_cases as lc


class LateralTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = lc.geo.source()
        cls.plan = lc.build()
        cls.cases = cls.plan["branches"]
        cls.frames = json.loads(gzip.decompress((lc.geo.DATA / "physics/map_tracks.json.gz").read_bytes()))["frames"]
        cls.t = (np.asarray(cls.src["stamps"])-cls.src["stamps"][0])*1.e-6

    def test_serialization(self):
        self.assertEqual(self.plan, json.loads(lc.OUT.read_bytes()))
        self.assertEqual(set(self.cases), {"right025", "right05", "left05", "delete_a3"})
        self.assertEqual(self.plan["cameras"]["count"], 597)
        for name, case in self.cases.items():
            rows = case["rows"]
            self.assertEqual([r["raw"] for r in rows], list(range(199)))
            self.assertEqual([r["timestamp_us"] for r in rows], [f["timestamp_us"] for f in self.frames])
            np.testing.assert_allclose([r["time_s"] for r in rows], self.t, rtol=0, atol=1.e-12)
            self.assertTrue(all(r["a3_active"] == (name != "delete_a3") for r in rows))
            self.assertTrue(all(not any(r["a9_delta_map_m"]) for r in rows))

    def test_lateral_axis_and_easing(self):
        fwd = np.array([f["ego"] for f in self.frames])[:, :2, 0]
        fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
        shifts = {}
        for name, peak in lc.PEAKS.items():
            r = self.cases[name]["rows"]
            delta = np.array([x["ego_delta_map_m"] for x in r])
            shifts[name] = delta
            self.assertFalse(delta[:, 2].any())
            self.assertFalse(delta[:21].any() or delta[96:].any())
            np.testing.assert_allclose((delta[:, :2]*fwd).sum(axis=1), 0., rtol=0, atol=1.e-12)
            lateral = fwd[:, 1]*delta[:, 0] - fwd[:, 0]*delta[:, 1]
            # Independent polynomial in reversed time on the return segment.
            u = np.minimum((self.t-self.t[20])/(self.t[58]-self.t[20]),
                           (self.t[96]-self.t)/(self.t[96]-self.t[58])).clip(0., 1.)
            np.testing.assert_allclose(lateral, peak*(6*u**5-15*u**4+10*u**3), rtol=0, atol=1.e-12)
            for i in (20, 58, 96):
                self.assertEqual(r[i]["ego_right_speed_mps"], 0.)
                self.assertEqual(r[i]["ego_right_accel_mps2"], 0.)
        np.testing.assert_array_equal(shifts["left05"], -shifts["right05"])
        np.testing.assert_array_equal(shifts["right025"]*2, shifts["right05"])

    def test_camera_baselines(self):
        pose = self.src["poses"]
        x = {}
        for name, branch in self.cases.items():
            shifted = pose.copy()
            shifted[..., :3, 3] += np.asarray([r["ego_delta_map_m"] for r in branch["rows"]])[:, None]
            np.testing.assert_array_equal(shifted[..., :3, :3], pose[..., :3, :3])
            np.testing.assert_allclose(np.diff(shifted[..., :3, 3], axis=1),
                                       np.diff(pose[..., :3, 3], axis=1), rtol=0, atol=1.e-10)
            self.assertLess(branch["summary"]["rig_error_m"], 1.e-8)
            x[name] = np.mean(branch["rows"][58]["a9_front_xyxy_px"][::2])
        # Shifting the rig right should move the image of a9 left.
        self.assertLess(x["right05"], x["right025"])
        self.assertLess(x["right025"], x["delete_a3"])
        self.assertLess(x["delete_a3"], x["left05"])

    def test_deletion_only(self):
        self.assertEqual(self.plan["a3_track_id"], "FDoqPvKui7wiOzIdTqqYiw")
        rows = self.cases["delete_a3"]["rows"]
        self.assertTrue(all(not any(r["ego_delta_map_m"]) for r in rows))
        orig = self.src["boxes"].copy()
        remaining, names = lc.occupancy(self.src, True)
        self.assertNotIn("a3", names)
        self.assertEqual(set(names), set(self.src["names"])-{"a3"})
        for j, name in enumerate(names):
            np.testing.assert_array_equal(remaining[:, j], orig[:, self.src["names"].index(name)])
        np.testing.assert_array_equal(orig, self.src["boxes"])
        # Restore the original state after an out-of-order query.
        restored, ids = lc.occupancy(self.src, False)
        np.testing.assert_array_equal(restored, orig)
        self.assertEqual(ids, self.src["names"])
        self.assertGreater(np.linalg.norm(remaining[160,names.index("a19"),:2]
                                          -remaining[130,names.index("a19"),:2]), 14.)

    def test_a3_camera_transfer(self):
        branch = self.cases["delete_a3"]
        self.assertEqual(branch["summary"]["a3_box_in_frame_raw"],
                         dict(front_left=[], front=list(range(199)), front_right=list(range(67,199))))
        # Check the projection with all corners inside the image by direct inverse calibration.
        obs = next(b for b in self.frames[70]["boxes"] if b["track_id"] == self.plan["a3_track_id"])
        center = np.add(obs["xyz"], self.frames[70]["map_offset"])
        c, s = np.cos(obs["yaw"]), np.sin(obs["yaw"])
        rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        world = [np.r_[center+rot@(np.array(obs["dimensions"])*d), 1.]
                 for d in lc.product((-.5,.5), repeat=3)]
        proj = self.src["K"][70,1] @ np.linalg.inv(self.src["poses"][70,1])[:3]
        uv = np.array(world) @ proj.T
        px = uv[:, :2]/uv[:, 2:]
        np.testing.assert_allclose(branch["rows"][70]["a3_before_xyxy_px"]["front"],
                                   np.r_[px.min(0), px.max(0)], rtol=0, atol=1.e-5)
        for row in branch["rows"]:
            for box in row["a3_before_xyxy_px"].values():
                if box:
                    x0,y0,x1,y1 = box
                    self.assertTrue(-.5 <= x0 < x1 <= 479.5 and -.5 <= y0 < y1 <= 319.5)

    def test_sweep(self):
        for name, branch in self.cases.items():
            s = branch["summary"]
            deleted = int(name == "delete_a3")
            self.assertEqual(s["observed_pairs"], 6988-199*deleted)
            self.assertEqual(s["adjacent_pairs"], 6938-198*deleted)
            self.assertEqual(s["contact_frames"], 0)
            self.assertEqual(s["uncertified_intervals"], 0)
            self.assertGreater(s["swept_lower_m"], 0.)
            self.assertGreaterEqual(min(s["min_forward_m"], s["min_rear_m"]), 2.)
            self.assertTrue(all((r["rear_gap_m"] is None) == (r["raw"] < 50) for r in branch["rows"]))
        critical = self.cases["right05"]["summary"]
        self.assertEqual((critical["swept_actor"], critical["swept_start_raw"]), ("a17", 58))
        self.assertAlmostEqual(critical["swept_lower_m"], .774053, places=5)

    def test_invalid_plans(self):
        yaw = self.src["ego"][:, 2]
        for d in (np.inf, np.nan, 0., 1.5, -.6, True):
            with self.subTest(value=d), self.assertRaises(ValueError):
                lc.pulse(self.t, yaw, d)
        for window in ((0,0,1), (20,10,15), (20,30,199), (10,50,51)):
            with self.subTest(window=window), self.assertRaises(ValueError):
                lc.pulse(self.t, yaw, .5, window)
        with self.assertRaises(ValueError):
            lc.pulse(self.t[::-1], yaw, .5)
        shift, *_ = lc.pulse(self.t, yaw, .5)
        with self.assertRaises(ValueError):
            lc.audit(self.src, shift, True)
        with self.assertRaisesRegex(ValueError, "Uncertified ego separation"):
            lc.audit(self.src, 3*shift, False)


if __name__ == "__main__":
    unittest.main()
