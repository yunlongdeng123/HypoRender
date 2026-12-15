"""Local regression tests. No renderer, media or remote connection needed."""
import json
import unittest

import numpy as np
import shapely as sh

import lane_change as lane


class LaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = lane.Map()
        cls.data = json.loads(lane.OUT.read_bytes())
        cls.branches = cls.data["branches"]

    def test_binding(self):
        d = self.data
        self.assertEqual(d["scene"], "waymo-val-065")
        self.assertEqual(d["checkpoint"], lane.g.MODEL)
        self.assertEqual(d["tracks_sha256"], lane.g.TRACK_SHA)
        self.assertEqual(d["catalog_sha256"], self.m.catalog_sha)
        self.assertEqual(d["existing_in_lane_m"], [.25, .5])
        self.assertEqual(d["removed_actors"], [])
        self.assertFalse(d["other_actors_resimulated"])
        self.assertEqual(set(self.branches), {"right060","right065","right_merge"})
        self.assertEqual(set(self.m.names) & {"a0","a3","a4","a9","a16","a17","a28"},
                         {"a0","a3","a4","a9","a16","a17","a28"})

    def test_all_pose_edits_replay_to_expected_center_and_camera_rig(self):
        m = self.m
        for key, branch in self.branches.items():
            rows = branch["rows"]
            self.assertEqual([r["raw"] for r in rows], list(range(199)))
            self.assertEqual([r["timestamp_us"] for r in rows], m.src["stamps"])
            target = m.rig.copy()
            for i, row in enumerate(rows):
                c, s = np.cos(row["ego_delta_yaw_rad"]), np.sin(row["ego_delta_yaw_rad"])
                R = np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]])
                target[i,:3,:3] = R @ m.rig[i,:3,:3]
                target[i,:3,3] += row["ego_delta_map_m"]
            np.testing.assert_allclose(target[0], m.rig[0], atol=1.e-8, rtol=0.)
            center = (target @ [1.458,0.,.9,1.])[:, :2]
            np.testing.assert_allclose(center, [r["ego_center_xy_m"] for r in rows], atol=1.e-8, rtol=0.)
            np.testing.assert_allclose(np.arctan2(target[:,1,0],target[:,0,0]),
                                       [r["ego_yaw_rad"] for r in rows], atol=1.e-9, rtol=0.)
            expected = np.linalg.inv(m.rig)[:,None] @ m.src["poses"]
            edited = (target @ np.linalg.inv(m.rig))[:,None] @ m.src["poses"]
            np.testing.assert_allclose(np.linalg.inv(target)[:,None] @ edited, expected, atol=1.e-8, rtol=0.)
            self.assertFalse(branch["closed_loop_approved"], key)

    def test_dynamics_match_trajectory(self):
        q = lane.QueueEntry(self.m)
        t = np.arange(.01, 10.8, .031)
        p, angle, speed, metrics = q.eval(t)
        a, b = q.eval(t-.0001), q.eval(t+.0001)
        v = (b[0]-a[0])/.0002
        np.testing.assert_allclose(v, lane.g.unit(angle)*speed[:,None], atol=1.e-6)
        np.testing.assert_allclose((b[1]-a[1])/.0002, metrics["yaw_rate_rad_s"], atol=1.e-6)
        np.testing.assert_allclose(speed*metrics["curvature_inv_m"], metrics["yaw_rate_rad_s"], atol=1.e-8)
        self.assertTrue(np.all(np.diff(p[:,0]) >= 0))
        self.assertTrue(self.branches["right_merge"]["comfort"]["raw_finite_difference_pass"])

    def test_true_lane_change_and_no_original_slot(self):
        d = self.data["static_landing_screen"]
        self.assertEqual(d["static_target_at_logged_station_contacts"],
                         {"a17":[[54,81]],"a3":[[102,198]]})
        for key in ("a3_a17","a17_a28"):
            self.assertLess(d["slots"][key]["final_residual_after_car_m"], 4.)
            self.assertIsNone(d["slots"][key]["final_station_bounds_m"])
        b = self.branches["right_merge"]
        self.assertEqual(b["road"]["divider_raw"], [[55,81]])
        self.assertEqual(b["road"]["target_side_raw"], [[69,198]])
        self.assertEqual(b["road"]["landing_lane"], "186")
        self.assertEqual(b["motion"]["peak_yaw_raw"], 72)
        self.assertGreater(b["motion"]["peak_abs_yaw_edit_deg"], 20.)
        s, r = self.m.local(np.asarray(b["rows"][-1]["ego_center_xy_m"]))
        lo, hi = d["slots"]["a28_a16"]["final_station_bounds_m"]
        self.assertLess(lo, s)
        self.assertLess(s, hi)
        self.assertLess(abs(r-self.m.lateral("186",s)), .25)
        self.assertEqual(self.data["sensitivity"]["tested_pass_s"], [4.55,4.6,4.65])
        self.assertLess(b["collision"]["actors"]["a4"]["min_closing_ttc"]["s"], .5)
        self.assertIn("a16", b["collision"]["constant_velocity_2d_3s"])

    def test_only_divider_precision_seams(self):
        m = self.m
        b = self.branches["right_merge"]["road"]
        self.assertFalse(b["raw_wkb_exact"])
        self.assertGreater(b["raw_wkb_max_outside_area_m2"], 0.)
        self.assertLess(b["raw_wkb_max_outside_area_m2"], 1.e-8)
        self.assertTrue(m.lines["46"].buffer(1.e-6).covers(m.support.difference(m.road)))
        self.assertLess(abs(m.support.area-m.road.area-m.seams.area),1.e-9)
        self.assertTrue(b["seam_adjusted_covers_all"])
        self.assertGreater(b["outer_marking_lower_m"]["35"], 0.)
        self.assertGreater(b["road_lower_m"], 0.)

    def test_in_lane_and_rejection(self):
        for key, magnitude in (("right060",.6),("right065",.65)):
            b = self.branches[key]
            self.assertEqual(b["motion"]["peak_rear_edit_right_m"], magnitude)
            self.assertEqual(b["motion"]["peak_right_raw"], 32)
            self.assertEqual(b["road"]["divider_raw"], [])
            self.assertGreater(b["road"]["divider_lower_m"], 0.)
            self.assertEqual(b["road"]["landing_lane"], "182")
            self.assertTrue(b["comfort"]["pass_limits"])
            self.assertFalse(b["comfort"]["raw_finite_difference_pass"])
            self.assertGreater(b["motion"]["peak_abs_yaw_edit_deg"], 2.)
            np.testing.assert_allclose(b["rows"][-1]["ego_delta_map_m"], 0., atol=1.e-9)
        self.assertFalse(self.data["sensitivity"]["probe_right070"]["in_lane_pass"])
        self.assertEqual(self.data["sensitivity"]["probe_right070"]["divider_raw"], [[26,29]])

    def test_independent_polygon_distance_all_observed_boxes(self):
        # Independent oriented corners, tested using polygon distance instead
        # of the separating-axis implementation used to produce the receipt.
        def polygons(x):
            corners = np.array([[1,-1],[1,1],[-1,1],[-1,-1]])*.5*x[:,None,3:5]
            s, c = np.sin(x[:,2]), np.cos(x[:,2])
            R = np.stack((c,s,-s,c),-1).reshape(-1,2,2)
            return sh.polygons(corners @ R + x[:,None,:2])
        i, j = np.where(np.isfinite(self.m.obs[...,0]))
        traffic = polygons(self.m.obs[i,j])
        for b in self.branches.values():
            boxes = self.m.ego.copy()
            boxes[:,:3] = [r["ego_center_xy_m"]+[r["ego_yaw_rad"]] for r in b["rows"]]
            exact = sh.distance(polygons(boxes)[i], traffic)
            self.assertGreaterEqual(exact.min()+1.e-6,b["collision"]["raw_min_m"])
            self.assertEqual(len(i),b["collision"]["raw_box_pairs"])
            self.assertEqual(b["collision"]["uncertified_intervals"],0)
            self.assertGreater(b["collision"]["fore"]["m"],2.)
            self.assertGreater(b["collision"]["aft"]["m"],2.)
            self.assertTrue(b["geometry_pass"])

    def test_ttc_exit_and_unobserved(self):
        ego = np.array([[0.,0.,0.,4.,2.],[0.,0.,0.,4.,2.]])
        other = np.array([[[8.,0.,0.,4.,2.]]*3,[[6.,0.,0.,4.,2.],[6.,2.,0.,4.,2.],[np.nan]*5]])
        projected = lane.constant_velocity_ttc(ego, other, np.array([0.,1.]))
        self.assertAlmostEqual(projected[0,0],2.)
        self.assertTrue(np.isinf(projected[0,1:]).all())

    def test_midpoint_collision_between_clear_frames(self):
        ego = np.array([[0.,0.,0.,2.,1.],[0.,0.,0.,2.,1.]])
        crossed = ego + np.array([[-4.,0.,0.,0.,0.],[4.,0.,0.,0.,0.]])
        self.assertTrue((lane.g.sat(ego, crossed) > 0).all())
        self.assertLess(lane.g.swept(ego, crossed, lane.BINS)[0].min(),0.)


if __name__ == "__main__":
    unittest.main()

