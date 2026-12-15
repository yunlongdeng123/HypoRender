"""CPU geometry and sparse-depth tests for the steering renderer."""
import unittest

import numpy as np

from lane_render import PROG, Route, camera_poses, edit_pose, road_check, translation


class SteeringTest(unittest.TestCase):
    def test_turn_about_axle_preserves_all_exposure_extrinsics(self):
        old = translation([2000., 3000., 4.])
        # The original rig need not be horizontal.
        a = .03
        old[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        shift = np.array([.5, -1., 0.])
        new = edit_pose(old, dict(ego_delta_map_m=shift, ego_delta_yaw_rad=np.pi/2))
        rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        cameras = np.stack([old @ translation([2., side, 1.]) for side in (1., 0., -1.)])
        offsets = np.array([.5, .2, .1]), np.array([-.5, .2, .4])
        views, delta, error = camera_poses(old, new, cameras, *offsets)
        self.assertLess(error, 1e-9)
        for src, dst in zip(cameras, views):
            expected = old[:3, 3] + shift + rot @ (src[:3, 3] - old[:3, 3])
            np.testing.assert_allclose(dst[:3, 3], expected, rtol=0, atol=1e-9)
            np.testing.assert_allclose(dst[:3, :3], rot @ src[:3, :3], rtol=0, atol=1e-9)
            basis = translation(offsets[1]-offsets[0])
            np.testing.assert_allclose(delta @ basis @ src, basis @ dst, rtol=0, atol=1e-9)
            self.assertGreater(np.linalg.norm(src[:3, 3] + shift - dst[:3, 3]), 1.)

    def test_identity_and_invalid_inputs(self):
        eye = np.eye(4)
        views = np.stack([eye]*3)
        new, delta, error = camera_poses(eye, eye, views, np.zeros(3), np.ones(3))
        np.testing.assert_array_equal(new, views)
        np.testing.assert_array_equal(delta, eye)
        self.assertEqual(error, 0)
        with self.assertRaises(ValueError):
            camera_poses(eye, eye, views[:2], np.zeros(3), np.ones(3))
        with self.assertRaises(ValueError):
            edit_pose(eye, dict(ego_delta_map_m=[0, 0, 1], ego_delta_yaw_rad=0.))
        with self.assertRaises(ValueError):
            edit_pose(eye, dict(ego_delta_map_m=[0, 0, 0], ego_delta_yaw_rad=np.nan))

    def test_sparse_road_depth_uses_nearest_static_return(self):
        shape = (320, 480)
        view = dict(owner=np.zeros(shape), alpha=np.ones(shape), depth=np.full(shape, 7.),
                    rgb=np.full((*shape, 3), 90), T_map_camera=np.eye(4),
                    K=np.array([[100., 0., 240.], [0., 100., 200.], [0., 0., 1.]]))
        view["owner"][200, 250] = 4
        points = np.array([[0, 0, 10], [0, 0, 6.5], [1, 0, 10], [0, 0, -4]])
        result = road_check(view, points)
        self.assertEqual((result["projected"], result["supported"]), (2, 1))
        self.assertEqual(result["depth_abs_p50_p90_m"], [.5, .5])

    def test_real_route_when_present(self):
        p = PROG.parents[2]/"deliverables/research/scene065_edit_20261213/progressive/gpu/checks/tri_lane_change.json"
        if not p.exists():
            self.skipTest("Optional local trajectory receipt absent")
        route = Route(p)
        self.assertEqual(len(route.states), 398)
        self.assertLess(max(e for _, _, e in route.states.values()), 1e-8)
        old = route.original[72][1]
        new = route.states["right_merge", 72][0][1]
        step = route.plan["branches"]["right_merge"]["rows"][72]["ego_delta_map_m"]
        self.assertGreater(np.linalg.norm(new[:3, 3] - old[:3, 3] - step), .3)


if __name__ == "__main__":
    unittest.main()
