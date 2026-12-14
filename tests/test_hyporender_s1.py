"""Independent transform and worker lifecycle checks, no scene payload needed."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from motion_proj.hyporender.s1 import CAMERAS, S1Renderer, _load_cpu


def pose(x, y, z=0., yaw=0.):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0., x], [s, c, 0., y], [0., 0., 1., z], [0., 0., 0., 1.]])


def vehicle(name, x, active=True):
    return NS(track_id="ID" + name, pose=pose(x, 20), active=active, kind=1)


def snapshot(i):
    return NS(raw=i, ego_pose=pose(5, 10),
              actors={a: vehicle(a, x) for a, x in (("a0", 1), ("a3", 6), ("a9", 12), ("a20", 17))})


class Rasterizer:
    """Capture exactly what the native joint geometry and shadow query would receive."""

    def __init__(self, K):
        self.K = K.copy()
        self.K[:2, 2] -= .5
        self._shadows = NS(_constants=Mock())

    def render(self, delta, motions, removed):
        self.args = delta, motions, removed
        return dict(owner=np.array([[0]], dtype=np.uint8))


class S1Test(unittest.TestCase):
    def setUp(self):
        s = self.s = S1Renderer.__new__(S1Renderer)
        s._cache, s._retain, s._views = {}, True, {}
        s.owners = {"a3": 4, "a9": 10, "a20": 21}
        s.aliases = {a: "ID" + a for a in snapshot(70).actors}
        s._offsets = np.zeros((199, 3))
        s._offsets[70], s._offsets[71] = [1, 2, .25], [-4, .7, -2]
        self.raw = pose(100, 90, 3, .3)
        for k, name in enumerate(CAMERAS):
            for i in (70, 71):
                s._views[i, "CAM_" + name.upper()] = {
                    "K": np.diag([100. + k, 110., 1.]), "timestamp_s": i * .1 + k * .01,
                    "T_source_world_from_camera": self.raw}
        self.loads = []
        s._cpu = NS(Timed=self.timed)
        self.addCleanup(s.close)

    def timed(self, k):
        i = 71
        K = self.s._views[i, "CAM_" + CAMERAS[k].upper()]["K"]
        data = dict(camera={raw: pose(1, 2, .25) @ self.raw for raw in (70, 71)},
                    tags=[4, 10, 21], active=np.ones((199, 3), bool),
                    rotation=np.tile(np.eye(3), (199, 3, 1, 1)), position=np.zeros((199, 3, 3)))
        data["position"][i, 1] = [3., 2., 1.]
        data["rotation"][i, 1] = pose(0, 0, yaw=.6)[:3, :3]
        t = NS(data=data, b=Rasterizer(K), inverse=np.linalg.inv(data["camera"][70]),
               start=pose(9, -3, 1., -.1), r0=np.tile(np.eye(3), (3, 1, 1)), p0=np.zeros((3, 3)))
        self.loads.append(t)
        return t

    def test_composed_rotation_translation_and_deletion(self):
        ref, state = snapshot(71), snapshot(71)
        state.ego_pose = pose(6, 12, .4, .2)
        state.actors["a9"].pose = pose(13, 19, 1., .4)
        state.actors["a20"].pose = pose(18, 20)
        state.actors["a3"].active = False
        result = self.s.render(state, ref)
        offset = pose(-4, .7, -2)
        to_map = offset @ np.linalg.inv(pose(1, 2, .25))
        for k, name in enumerate(CAMERAS):
            view, t = result[name], self.s._cache[k]
            D, motions, removed = t.b.args
            self.assertEqual(removed, {4})
            self.assertEqual(set(motions), {10, 21})
            # Reconstruct the queried poses in *physical* map coordinates.
            camera = state.ego_pose @ np.linalg.inv(ref.ego_pose) @ offset @ self.raw
            np.testing.assert_allclose(camera, view["T_map_camera"])
            np.testing.assert_allclose(camera, to_map @ D @ t.data["camera"][70])
            original = to_map @ t.start @ pose(3, 2, 1, .6)
            target = state.actors["a9"].pose @ np.linalg.inv(ref.actors["a9"].pose) @ original
            np.testing.assert_allclose(to_map @ motions[10] @ t.start, target, atol=1e-12)
            np.testing.assert_allclose(motions[21], pose(1, 0), atol=1e-12)
            np.testing.assert_array_equal(view["K"], t.b.K)
            self.assertAlmostEqual(view["exposure_s"], 7.1 + k * .01)
            self.assertEqual(view["physics_only"], ("a0",))
        self.s.render(ref, ref)
        self.assertEqual(len(self.loads), 3)
        for t in self.loads:
            self.assertEqual(t.b.args[2], set())
            np.testing.assert_allclose(t.b.args[1][10] @ t.start,
                                       t.start @ pose(3, 2, 1, .6), atol=1e-12)
            for tag in (4, 21):
                np.testing.assert_allclose(t.b.args[1].get(tag, np.eye(4)), np.eye(4), atol=1e-12)

    def test_unavailable_is_not_physical_deletion(self):
        ref = snapshot(70)
        self.s.render(ref, ref)
        self.s._cache[1].data["active"][70, 0] = False
        out = self.s.render(ref, ref)
        self.assertTrue(ref.actors["a3"].active)
        self.assertEqual(out["front"]["unavailable"], ("a3",))
        self.assertEqual(out["front"]["physics_only"], ("a0", "a3"))
        self.assertEqual(out["front_right"]["physics_only"], ("a0",))
        self.assertEqual(self.s._cache[1].b.args[2], {4})
        self.assertEqual(self.s._cache[2].b.args[2], set())

    def test_serial_mode_releases_shadow_cache(self):
        self.s._retain = False
        state = snapshot(70)
        self.s.render(state, state)
        self.assertEqual(len(self.loads), 3)
        self.assertEqual(self.s._cache, {})
        for t in self.loads:
            t.b._shadows._constants.cache_clear.assert_called_once()
            np.testing.assert_array_equal(t.b.args[0], np.eye(4))
            self.assertEqual(t.b.args[1], {})

    def test_malformed_requests_fail_before_loading(self):
        state, ref = snapshot(71), snapshot(70)
        with self.assertRaises(ValueError):
            self.s.render(state, ref)
        state.raw = 70
        state.actors["a9"].track_id = "IDa3"
        with self.assertRaises(ValueError):
            self.s.render(state, ref)
        del state.actors["a9"]
        with self.assertRaises(ValueError):
            self.s.render(state, ref)
        self.assertFalse(self.loads)
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaises(RuntimeError):
                _load_cpu(None)
