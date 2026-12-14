"""Small deterministic tests of the online boundary; no model or network."""
import unittest
from types import SimpleNamespace

import numpy as np

from motion_proj.hyporender.experiment import equal_prefix
from motion_proj.hyporender.loop import CAMERAS, CHECKPOINT, ClosedLoop, observe
from motion_proj.hyporender.state import Snapshot


def frame(raw=70):
    actors = {key: dict(track_id=key + "-track", kind=1, dims=[4, 2, 1.5],
                        pose=np.eye(4), active=True, source="log") for key in ("a3", "a9")}
    return dict(raw=raw, time_s=.1*(raw-70), ego_pose=np.eye(4), actors=actors,
                speed_mps=2., metrics=dict(collision=False, occupied_centres=2))


def snapshot(data, step=0):
    return Snapshot.capture(data, branch="test", step=step)


class Native:
    causal, offline_only, source = True, False, "s1_35k_cpu"

    def render(self, state, ref):
        return {k: dict(raw=state.raw, checkpoint=CHECKPOINT, exposure_s=1. + j * .01,
                        T_map_camera=np.eye(4), K=np.eye(3),
                        rgb=np.zeros((320,480,3), np.uint8), owner=np.zeros((320,480), np.uint8),
                        depth=np.ones((320,480), np.float32), alpha=np.ones((320,480), np.float32),
                        owner_ids={"a3": 4, "a9": 10}, physics_only=(), unavailable=())
                for j,k in enumerate(CAMERAS)}


class BoundaryTests(unittest.TestCase):
    def test_copies_actor_arrays_and_hashes_by_world_content(self):
        d = frame()
        s = snapshot(d)
        d["actors"] = dict(reversed(list(d["actors"].items())))
        other = Snapshot.capture(d, branch="counterfactual", step=0)
        self.assertEqual(s.digest, other.digest)
        self.assertNotEqual(s.state_id, other.state_id)
        d["actors"]["a9"]["pose"][0, 3] = 17.
        self.assertEqual(s.actors["a9"].pose[0,3], 0)
        self.assertNotEqual(s.digest, snapshot(d).digest)
        with self.assertRaises(ValueError):
            s.ego_pose.setflags(write=True)
        with self.assertRaises(ValueError):
            s.actors["a9"].pose.setflags(write=True)
        with self.assertRaises(TypeError):
            s.actors["a3"] = None

    def test_rejects_bad_roster_and_transforms(self):
        for update in ({"source": "future"}, {"track_id": "a3-track"},
                       {"active": False}, {"dims": [2, 3, np.inf]},
                       {"pose": np.diag([-1, 1, 1, 1])}, {"pose": None}):
            d = frame()
            d["actors"]["a9"].update(update)
            with self.assertRaisesRegex(ValueError, "raw070 a9"):
                snapshot(d)
        d = frame()
        d["actors"].pop("a9")
        with self.assertRaisesRegex(ValueError, "incomplete roster"):
            observe(Native(), snapshot(d), snapshot(frame()))
        d = frame()
        d["actors"]["a9"]["pose"][0,3] = 1.
        with self.assertRaisesRegex(ValueError, "invalid binding"):
            observe(Native(), snapshot(d), snapshot(frame()))

    def test_only_pixels_and_current_speed_reach_driver(self):
        world = SimpleNamespace(reset=frame, reference=frame, step=lambda a,s: frame(71))
        loop = ClosedLoop(world, Native(), None)
        loop.reset("branch")
        ob = loop.query()
        def act(images, speed):
            self.assertEqual(set(images), set(CAMERAS))
            self.assertTrue(all(x.dtype == np.uint8 and x.shape==(320,480,3) for x in images.values()))
            self.assertEqual(speed, 2.)
            images["front"].fill(66)
            return dict(acceleration=1., steering=0.)
        cmd = ob.act(SimpleNamespace(act=act))
        self.assertFalse(ob.views["front"]["rgb"].any())
        self.assertEqual(loop.query().audit(), ob.audit())
        self.assertEqual(loop.step(ob, cmd).raw, 71)
        with self.assertRaisesRegex(ValueError, "Stale"):
            loop.step(ob, cmd)
        loop.reset("branch")
        with self.assertRaisesRegex(ValueError, "Stale"):
            loop.step(ob, cmd)

    def test_rejects_offline_bad_time_and_inactive_owner(self):
        ref = snapshot(frame())
        for field, value in (("causal", False), ("offline_only", True), ("source", "recam")):
            r = Native()
            setattr(r,field,value)
            with self.assertRaisesRegex(ValueError, "native S1"):
                observe(r,ref,ref)
        with self.assertRaisesRegex(ValueError, "reference time"):
            observe(Native(),ref,snapshot(frame(71),1))
        d = frame()
        d["actors"]["a3"].update(active=False, source="intervention")
        r = Native()
        views = r.render(ref,ref)
        r.render = lambda *_: views
        views["front"]["owner"][0,0] = 4
        with self.assertRaisesRegex(ValueError, "inactive owner"):
            observe(r, snapshot(d), ref)
        views.pop("front_left")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            observe(r, snapshot(d), ref)

    def test_future_intervention_cannot_change_common_prefix(self):
        first = [dict(digest="1", views={"front":"a"}, decision=0), dict(digest="2")]
        other = [dict(first[0]), dict(digest="different")]
        equal_prefix(first, other, 0)
        other[0]["views"] = {"front":"b"}
        with self.assertRaisesRegex(ValueError, "views"):
            equal_prefix(first,other,0)


if __name__ == "__main__":
    unittest.main()
