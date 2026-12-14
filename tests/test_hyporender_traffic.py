"""Adapter contract checks. No models, remote processes or experiment writes."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from motion_proj.hyporender import traffic


class RecordingWorld:
    """Test double for the external API. Only records calls, no simulation."""

    def __init__(self):
        self.roles = ("rear", "A9", "A3")
        self.mapping = {"lead": 10, "side": 4}
        self.P = SimpleNamespace(deleted=set(), data={"track_indices":
                                 {"rear-id": 6, "lead": 0, "side": 1, "truck": 77, "ped": 14}})
        self.refs = {}
        self.log = {}
        self.calls = []
        for i in [70, 71]:
            self.refs[i] = dict(id="ego", v=2., x=i, y=10., z=1., yaw=0.)
            self.log[i] = {key: dict(id=key, x=i + j, y=10., z=1., yaw=np.pi/2,
                                     type=2 if key == "T14" else 1,
                                     length=4., width=2., height=1.6)
                           for j, key in enumerate((*self.roles, "T77", "T14"))}

    def state(self):
        return dict(raw=self.raw, ego=self.refs[self.raw],
                    agents=list(self.log[self.raw].values()), controlled=self.roles)

    def reset(self):
        self.raw = 70
        self.last = {k: 0. for k in ("ego", *self.roles)}
        self.policies = {k: SimpleNamespace(steer_limit=.5) for k in self.last}
        return self.state()

    def label(self, s, hit=None):
        self.calls.append(("label", [o["id"] for o in s["agents"]]))
        s.update(collision=bool(hit), contact=hit or dict(dynamic_contacts=[]),
                 lead_gap_m=4., rear_gap_m=2., road=dict(drivable=np.bool_(True)),
                 on_lane=True, clearance_m=.01, feasible=not hit,
                 occupied_centres=len(s["agents"]))

    def decision(self, s, matches, case):
        self.calls.append(("decision", [o["id"] for o in s["agents"]]))
        return {k: dict(a=.2, steer=.02, reason="idm") for k in ("ego", *self.roles)}

    def step(self, s, cmd):
        self.command = cmd
        self.raw += 1
        self.calls.append(("swept_destination", list(self.log[self.raw])))
        return self.state(), dict(collision=True, dynamic_contacts=["A9", "T77"])


class TrafficTests(unittest.TestCase):
    def setUp(self):
        self.w = RecordingWorld()
        names = dict(a0="rear-id", a3="side", a9="lead", a20="truck")
        with patch.object(traffic, "_load_world", return_value=(self.w, "rear-id")), \
                patch.object(traffic, "_catalog", return_value=names):
            self.bridge = traffic.StreetWorldBridge(Path("."))

    def test_log_binding_and_snapshot_independence(self):
        ref = self.bridge.reference(70)
        s = self.bridge.reset()
        self.assertEqual(set(s["actors"]), {"a0", "a3", "a9", "a20", "pedestrian_ped"})
        self.assertEqual(s["actors"]["a20"]["source"], "log")
        self.assertEqual(s["actors"]["a9"]["source"], "controller")
        self.assertEqual(ref["actors"]["a9"]["source"], "log")
        np.testing.assert_allclose(ref["actors"]["a9"]["pose"][:3, 0], [0, 1, 0], atol=1e-12)
        s["ego_pose"].fill(0)
        s["actors"]["a3"]["pose"].fill(0)
        self.assertEqual(self.bridge.reference(70)["ego_pose"][0, 3], 70)
        self.assertEqual(self.bridge.reference(70)["actors"]["a3"]["pose"][0, 3], 72)

    def test_ego_override_lead_and_swept_contact(self):
        self.bridge.reset()
        s = self.bridge.step(-1.5, -.02, lead_accel=-3.)
        self.assertEqual((s["raw"], s["time_s"]), (71, .1))
        self.assertEqual((self.w.command["ego"]["a"], self.w.command["ego"]["steer"]), (-1.5, -.02))
        self.assertEqual((self.w.command["A9"]["a"], self.w.command["A9"]["steer"]), (-3., .02))
        self.assertEqual(self.w.command["rear"]["a"], .2)
        self.assertEqual(s["actors"]["a9"]["source"], "intervention")
        self.assertEqual(s["metrics"]["contact"]["dynamic_contacts"], ["a9", "a20"])
        json.dumps(s["metrics"], allow_nan=False)
        with self.assertRaises(RuntimeError):
            self.bridge.step(0., 0.)

    def test_removal_suppresses_control_and_fallback_log_then_restores(self):
        s = self.bridge.reset(remove_a3=True)
        self.assertFalse(s["actors"]["a3"]["active"])
        self.assertTrue(self.bridge.reference(70)["actors"]["a3"]["active"])
        self.assertEqual(self.w.P.deleted, {"side"})
        nxt = self.bridge.step(0., 0.)
        self.assertEqual(nxt["metrics"]["occupied_centres"], 4)
        self.assertNotIn("A3", self.w.command)
        for operation, roster in self.w.calls:
            self.assertNotIn("A3", roster, operation)
        restored = self.bridge.reset()
        self.assertTrue(restored["actors"]["a3"]["active"])
        self.assertEqual(restored["metrics"]["occupied_centres"], 5)
        self.assertFalse(self.w.P.deleted)

    def test_invalid_action_does_not_advance_simulation(self):
        with self.assertRaises(RuntimeError):
            self.bridge.step(0., 0.)
        self.bridge.reset()
        for a, steer, lead in [(float("nan"), 0., None), (0., .05, None), (0., 0., 2.6),
                               (True, .0, 0.), (0., float("inf"), None)]:
            with self.assertRaises(ValueError):
                self.bridge.step(a, steer, lead_accel=lead)
        self.assertEqual(self.w.raw, 70)
        self.assertEqual([k for k, _ in self.w.calls], ["label"])

    def test_pickup_is_controlled_before_reset_and_visible_to_idm(self):
        initial = self.bridge.reset(remove_a3=True, control_a20=True)
        self.assertEqual(initial["actors"]["a20"]["source"], "intervention")
        self.assertEqual(self.bridge.reference(70)["actors"]["a20"]["source"], "log")
        np.testing.assert_array_equal(initial["actors"]["a20"]["pose"],
                                      self.bridge.reference(70)["actors"]["a20"]["pose"])
        self.assertIn("T77", self.w.last)
        self.assertIn("T77", self.w.policies)
        s = self.bridge.step(.3, .01, pickup_accel=1.2)
        self.assertEqual(s["metrics"]["actions"]["a20"],
                         dict(a=1.2, steer=0., reason="intervention"))
        self.assertEqual(s["actors"]["a9"]["source"], "controller")
        self.assertEqual(self.w.command["A9"], dict(a=.2, steer=.02, reason="idm"))
        self.assertNotIn("A3", self.w.command)
        self.assertIn("T77", dict(self.w.calls)["decision"])
        self.assertEqual(self.bridge.reset()["actors"]["a20"]["source"], "log")
        self.assertNotIn("T77", self.w.roles)

    def test_pickup_bounds_and_zero_acceleration_default(self):
        self.bridge.reset()
        with self.assertRaises(ValueError):
            self.bridge.step(0., 0., pickup_accel=1.)
        self.bridge.reset(control_a20=True)
        for invalid in (-4.51, 2.51, float("nan"), True):
            with self.assertRaises(ValueError):
                self.bridge.step(0., 0., pickup_accel=invalid)
        self.assertEqual(self.w.raw, 70)
        self.bridge.step(0., 0., lead_accel=-1.)
        self.assertEqual(self.w.command["T77"], dict(a=0., steer=0., reason="intervention"))
        self.assertEqual(self.w.command["A9"]["a"], -1.)


if __name__ == "__main__":
    unittest.main()
