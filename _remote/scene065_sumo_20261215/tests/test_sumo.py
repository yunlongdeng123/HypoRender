"""Integration tests run against actual Eclipse SUMO, including external control."""
import json, math, tempfile, unittest
from pathlib import Path
from dataclasses import FrozenInstanceError
from engine.world import Scene, World, api, config, expand
from engine.bridge import SensorLoop
from agents.ego import Command


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()
        cls.cfg = config()
        cls.cases = {c["id"]: expand(cls.cfg, c) for c in cls.cfg["cases"]}
        cls.dir = tempfile.TemporaryDirectory(dir=".tools")
        cls.out = Path(cls.dir.name)
        cls.scene.network(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def world(self, name, **opts):
        return World(self.scene, self.cases[name], self.out, **opts)

    def test_version_and_identity(self):
        self.assertEqual(api.getVersion()[1], "SUMO 1.29.0")
        self.assertEqual(set(self.scene.raw[175]), {"a3", "a9", "a20", "a0", "ego"})
        self.assertNotIn("a0", self.scene.raw[5])
        self.assertEqual(self.scene.raw[175]["a0"]["track_id"], "09WpZ3p-KpMBXDnhMFEY4w")
        with self.world("five_raw") as w:
            for n, b in w.frames[0]["cars"].items():
                ref = self.scene.raw[175][n]
                self.assertLess(abs(b["x"] - ref["x"]), 0.001)
                self.assertLess(abs(b["y"] - ref["y"]), 0.25)
                self.assertEqual(b["lane"], ref["lane"])
                self.assertAlmostEqual(b["length"], ref["length"])
                self.assertEqual(api.vehicle.getSpeedMode(n), 31)
                self.assertEqual(api.vehicle.getLaneChangeMode(n), 1536 if n == "a3" else 512)

    def test_observation_bus(self):
        with self.world("yield") as w:
            for _ in range(15):
                w.step()
            self.assertEqual(w.steps[-1]["observation"]["observed_t"], 1.1)
            self.assertTrue(w.steps[-1]["observation"]["indicator"])
            self.assertAlmostEqual(w.frames[-1]["cars"]["ego"]["v"], 4.38)
            self.assertFalse(any("a9" in x["commands"] or "a0" in x["commands"] for x in w.steps))

    def test_restore_and_detect_divergence(self):
        with self.world("yield") as w:
            for _ in range(38):
                w.step()
            marker = json.loads(json.dumps(w.snapshot()))
            trace = w.run()
        with self.world("yield") as w:
            self.assertEqual(w.restore(marker).run(), trace)
        with self.world("mask") as w:
            with self.assertRaises(ValueError):
                w.restore(marker)

    def test_single_native_clock(self):
        with self.world("yield") as w:
            with self.assertRaises(RuntimeError):
                with self.world("hard"):
                    pass
            self.assertEqual(w.step()["t"], 0.1)
        self.assertFalse(api.isLoaded())

    def test_planar_state(self):
        with self.world("yield") as w:
            w.step()
            state = w.state()
            theta = self.scene.road.meta["rotation_rad"]
            origin = complex(*self.scene.road.meta["origin"])
            for b in state.objects:
                ref = w.frames[-1]["cars"][b.name]
                self.assertAlmostEqual(
                    (complex(b.x, b.y) - origin) / complex(math.cos(theta), math.sin(theta)),
                    complex(ref["x"], ref["y"]),
                )
            with self.assertRaises(FrozenInstanceError):
                state.objects[0].x = 0

    def test_adapter_contract(self):
        # A deterministic interface probe, no RGB or learned model.
        history = []

        def render(state):
            history.append(state.t)
            return state.t

        def plan(timestamp):
            return 4.5 - (timestamp + 0.1)

        def track(target, ego):
            self.assertEqual(ego.name, "ego")
            return target

        with self.world("native", sensor_loop=SensorLoop(render, plan, track)) as w:
            for _ in range(4):
                w.step()
            self.assertEqual(history, [0.0, 0.1, 0.2, 0.3])
            self.assertAlmostEqual(w.frames[-1]["cars"]["ego"]["v"], 4.1)
            self.assertEqual(w.steps[0]["commands"], {"ego": {"speed": 4.4}})

    def test_invalid_target_and_clock(self):
        class Invalid:
            def decide(self, obs):
                return Command(float("nan"), "invalid")

        with self.world("yield", driver=Invalid()) as w:
            with self.assertRaises(ValueError):
                w.step()
        with self.assertRaises(ValueError):
            expand(self.cfg, dict(id="x", base="merge", request=1.02))

    def test_safety_limits(self):
        class Excessive:
            def decide(self, obs):
                return Command(30.0, "limit probe")

        with self.world("native", driver=Excessive()) as w:
            self.assertAlmostEqual(w.step()["cars"]["ego"]["v"], 4.5)
            self.assertEqual(w.steps[-1]["commands"]["ego"]["speed"], 30.0)

    def test_signal_and_executed_lane_change(self):
        with self.world("hold") as w:
            r = w.run()
        self.assertEqual(sum("target_lane" in s["commands"].get("a3", {}) for s in r["steps"]), 1)
        self.assertTrue(all(f["signal"] for f in r["frames"][11:41]))
        self.assertTrue(all(f["cars"]["a3"]["sumo_lane"] == "waymo_0" for f in r["frames"]))

    def test_terminal_time(self):
        from engine.world import contact_frame
        from engine.contact import sweep
        from copy import deepcopy

        with self.world("still") as w:
            start = deepcopy(w.frames[0])
            end = deepcopy(start)
            end["t"] = 0.1
            for f in (start, end):
                for b in f["cars"].values():
                    b.update(y=3.26, yaw=0.0)
            first = start["cars"]
            excess = (
                first["a20"]["x"]
                - first["a9"]["x"]
                - (first["a20"]["length"] + first["a9"]["length"]) / 2
            )
            end["cars"]["a9"]["x"] += 2 * excess
            hit = sweep(first, end["cars"], 0.1)
            self.assertAlmostEqual(hit["t"], 0.05)
            stop = contact_frame(w.scene.road, start, end, hit)
            self.assertAlmostEqual(stop["cars"]["a9"]["x"], first["a9"]["x"] + excess)
            self.assertEqual(stop["phase"], "接触终止")

    def test_original_four(self):
        with self.world("still") as w:
            r = w.run()
        self.assertEqual(len(r["frames"]), 201)
        self.assertLess(max(q["s"] for f in r["frames"] for q in f["cars"].values()), 0.01)


if __name__ == "__main__":
    unittest.main()
