"""Reproducibility, causal separation and API tests on the pinned remote scene."""
import gzip
import json
import unittest

from engine import Simulator, compare
from engine.geometry import Road, TRACKS
from engine.world import digest, integrate
from evaluation.measure import audit_pair, measurements


class TestSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = Road()
        cls.world = Simulator.load("scene065", raw=175, road=cls.road)

    def test_public_profiles(self):
        for action, letter in zip(("hold", "slow_start", "normal_start", "hard_brake"), "ABCD"):
            self.assertEqual(self.world.fork().intervene("a20", action).selected, letter)

    def test_advance_to_stop(self):
        self.assertEqual(integrate(1.0, 0.5, -10.0, 0.1), (1.0125, 0.0))
        self.assertEqual(integrate(4.0, 0.0, -4.5, 0.1), (4.0, 0.0))

    def test_api_invalid_inputs(self):
        x = self.world.fork()
        before = x.snapshot()
        for n, act in [("a9", "A"), ("a20", "invalid")]:
            with self.assertRaises(ValueError):
                x.intervene(n, act)
        with self.assertRaises(ValueError):
            x.run(0.035)
        with self.assertRaises(ValueError):
            x.restore(Simulator(road=self.road, rear=True).snapshot())
        self.assertEqual(before, x.snapshot())
        x.order.append("a9")
        with self.assertRaises(ValueError):
            x.step()
        self.assertEqual(before, x.snapshot())

    def test_fork_during_motion(self):
        m = self.world.fork().intervene("a20", "C")
        m.run(7.0)
        pre = m.snapshot()
        c = m.fork(pre)
        d = m.fork(pre).intervene("a20", "D")
        delta = compare(c.run(), d.run())
        self.assertEqual([x["first_action"] for x in delta.values()], [7.0, 7.4, 7.8])
        self.assertEqual([x["first_motion"] for x in delta.values()], [7.1, 7.5, 7.9])
        self.assertEqual(m.snapshot(), pre)
        pre["values"]["a9"]["s"] = 1e4
        self.assertLess(m.values["a9"]["s"], 20.0)

    def test_stationary_and_stop(self):
        for scenario, expected in [("A", 0), ("B", 9.0), ("C", 18.0), ("D", 15.9)]:
            result = self.world.fork().intervene("a20", scenario).run()
            self.assertIsNone(result["contact"])
            m = measurements(result)
            self.assertAlmostEqual(m["a20"]["progress_m"], expected, places=8)
            if scenario == "A":
                self.assertTrue(all(x["progress_m"] == 0 for x in m.values()))
            else:
                times = [x["start_s"] for x in m.values()]
                self.assertTrue(times[0] < times[1] < times[2])
                self.assertTrue(all(x["stop_s"] <= 19.5 for x in m.values()))

    def test_delay_and_block(self):
        for d in [0, 3, 6]:
            w = Simulator(road=self.road, ego_delay=d)
            c, h = [w.fork().intervene("a20", p).run() for p in "CD"]
            self.assertEqual(audit_pair(c, h)["ego"]["first_action"], (75 + d) / 10)
            ref = w.fork().intervene("a20", "D").lock_reference("a9", c).run()
            self.assertEqual(
                [x["cars"]["ego"] for x in c["frames"]], [x["cars"]["ego"] for x in ref["frames"]]
            )
            self.assertEqual(
                [x["commands"]["ego"] for x in c["steps"]], [x["commands"]["ego"] for x in ref["steps"]]
            )

    def test_saved_memory_and_random_stream(self):
        for step in [11, 17, 39, 73, 76, 120, 175]:
            w = self.world.fork().intervene("a20", "D")
            w.run(step / 10)
            before = w.snapshot()
            restored = Simulator(road=self.road).restore(json.loads(json.dumps(before)))
            self.assertEqual(w.rng.random(), restored.rng.random())
            self.assertEqual(w.run(), restored.run())
            self.assertEqual(w.snapshot(), restored.snapshot())

    def test_truncated_and_poisoned_future(self):
        frames = json.loads(gzip.decompress(TRACKS.read_bytes()))["frames"]
        base = self.world.fork().intervene("a20", "D").run()
        prefix = frames[:176]
        corrupted = prefix + [{"raw": k, "boxes": None, "ego": "forbidden"} for k in range(176, 199)]
        for input_frames in (prefix, corrupted):
            r = Road(frames=input_frames)
            self.assertEqual(r.meta, self.road.meta)
            self.assertEqual(base, Simulator(road=r).intervene("a20", "D").run())

    def test_prefix_future_event_and_order(self):
        w = self.world.fork().intervene("a20", "C")
        c = w.fork().run()
        w.order.reverse()
        self.assertEqual(digest(c), digest(w.run()))
        for i in (1, 16, 38, 70, 131):
            q = self.world.fork().intervene("a20", "C")
            self.assertEqual(c["frames"][: i + 1], q.run(i / 10)["frames"])
        before = self.world.fork().intervene("a20", "D").run(7.0)
        self.assertEqual(before["frames"], c["frames"][:71])
        self.assertEqual(before["steps"], c["steps"][:70])

    def test_terminal_contact(self):
        # Synthetic high-speed follower fixture. The physical chain must stop mid-step.
        m = self.world.fork()
        m.values["a9"]["v"] = 50.0
        r = m.run()
        hit = r["contact"]
        self.assertEqual(hit["pair"], ["a20", "a9"])
        self.assertFalse(hit["initial"])
        self.assertAlmostEqual(hit["t"], 0.073269, places=5)
        self.assertEqual(r["frames"][-1]["t"], hit["t"])
        self.assertEqual(len(r["steps"]), 1)
        with self.assertRaises(RuntimeError):
            m.step()
        m = self.world.fork()
        m.values["a9"]["s"] = 4.0
        m.step()
        self.assertTrue(m.contact["initial"])
        self.assertEqual(m.t, 0.0)

    def test_rear_reference(self):
        w = Simulator(road=self.road, rear=True)
        c = w.fork().intervene("a20", "C").run()
        d = w.fork().intervene("a20", "D").run()
        fixed = w.fork().intervene("a20", "D").lock_reference("a0", c).run()
        self.assertEqual(compare(c, d)["a0"]["first_action"], 8.2)
        self.assertEqual(compare(c, fixed)["a0"]["max_position_delta_m"], 0.0)
        self.assertGreater(measurements(d)["a0"]["min_gap_m"], measurements(fixed)["a0"]["min_gap_m"])
        self.assertTrue(
            all(x["cars"]["ego"] == y["cars"]["ego"] for x, y in zip(d["frames"], fixed["frames"]))
        )


if __name__ == "__main__":
    unittest.main()
