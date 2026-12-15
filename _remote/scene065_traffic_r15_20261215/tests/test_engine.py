"""Regression tests for the shipped traffic contract."""
import json, unittest
from engine import Simulator, config, compare
from engine.road import Road, MAP, MAP_SHA, checked, interpolate
from engine.world import curve
from evaluation.run import simulate, corners


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = Road()
        cls.cfg = config()
        cls.cases = {c["id"]: c for c in simulate(cls.road, cls.cfg)}

    def new(self, **kwargs):
        return Simulator.load(road=self.road, cfg=self.cfg, **kwargs)

    def test_history_cutoff_and_identities(self):
        history = checked(MAP, MAP_SHA)["frames"][:6]
        truncated = Road(frames=history + [{"raw": 6, "boxes": None, "ego": None}])
        self.assertEqual(self.road.meta, truncated.meta)
        self.assertEqual(self.new().run(), Simulator(truncated, self.cfg).run())
        self.assertEqual(self.road.actors["a3"]["track_id"], "FDoqPvKui7wiOzIdTqqYiw")
        self.assertEqual(self.road.actors["a9"]["track_id"], "NTjq-OhZ_97OMJ4xwJAxXg")
        self.assertEqual(
            [self.new().current["cars"][n]["lane"] for n in ("a3", "ego", "a9")], [186, 182, 182]
        )

    def test_serialized_restart(self):
        for k in (0, 11, 16, 31, 34, 35, 52, 69, 80):
            w = self.new()
            w.run(k / 10)
            saved = json.loads(json.dumps(w.snapshot()))
            expected = w.run()
            copy = self.new().restore(saved)
            self.assertEqual(copy.run(), expected)
            self.assertEqual(copy.snapshot(), w.snapshot())

    def test_isolation_and_validation(self):
        w = self.new()
        old = w.snapshot()
        alt = w.fork().intervene(cooperation=0.0)
        alt.run(3.0)
        self.assertEqual(w.snapshot(), old)
        with self.assertRaises(ValueError):
            alt.intervene(rolling=True)
        with self.assertRaises(ValueError):
            self.new(initial={"rear_gap": 6.0}).restore(old)
        with self.assertRaises(ValueError):
            w.intervene(lock="a3", ref_signal=[True])
        with self.assertRaises(ValueError):
            w.intervene(time=1)
        with self.assertRaises(ValueError):
            w.intervene(observation_steps=-1)
        with self.assertRaises(ValueError):
            w.run(0.05)

    def test_synchronous(self):
        for plan in ({}, {"mask": True}, {"lock": "ego"}, {"rolling": True}, {"observation_steps": 0}):
            a = self.new().intervene(**plan)
            b = a.fork()
            b.order.reverse()
            self.assertEqual(a.run(), b.run())
        b = self.new()
        b.order[-1] = "a3"
        with self.assertRaises(ValueError):
            b.step()

    def test_branch_prefix_and_direct_response(self):
        a = self.cases["yield"]
        b = self.cases["keep"]
        self.assertEqual(a["key"], b["key"])
        self.assertEqual({k for k in a["plan"] if a["plan"][k] != b["plan"][k]}, {"cooperation"})
        self.assertEqual(a["steps"][:14], b["steps"][:14])
        for p, q in zip(a["frames"][:15], b["frames"][:15]):
            self.assertEqual(p["cars"], q["cars"])
        self.assertEqual(
            [s["actions"]["a3"]["phase"] for s in a["steps"][:34]],
            [s["actions"]["a3"]["phase"] for s in b["steps"][:34]],
        )
        d = compare(a, b)
        self.assertEqual(d["ego"]["x"]["first"], 1.5)
        self.assertEqual(d["a3"]["y"]["first"], 3.5)
        self.assertTrue(all(e["peak"] == 0 for e in d["a9"].values()))
        self.assertEqual((a["outcome"], b["outcome"]), ("完成", "放弃"))

    def test_signal_and_actuation_block(self):
        base = self.cases["yield"]
        for name in ("silent", "mask", "freeze", "keep"):
            r = self.cases[name]
            self.assertTrue(
                all(f["cars"]["ego"]["v"] == 4.5 and f["progress"] == 0 for f in r["frames"])
            )
        m = self.cases["mask"]
        self.assertTrue(m["frames"][11]["signal"])
        self.assertFalse(m["steps"][14]["observed"]["signal"])
        self.assertEqual(
            m["steps"][14]["observed"]["objects"], base["steps"][14]["observed"]["objects"]
        )
        self.assertLess(self.cases["freeze"]["steps"][14]["actions"]["ego"]["proposed"], 0.0)
        self.assertEqual(self.cases["freeze"]["outcome"], "放弃")
        self.assertEqual(self.cases["silent"]["outcome"], "未请求")

    def test_matched_signal_with_lateral_veto(self):
        a, b = self.cases["yield"], self.cases["veto"]
        self.assertEqual([f["signal"] for f in a["frames"]], [f["signal"] for f in b["frames"]])
        self.assertTrue(all(f["progress"] == 0 for f in b["frames"]))
        self.assertEqual(
            [s["actions"]["ego"] for s in a["steps"][:41]],
            [s["actions"]["ego"] for s in b["steps"][:41]],
        )
        self.assertEqual(compare(a, b)["ego"]["x"]["first"], 4.2)
        self.assertEqual(a["steps"][41]["actions"]["ego"]["reason"], "lateral")
        self.assertGreater(a["steps"][41]["observed"]["objects"]["a3"]["y"], 0.02)

    def test_feasibility_controls(self):
        for case in ("open", "tight"):
            a, b = self.cases[case], self.cases[case + "_keep"]
            self.assertEqual(a["frames"][0]["cars"], b["frames"][0]["cars"])
            self.assertTrue(all(x["cars"] == y["cars"] for x, y in zip(a["frames"], b["frames"])))
            self.assertTrue(all(f["cars"]["ego"]["v"] == 4.5 for f in a["frames"]))
            self.assertEqual(a["outcome"], "完成" if case == "open" else "放弃")
        self.assertEqual(self.cases["anchor"]["merge_t"], 1.0)
        self.assertAlmostEqual(self.cases["anchor"]["frames"][0]["rear"], 39.56545546, places=6)

    def test_local_preview_and_clock(self):
        for n, d in [("d0", 0), ("yield", 3), ("d6", 6)]:
            run = self.cases[n]
            first = next(s for s in run["steps"] if s["actions"]["ego"]["accel"] < 0)
            self.assertEqual(first["observed"]["t"], 1.1)
            self.assertEqual(first["k"], 11 + d)
            self.assertAlmostEqual(run["merge_t"], first["t"] + 2)
            self.assertEqual(run["outcome"], "完成")
        self.assertEqual(self.cases["rolling"]["outcome"], "放弃")
        self.assertAlmostEqual(self.cases["rolling"]["frames"][40]["rear"], 4.179)
        self.assertGreater(self.cases["rolling"]["frames"][-1]["rear"], 4.43)

    def test_curve_continuity_and_final_footprint(self):
        self.assertEqual(curve(0, 3.5, 3.2), (0.0, 0.0, 0.0))
        self.assertEqual(curve(3.5, 3.5, 3.2), (1.0, 0.0, 0.0))
        for case in self.cases.values():
            if case["merge_t"] is None:
                continue
            frames = case["frames"]
            f = next(f for f in frames if f["phase"] == "完成")
            self.assertAlmostEqual(f["t"] - case["merge_t"], 3.5)
            left, right = self.road.xy["34"], self.road.xy["46"]
            for x, y in corners(f["cars"]["a3"]):
                self.assertTrue(interpolate(right, x) < y < interpolate(left, x))
            for a, b in zip(frames, frames[1:]):
                self.assertTrue(0 <= b["cars"]["a3"]["y"] - a["cars"]["a3"]["y"] < 0.18)
            self.assertEqual(f["cars"]["a3"]["yaw"], 0.0)
            self.assertEqual(f["cars"]["a3"]["vy"], 0.0)

    def test_first_touch_stops_and_restores(self):
        w = self.new()
        cars = w.current["cars"]
        leader = cars["a9"]
        rear = cars["ego"]
        rear.update(x=leader["x"] - (leader["length"] + rear["length"]) / 2 - 0.20, vx=8.5, v=8.5)
        hit = w.run()
        self.assertEqual(len(hit["steps"]), 1)
        self.assertAlmostEqual(hit["contact"]["t"], 0.05)
        self.assertAlmostEqual(w.current["t"], 0.05)
        self.assertEqual(hit["contact"]["pair"], ["a9", "ego"])
        with self.assertRaises(RuntimeError):
            w.step()
        self.assertEqual(w.fork().run()["steps"], [])


if __name__ == "__main__":
    unittest.main()
