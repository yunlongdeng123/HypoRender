"""Independent, no-output map and swept-rectangle regression checks."""
import json
import math
import unittest

import numpy as np
from engine.geometry import ORDER, Road, gap


def corners(p):
    x, y = np.array([p["x"], p["y"]])
    u, v = math.cos(p["yaw"]), math.sin(p["yaw"])
    axes = np.array([[u, v], [-v, u]])
    return (
        np.array([x, y])
        + 0.5 * (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [p["length"], p["width"]]) @ axes
    )


def overlaps(a, b):
    """Convex clipping against the four half-planes of a second rectangle."""
    poly = list(corners(a))
    clip = corners(b)
    for p, q in zip(clip, np.roll(clip, -1, axis=0)):
        normal = np.array([p[1] - q[1], q[0] - p[0]])
        out = []
        for i, y in enumerate(poly):
            x = poly[i - 1]
            u, v = (x - p) @ normal, (y - p) @ normal
            if (u >= 0) != (v >= 0):
                out.append(x + (y - x) * (u / (u - v)))
            if v >= 0:
                out.append(y)
        poly = out
    return bool(poly)


class TestRoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = Road()

    def test_anchor_and_history(self):
        m = self.road.meta
        self.assertEqual(m["history_raw"], [165, 175])
        self.assertEqual(m["route"], [182, 135])
        self.assertAlmostEqual(m["origin"][0], 2309.10196, 4)
        self.assertAlmostEqual(m["origin"][1], 1366.89148, 4)
        self.assertEqual(len(set(a["track_id"] for a in m["actors"].values())), 4)
        for name in ORDER:
            a = m["actors"][name]
            self.assertLess(a["max_history_shift_m"], 0.00015)
            self.assertLess(abs(a["history_last_speed_mps"]), 0.0004)
            p = self.road.pose(name, 0.0)
            np.testing.assert_allclose([p["x"], p["y"], p["yaw"]], a["history_xy_yaw"][-1], atol=1e-12)
            self.assertEqual(p["lane"], 182)
        for i, expected in enumerate((3.66335162351, 3.69266578772, 3.36897941898)):
            lead, back = (self.road.pose(name, 0.0) for name in ORDER[i : i + 2])
            axis = np.array([math.cos(back["yaw"]), math.sin(back["yaw"])])
            projection = (corners(lead) @ axis).min() - (corners(back) @ axis).max()
            self.assertAlmostEqual(projection, gap(back, lead), 10)
            self.assertAlmostEqual(projection, expected, 9)

    def test_map_and_route(self):
        r = self.road
        self.assertGreater(len(r.lines), 10)
        json.dumps((r.lines, r.meta), allow_nan=False)
        self.assertTrue(
            {"route", "lane", "edge", "cross", "white", "dash"} <= {l["kind"] for l in r.lines}
        )
        for line in r.lines:
            self.assertGreaterEqual(len(line["points"]), 2)
            self.assertTrue(all(-20 <= x <= 60 and -13 <= y <= 13 for x, y in line["points"]))
        for n in ORDER:
            a = r.meta["actors"][n]
            s = r.meta["route_join_s"] - a["station"]
            p, q = r.pose(n, s - 1e-6), r.pose(n, s + 1e-6)
            self.assertEqual((p["lane"], q["lane"]), (182, 135))
            self.assertAlmostEqual(math.hypot(q["x"] - p["x"], q["y"] - p["y"]), 2e-6, 10)
            self.assertEqual(q["yaw"], a["yaw"])
            self.assertTrue(r.on_road(n, 0.0))
            self.assertTrue(r.on_road(n, 25.0))
            self.assertFalse(r.on_road(n, -0.01))
            self.assertFalse(r.on_road(n, a["certified_forward_m"] + 0.1))
            self.assertGreater(a["edge_lower_bound_m"], 0.0)
        with self.assertRaises(ValueError):
            r.pose("ego", 1e4)

    def test_through_and_out(self):
        # 25 metres in a step. Both endpoint tests are negative despite a crossing.
        r = self.road
        lead = r.pose("a20", 0.0)
        for s in (0.0, 25.0):
            self.assertFalse(overlaps(lead, r.pose("a9", s)))
        hit = r.contact({"a9": (0.0, 250.0, 0.0), "a20": (0.0, 0.0, 0.0)}, 0.1)
        self.assertEqual(hit["pair"], ["a20", "a9"])
        self.assertFalse(hit["initial"])
        t = hit["t"]
        self.assertAlmostEqual(t, 0.014654, 5)
        self.assertFalse(overlaps(lead, r.pose("a9", 250 * (t - 1e-7))))
        self.assertTrue(overlaps(lead, r.pose("a9", 250 * (t + 1e-7))))

    def test_two_moving_bodies_and_stop(self):
        r = self.road
        for v, a, v1, a1 in [
            (0.0, 2.0, 0.0, 0.0),
            (10.0, -10.0, 0.0, 0.0),
            (7.0, 1.0, 4.0, -5.0),
            (8.0, 0.5, 3.0, 1.2),
        ]:

            def check(t):
                def body(n, v, a):
                    d = min(t, -v / a) if a < 0 else t
                    return r.pose(n, v * d + 0.5 * a * d * d)

                return overlaps(body("a9", v, a), body("a20", v1, a1))

            # Independent 10 ms scan followed by binary search via polygon clipping.
            right = next(i * 0.01 for i in range(201) if check(0.01 * i))
            left = right - 0.01
            for _ in range(22):
                mid = (left + right) / 2.0
                if check(mid):
                    right = mid
                else:
                    left = mid
            hit = r.contact({"a20": (0.0, v1, a1), "a9": (0.0, v, a)}, 2.0)
            self.assertLess(abs(hit["t"] - right), 1e-8)
            self.assertTrue(
                r.contact({"a20": (0.0, v1, a1), "a9": (0.0, v, a)}, right - 0.0001) is None
            )

    def test_initial_and_first_pair(self):
        r = self.road
        hit = r.contact({"a20": (0.0, 0.0, 0.0), "a9": (4.0, 0.0, 0.0)}, 0.1)
        self.assertTrue(hit["initial"])
        self.assertEqual(hit["t"], 0.0)
        motion = {
            "a20": (0.0, 0.0, 0.0),
            "a9": (0.0, 50.0, 0.0),
            "ego": (0.0, 150.0, 0.0),
            "a0": (0.0, 0.0, 0.0),
        }
        hit = r.contact(motion, 0.1)
        self.assertEqual(hit["pair"], ["a9", "ego"])
        self.assertEqual(hit, r.contact(dict(reversed(list(motion.items()))), 0.1))

    def test_safe_stop_and_invalid_input(self):
        r = self.road
        self.assertIsNone(r.contact({"a20": (0.0, 0.0, 0.0), "a9": (0.0, 7.0, -7.0)}, 3.0))
        self.assertIsNone(r.contact({"a20": (0.0, 0.0, 0.0), "a9": (0.0, 0.0, -4.0)}, 3.0))
        for v, a in ((-1.0, 0.0), (0.0, float("nan"))):
            with self.assertRaises(ValueError):
                r.contact({"a9": (0.0, v, a)}, 0.1)
        with self.assertRaises(ValueError):
            r.contact({"ghost": (0.0, 0.0, 0.0)}, 0.1)


if __name__ == "__main__":
    unittest.main()
