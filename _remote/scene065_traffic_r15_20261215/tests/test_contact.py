"""Continuous collision tests with an independent corner/half-plane clipper."""
import math
import unittest

from engine.contact import Edges, UnresolvedContact, sat, sweep


def box(x=0.0, y=0.0, heading=0.0, length=4.0, width=2.0):
    return dict(x=x, y=y, yaw=math.radians(heading), length=length, width=width)


def poly(a, b, alpha):
    x = a["x"] + alpha * (b["x"] - a["x"])
    y = a["y"] + alpha * (b["y"] - a["y"])
    delta = (b["yaw"] - a["yaw"] + math.pi) % (2 * math.pi) - math.pi
    theta = a["yaw"] + alpha * delta
    z = complex(math.cos(theta), math.sin(theta))
    return [
        complex(x, y) + z * complex(u * a["length"], v * a["width"])
        for u, v in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    ]


def clip(a, b):
    """Sutherland-Hodgman clipping, without projection-based collision tests."""
    for u, v in zip(b, b[1:] + b[:1]):
        if not a:
            break
        out = []
        for p, q in zip(a, a[1:] + a[:1]):
            i, j = [((v - u).conjugate() * (point - u)).imag for point in (p, q)]
            if i >= 0:
                out.append(p)
            if (i >= 0) != (j >= 0):
                out.append(p + (q - p) * i / (i - j))
        a = out
    return bool(a)


def reference(before, after, dt=0.1):
    def overlapping(t):
        return clip(*(poly(before[k], after[k], t) for k in sorted(before)))

    if overlapping(0.0):
        return 0.0
    hi = next((k / 1024 for k in range(1, 1025) if overlapping(k / 1024)), None)
    if hi is None:
        return None
    lo = hi - 1 / 1024
    for _ in range(35):
        mid = (lo + hi) / 2
        if overlapping(mid):
            hi = mid
        else:
            lo = mid
    return hi * dt


def probes():
    # Constant-heading crossing, transient rotation, return to straight,
    # both bodies rotating and translating, and longitudinal closing.
    return [
        (dict(a=box(), b=box(8.0)), dict(a=box(), b=box(-8.0))),
        (
            dict(a=box(heading=-45), b=box(2.10, 0.0, 0.0, 0.4, 0.2)),
            dict(a=box(heading=45), b=box(2.10, 0.0, 0.0, 0.4, 0.2)),
        ),
        (dict(a=box(0.0, -3.5, 25), b=box(1.3, 0)), dict(a=box(2.0, 0.0, 0.0), b=box(2.6, 0.0))),
        (
            dict(a=box(1.0, -3.5, 3), b=box(3.0, 0.0, -7)),
            dict(a=box(3.0, -0.5, 15), b=box(4.5, 0.0, -1)),
        ),
        (
            dict(a=box(1.0, -0.1, 4), b=box(5.2, 0.0, 2)),
            dict(a=box(1.6, -0.05, 3), b=box(5.4, 0.1, 2.2)),
        ),
    ]


class ContactTests(unittest.TestCase):
    def test_oracle(self):
        for before, after in probes():
            expected = reference(before, after)
            self.assertIsNotNone(expected)
            hit = sweep(before, after)
            self.assertIsNotNone(hit)
            self.assertFalse(hit["initial"])
            self.assertLess(abs(hit["t"] - expected), 1e-7)
            self.assertAlmostEqual(sweep(before, after, 0.2)["t"], 2 * hit["t"], places=7)

    def test_rotation_only_touch_between_clear_samples(self):
        before, after = probes()[1]
        self.assertGreater(sat(*before.values()), 0.0)
        self.assertGreater(sat(*after.values()), 0.0)
        self.assertIsNotNone(sweep(before, after))
        self.assertIsNone(
            sweep(
                dict(a=box(heading=-45), b=box(2.46, 0.0, 0.0, 0.4, 0.2)),
                dict(a=box(heading=45), b=box(2.46, 0.0, 0.0, 0.4, 0.2)),
            )
        )

    def test_submillisecond_crossing(self):
        before = dict(a=box(), b=box(1000))
        after = dict(a=box(), b=box(-3000))
        self.assertAlmostEqual(sweep(before, after)["t"], 0.0249, places=12)
        self.assertTrue(sat(*before.values()) > 0 and sat(*after.values()) > 0)

    def test_initial_touch_and_overlap(self):
        for x in (0.0, 3.6, 4.0):
            f = dict(a=box(), b=box(x))
            self.assertEqual(sweep(f, f), dict(pair=["a", "b"], t=0.0, initial=True))
        f = dict(a=box(), b=box(4.0000001))
        self.assertIsNone(sweep(f, f))
        self.assertEqual(sweep(f, dict(a=box(), b=box(4.0)))["t"], 0.1)

    def test_first_pair_and_order(self):
        a = dict(ego=box(), a3=box(6), a9=box(12))
        b = dict(ego=box(10), a3=box(6), a9=box(6))
        r = sweep(a, b)
        self.assertEqual(r["pair"], ["a3", "ego"])
        self.assertAlmostEqual(r["t"], 0.02)
        self.assertEqual(r, sweep(dict(reversed(list(a.items()))), dict(reversed(list(b.items())))))

    def test_shortest_rotation(self):
        a = dict(a=box(heading=178), b=box(0.0, 2.4))
        b = dict(a=box(heading=-178), b=box(0.0, 2.4))
        self.assertIsNone(sweep(a, b))
        self.assertGreater(sat(*a.values()), 0.0)
        self.assertEqual(sat(*a.values()), sat(*reversed(list(a.values()))))

    def test_road_edge_crossing(self):
        road = Edges([[[-30.0, 1.1], [30.0, 1.1]], [[30.0, 1.1], [32.0, 0.0]]])
        f = dict(ego=box(-10.0, 0.0))
        g = dict(ego=box(10.0, 0.0))
        self.assertTrue(road.clear(f, g))
        self.assertFalse(road.clear(f, dict(ego=box(10.0, 3.5))))
        self.assertFalse(road.clear(f, dict(ego=box(-10.0, 0.0, 20.0))))
        self.assertFalse(road.clear(dict(ego=box(-10.0, 0.0, 20.0)), f))
        self.assertFalse(Edges([[[0.0, 1.0], [5.0, 1.0]]]).clear(f, g))
        tiny = Edges([[[0.0, 0.5], [0.0, 0.51]]])
        self.assertTrue(tiny.clear(f, f))
        self.assertFalse(tiny.clear(f, g))

    def test_road_edge_turning_interior(self):
        f, g = [dict(a=box(0.0, 0.0, v)) for v in (-45, 45)]
        road = Edges([[[1.88, -0.01], [1.88, 0.01]]])
        self.assertTrue(road.clear(f, f) and road.clear(g, g))
        self.assertFalse(road.clear(f, g))
        self.assertTrue(Edges([[[2.3, -0.01], [2.3, 0.01]]]).clear(f, g))

    def test_fail_closed(self):
        # A vanishingly small positive gap inside the roundoff reserve is
        # inconclusive, not a collision. Road clearance must not be granted.
        f = dict(a=box(heading=-0.1), b=box(4.1))
        g = dict(a=box(), b=box(4.0 + 1e-13))
        with self.assertRaises(UnresolvedContact):
            sweep(f, g)
        road = Edges([[[2.0 + 1e-13, -3.0], [2.0 + 1e-13, 3.0]]])
        self.assertFalse(road.clear(dict(a=box(-0.1, 0.0, -0.1)), dict(a=box())))
        with self.assertRaises(ValueError):
            sweep(f, dict(a=box()))
        with self.assertRaises(ValueError):
            sweep(f, dict(a=box(width=1.0), b=box()))
        with self.assertRaises(ValueError):
            sweep(f, g, 0.0)
        with self.assertRaises(ValueError):
            sat(box(float("nan")), box())
        with self.assertRaises(ValueError):
            Edges([])


if __name__ == "__main__":
    unittest.main()
