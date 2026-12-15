"""Continuous oriented-box contact for a piecewise linear SE(2) trajectory.

Centres and unwrapped yaw are linear within each recorded interval. Dimensions
stay constant. A road edge is a stationary zero-width box. All distances are
metres; sweep returns elapsed seconds from the beginning of the supplied step.
"""
from itertools import combinations
from math import atan2, cos, floor, hypot, isfinite, sin
from typing import NamedTuple


class UnresolvedContact(RuntimeError):
    """Refinement failed to certify separation or exhibit contact. Stop the run."""


class _Motion(NamedTuple):
    x: float
    y: float
    a: float
    l: float
    w: float
    dx: float
    dy: float
    da: float

    def pose(self, t):
        theta = self.a + self.da * t
        return self.x + self.dx * t, self.y + self.dy * t, cos(theta), sin(theta), self.l, self.w


def _motion(start, end):
    x, y, a, l, w = (float(start[k]) for k in ("x", "y", "yaw", "length", "width"))
    X, Y, A, L, W = (float(end[k]) for k in ("x", "y", "yaw", "length", "width"))
    if not all(map(isfinite, (x, y, a, l, w, X, Y, A, L, W))):
        raise ValueError("Non-finite vehicle geometry")
    if l <= 0 or w <= 0 or (l, w) != (L, W):
        raise ValueError("Vehicle dimensions must be positive and immutable during the step")
    return _Motion(x, y, a, l * 0.5, w * 0.5, X - x, Y - y, atan2(sin(A - a), cos(A - a)))


def _step(before, after):
    if before.keys() != after.keys():
        raise ValueError("Inconsistent participant roster")
    return {name: _motion(before[name], after[name]) for name in sorted(before)}


def _axes(p, q):
    return ((p[2], p[3]), (-p[3], p[2]), (q[2], q[3]), (-q[3], q[2]))


def _project(p, q, u, v):
    d = (q[0] - p[0]) * u + (q[1] - p[1]) * v
    r = (
        p[4] * abs(p[2] * u + p[3] * v)
        + p[5] * abs(p[2] * v - p[3] * u)
        + q[4] * abs(q[2] * u + q[3] * v)
        + q[5] * abs(q[2] * v - q[3] * u)
    )
    return d, r


def _sat(p, q):
    best = -float("inf")
    for u, v in _axes(p, q):
        d, r = _project(p, q, u, v)
        best = max(best, abs(d) - r)
    return best


def sat(a, b):
    """Maximum signed gap over both bodies' axes; <= 0 means contact or overlap."""
    return _sat(_motion(a, a).pose(0.0), _motion(b, b).pose(0.0))


def _translation(a, b, p, q):
    # With zero yaw change, four slab intervals intersect exactly in time.
    entry, exit_at = 0.0, 1.0
    for u, v in _axes(p, q):
        d, r = _project(p, q, u, v)
        delta = (b.dx - a.dx) * u + (b.dy - a.dy) * v
        if delta == 0.0:
            if abs(d) > r:
                return None
            continue
        lo, hi = (-r - d) / delta, (r - d) / delta
        entry = max(entry, min(lo, hi))
        exit_at = min(exit_at, max(lo, hi))
        if entry > exit_at:
            return None
    return entry


def _separated(p0, q0, p1, q1, allowance):
    # Along any FIXED unit axis, each corner's deviation from its straight
    # endpoint chord is <= R*(delta_yaw)^2/8, the linear interpolation error.
    # The signed gap is the minimum over all pairs of projected corners.
    # A common, consistently oriented separating axis at BOTH ends therefore
    # certifies the entire interval when the two curvature allowances fit.
    for u, v in _axes(p0, q0) + _axes(p1, q1):
        d, r = _project(p0, q0, u, v)
        if abs(d) - r <= allowance:
            continue
        D, R = _project(p1, q1, u, v)
        if d * D > 0.0 and abs(D) - R > allowance:
            return True
    return False


def _first(a, b, dt):
    p0, q0 = a.pose(0.0), b.pose(0.0)
    if a.da == 0.0 and b.da == 0.0:
        return _translation(a, b, p0, q0)
    if _sat(p0, q0) <= 0.0:
        return 0.0
    curvature = (hypot(a.l, a.w) * a.da ** 2 + hypot(b.l, b.w) * b.da ** 2) / 8
    stack = [(0.0, 1.0, p0, q0, a.pose(1.0), b.pose(1.0), 0)]
    budget = 4096
    while stack:
        lo, hi, p, q, r, s, depth = stack.pop()
        budget -= 1
        if _separated(p, q, r, s, curvature * (hi - lo) ** 2 + 1e-12):
            continue
        # The left subinterval is always exhausted before the right. Only an
        # actual SAT witness is a hit, not an inconclusive separation bound.
        if (hi - lo) * dt <= 1e-8 and _sat(r, s) <= 0.0:
            return hi
        if depth >= 48 or budget <= 0:
            raise UnresolvedContact(f"uncertified interval [{dt*lo:.12g}, {dt*hi:.12g}] s")
        mid = (lo + hi) * 0.5
        u, v = a.pose(mid), b.pose(mid)
        stack.append((mid, hi, u, v, r, s, depth + 1))
        stack.append((lo, mid, p, q, u, v, depth + 1))
    return None


def sweep(before, after, dt=0.1):
    """First contact of all roster pairs. Input order does not affect ties."""
    if not isfinite(dt) or dt <= 0:
        raise ValueError("Invalid timestep")
    motions = _step(before, after)
    first = None
    for i, j in combinations(motions, 2):
        t = _first(motions[i], motions[j], dt)
        if t is not None and (first is None or t * dt < first["t"]):
            first = dict(t=t * dt, pair=[i, j], initial=t == 0.0)
    return first


def _cells(left, bottom, right, top):
    for i in range(floor((left - 1e-9) / 10), floor((right + 1e-9) / 10) + 1):
        for j in range(floor((bottom - 1e-9) / 10), floor((top + 1e-9) / 10) + 1):
            yield i, j


class Edges:
    """Spatial hash of static line segments. clear() tests full swept footprints."""

    def __init__(self, segments):
        self.edges, self.grid = [], {}
        for (x, y), (X, Y) in segments:
            x, y, X, Y = map(float, (x, y, X, Y))
            if not all(map(isfinite, (x, y, X, Y))):
                raise ValueError("Non-finite boundary")
            obj = _Motion(
                (x + X) * 0.5,
                (y + Y) * 0.5,
                atan2(Y - y, X - x),
                hypot(X - x, Y - y) * 0.5,
                0.0,
                0.0,
                0.0,
                0.0,
            )
            index = len(self.edges)
            self.edges.append(obj)
            for cell in _cells(min(x, X), min(y, Y), max(x, X), max(y, Y)):
                self.grid.setdefault(cell, []).append(index)
        if not self.edges:
            raise ValueError("Road-edge geometry missing")

    def clear(self, before, after):
        for a in _step(before, after).values():
            radius = hypot(a.l, a.w)
            x, y, X, Y = a.x, a.y, a.x + a.dx, a.y + a.dy
            nearby = set()
            for cell in _cells(
                min(x, X) - radius, min(y, Y) - radius, max(x, X) + radius, max(y, Y) + radius
            ):
                nearby.update(self.grid.get(cell, ()))
            for idx in nearby:
                edge = self.edges[idx]
                bound = radius + edge.l
                if (
                    edge.x < min(x, X) - bound
                    or edge.x > max(x, X) + bound
                    or edge.y < min(y, Y) - bound
                    or edge.y > max(y, Y) + bound
                ):
                    continue
                try:
                    if _first(a, edge, 0.1) is not None:
                        return False
                except UnresolvedContact:
                    return False
        return True
