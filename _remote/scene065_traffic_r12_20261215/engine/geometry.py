"""Geometry for a forward-only queue in scene 065.

Vehicle centres follow the measured 182 -> 135 centreline by arc length, translated
by each vehicle's original projection residual. Rigid yaw is retained in this
near-straight longitudinal experiment. This permits exact piecewise quadratic
swept SAT, including the case where boxes are disjoint at both step boundaries.
"""
from bisect import bisect_right
from itertools import combinations
import gzip
import hashlib
import json
from math import atan2, cos, sin, hypot, isfinite, sqrt, copysign
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
TRACKS = BASE / "hugsim_alignment_20261206/data/physics/map_tracks.json.gz"
NAMES = BASE / "scene065_edit_20261213/metric/candidates.json"
TRACK_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
NAME_SHA = "e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80"
ORDER = ("a20", "a9", "ego", "a0")
EPS = 1e-9  # metres, only for floating-point comparisons on SAT faces


def _read(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Scene fingerprint mismatch: " + str(path))
    return json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)


def gap(back, front):
    """Signed front-to-rear clearance projected onto the following body axis."""
    yaw = back["yaw"]
    dx, dy = front["x"] - back["x"], front["y"] - back["y"]
    e = front["yaw"] - yaw
    return (
        dx * cos(yaw)
        + dy * sin(yaw)
        - 0.5 * (back["length"] + abs(cos(e)) * front["length"] + abs(sin(e)) * front["width"])
    )


def _clip(a, b, rect=(-20.0, -13.0, 60.0, 13.0)):
    """Clip a line segment without connecting disjoint painted fragments."""
    lo, hi = 0.0, 1.0
    for i in (0, 1):
        d = b[i] - a[i]
        if d == 0:
            if not rect[i] <= a[i] <= rect[i + 2]:
                return None
        else:
            p, q = (rect[i] - a[i]) / d, (rect[i + 2] - a[i]) / d
            lo, hi = max(lo, min(p, q)), min(hi, max(p, q))
            if hi <= lo:
                return None
    return [[round(u + (v - u) * t, 4) for u, v in zip(a, b)] for t in (lo, hi)]


def _linework(features, origin):
    lines = []
    for feat in features:
        key = next((k for k in ("lane", "road_edge", "road_line", "crosswalk") if k in feat), None)
        if key is None:
            continue
        record = feat[key]
        kind = {"road_edge": "edge", "crosswalk": "cross", "lane": "lane", "road_line": "white"}[key]
        label = record.get("type", "")
        if key == "lane" and feat["id"] in ("182", "135"):
            kind = "route"
        elif key == "road_line":
            kind = "yellow" if "YELLOW" in label else "dash" if "BROKEN" in label else "white"
        points = [
            (p["x"] - origin[0], p["y"] - origin[1])
            for p in record.get("polyline", record.get("polygon", []))
        ]
        if kind == "cross":
            points = points + points[:1]
        piece = []
        for a, b in zip(points, points[1:]):
            seg = _clip(a, b)
            if not seg or seg[0] == seg[1]:
                continue
            if not piece or piece[-1] != seg[0]:
                piece = [seg[0]]
                lines.append(dict(kind=kind, points=piece))
            piece.append(seg[1])
    return lines


def _observed(frame, aliases):
    off, T = np.array(frame["map_offset"]), np.array(frame["ego"])
    centre = T[:3, 3] + T[:3, :3] @ [1.458, 0.0, 0.9] + off
    poses = {"ego": [float(centre[0]), float(centre[1]), atan2(T[1, 0], T[0, 0]), 5.224, 2.05]}
    objects = {b["track_id"]: b for b in frame["boxes"]}
    if len(objects) != len(frame["boxes"]):
        raise ValueError("Duplicate track ID")
    for name in ORDER:
        if name == "ego":
            continue
        b = objects[aliases[name]]
        if b["type"] != 1:
            raise ValueError("Expected a vehicle: " + name)
        pos = off + b["xyz"]
        poses[name] = [float(pos[0]), float(pos[1]), b["yaw"], *b["dimensions"][:2]]
    return poses


def _edge_certificate(features, origin, points):
    """Lower bound on distance to ANY mapped road edge or median along each segment.

    By the Lipschitz bound, the midpoint distance minus half the segment length
    bounds the whole segment. Subtract a vehicle's residual offset and circumradius
    when deciding if its entire swept footprint stays clear.
    """
    segments = []
    for feat in features:
        if "road_edge" in feat:
            path = [[p["x"], p["y"]] for p in feat["road_edge"]["polyline"]]
            segments.extend(zip(path, path[1:]))
    edges = np.array(segments) - origin
    p = edges[:, 0]
    v = edges[:, 1] - p
    v2 = np.sum(v * v, axis=1)
    out = []
    for a, b in zip(points, points[1:]):
        d = (a + b) * 0.5 - p
        t = np.clip(np.sum(d * v, axis=1) / np.maximum(v2, 1e-24), 0.0, 1.0)
        loss = 0.5 * hypot(*(b - a))
        out.append(sqrt(np.min(np.sum((d - t[:, None] * v) ** 2, axis=1))) - loss)
    return np.array(out)


def _roots(a, b, c):
    if abs(a) < 1e-14:
        return [] if abs(b) < 1e-14 else [-c / b]
    disc = b * b - 4.0 * a * c
    if disc < -1e-14:
        return []
    q = -0.5 * (b + copysign(sqrt(max(0.0, disc)), b))
    return [0.0] if q == 0.0 else [q / a, c / q]


def _first_overlap(polys, duration):
    """Earliest time all four |a*t^2+b*t+c| <= h inequalities hold together."""

    def inside(t):
        return all(abs((a * t + b) * t + c) <= h + EPS for a, b, c, h in polys)

    if inside(0.0):
        return 0.0
    # An intersection beginning strictly later must begin on a face boundary.
    candidates = {duration}
    for a, b, c, h in polys:
        for rhs in (-h, h):
            candidates.update(t for t in _roots(a, b, c - rhs) if 0.0 < t < duration)
    return next((t for t in sorted(candidates) if inside(t)), None)


def _axes(a, b):
    """All SAT axes with the combined support radius for this fixed-yaw pair."""
    axes = []
    for car in (a, b):
        c, s = cos(car["yaw"]), sin(car["yaw"])
        for x, y in ((c, s), (-s, c)):
            r = 0.0
            for other in (a, b):
                u, v = cos(other["yaw"]), sin(other["yaw"])
                r += 0.5 * (other["length"] * abs(u * x + v * y) + other["width"] * abs(u * y - v * x))
            axes.append((x, y, r))
    return axes


def _travel(v, a, t):
    if a < 0:
        t = min(t, -v / a)
    return (v + 0.5 * a * t) * t


class Road:
    """Read-only map and history. Post-anchor log frames never enter the model."""

    def __init__(self, frames=None):
        source = _read(TRACKS, TRACK_SHA)
        catalog = _read(NAMES, NAME_SHA)
        aliases = catalog["aliases"]
        if catalog["scene_key"] != "waymo-val-065":
            raise ValueError("Unexpected scene identity")
        history = (source["frames"] if frames is None else frames)[165:176]
        if [f["raw"] for f in history] != list(range(165, 176)):
            raise ValueError("Expected raw165 through raw175")
        stamps = [f["timestamp_us"] for f in history]
        if np.any(np.abs(np.diff(stamps) - 100000) > 1000):
            raise ValueError("Unexpected history timestamps")
        observations = [_observed(f, aliases) for f in history]
        origin = observations[-1]["ego"][:2]
        features = source["features"]
        lanes = {f["id"]: f["lane"] for f in features if "lane" in f}
        if lanes["182"]["exit_lanes"] != ["135"] or "182" not in lanes["135"]["entry_lanes"]:
            raise ValueError("Broken lane topology")
        segs = [
            np.array([[p["x"], p["y"]] for p in lanes[k]["polyline"]]) - origin for k in ("182", "135")
        ]
        if not np.array_equal(segs[0][-1], segs[1][0]):
            raise ValueError("Discontinuous lane join")
        route = np.concatenate((segs[0], segs[1][1:]))
        dif = np.diff(route, axis=0)
        length = np.linalg.norm(dif, axis=1)
        if not np.all(length > 0):
            raise ValueError("Degenerate route")
        direction = dif / length[:, None]
        self._u = direction.tolist()
        self._points = route.tolist()
        self._s = [0.0] + np.cumsum(length).tolist()
        self._join = self._s[len(segs[0]) - 1]
        clearance = _edge_certificate(features, origin, route)
        self.lines = _linework(features, origin)
        self.meta = dict(
            origin=origin,
            scene_key=catalog["scene_key"],
            route=[182, 135],
            raw=175,
            history_raw=[165, 175],
            timestamps_us=stamps,
            actors={},
            tracks_sha256=TRACK_SHA,
            candidates_sha256=NAME_SHA,
            aliases_sha256=catalog["sha256"],
            route_join_s=self._join,
            initial_speed_mps=0.0,
            route_model="translated polyline, fixed anchor yaw",
        )
        self._cars = self.meta["actors"]
        for name in ORDER:
            poses = np.array([f[name] for f in observations])
            poses[:, :2] -= origin
            if not np.isfinite(poses).all() or np.max(np.abs(poses[:, 3:] - poses[-1, 3:])) > 1e-10:
                raise ValueError("Invalid dimensions/history for " + name)
            xy = poses[-1, :2]
            max_d = float(np.linalg.norm(poses[:, :2] - xy, axis=1).max())
            if max_d > 0.01:
                raise ValueError("Queue not stationary: " + name)
            along = np.clip(((xy - route[:-1]) * direction).sum(axis=1), 0.0, length)
            residual = xy - (route[:-1] + along[:, None] * direction)
            i = int(np.argmin(np.sum(residual ** 2, axis=1)))
            offset = residual[i]
            station = float(self._s[i] + along[i])
            if station >= self._join or hypot(*offset) > 1.0:
                raise ValueError("Anchor is not in lane 182: " + name)
            x, y, yaw, L, W = poses[-1].tolist()
            safe = clearance - hypot(*offset) - 0.5 * hypot(L, W)
            end = next((j for j in range(i, len(safe)) if safe[j] <= 0.0), len(safe))
            if end <= i:
                raise ValueError("Initial road clearance cannot be certified")
            v = float((poses[-1, :2] - poses[-2, :2]) @ direction[i]) * 1e6 / (stamps[-1] - stamps[-2])
            self._cars[name] = dict(
                track_id=aliases.get(name, "ego"),
                x=x,
                y=y,
                yaw=yaw,
                length=L,
                width=W,
                offset=offset.tolist(),
                station=station,
                max_history_shift_m=max_d,
                history_last_speed_mps=v,
                history_xy_yaw=poses[:, :3].tolist(),
                certified_forward_m=self._s[end] - station,
                edge_lower_bound_m=float(safe[i:end].min()),
            )
        self._axes = {(a, b): _axes(self._cars[a], self._cars[b]) for a, b in combinations(ORDER, 2)}
        self.meta["anchor_gap_m"] = {
            back: gap(self.pose(back, 0.0), self.pose(front, 0.0))
            for front, back in zip(ORDER, ORDER[1:])
        }

    def _index(self, station):
        if not 0.0 <= station <= self._s[-1]:
            raise ValueError("Position outside lane 182 -> 135")
        return min(bisect_right(self._s, station) - 1, len(self._u) - 1)

    def pose(self, name, s):
        car = self._cars[name]
        station = car["station"] + float(s)
        i = self._index(station)
        ds = station - self._s[i]
        (x, y), (u, v), (dx, dy) = self._points[i], self._u[i], car["offset"]
        return dict(
            x=x + ds * u + dx,
            y=y + ds * v + dy,
            yaw=car["yaw"],
            length=car["length"],
            width=car["width"],
            lane=182 if station < self._join else 135,
        )

    def on_road(self, name, s):
        """True only for forward positions with certified swept edge clearance."""
        return 0.0 <= s <= self._cars[name]["certified_forward_m"]

    def _cuts(self, name, m, dt):
        s, v, a = m
        start = self._cars[name]["station"] + s
        finish = start + _travel(v, a, dt)
        self._index(finish)
        times = {0.0, dt}
        if a < 0 and 0.0 < -v / a < dt:
            times.add(-v / a)
        for knot in self._s[bisect_right(self._s, start) : bisect_right(self._s, finish)]:
            ds = knot - start
            t = 2 * ds / (v + sqrt(max(0.0, v * v + 2 * a * ds)))
            if 0.0 < t < dt:
                times.add(t)
        return times

    def _quadratic(self, name, m, lo, hi):
        s, v, a = m
        p = self.pose(name, s + _travel(v, a, lo))
        mid = (lo + hi) * 0.5
        station = self._cars[name]["station"] + s + _travel(v, a, mid)
        u, w = self._u[self._index(station)]
        if a < 0 and mid >= -v / a:
            a, v = 0.0, 0.0
        speed = v + a * lo
        return (0.5 * a * u, 0.5 * a * w, speed * u, speed * w, p["x"], p["y"])

    def contact(self, motion, dt):
        """Earliest contact over all present pairs. Input values are (s, v, a)."""
        if not isfinite(dt) or dt <= 0 or set(motion) - set(ORDER):
            raise ValueError("Invalid motion request")
        boxes, travel = {}, {}
        for name, (s, v, a) in motion.items():
            if v < 0 or not all(map(isfinite, (s, v, a))):
                raise ValueError("Invalid forward kinematics")
            boxes[name] = self.pose(name, s)
            travel[name] = _travel(v, a, dt)
            self._index(self._cars[name]["station"] + s + travel[name])
        best = None
        for (i, j), axes in self._axes.items():
            if i not in boxes or j not in boxes:
                continue
            dx, dy = boxes[i]["x"] - boxes[j]["x"], boxes[i]["y"] - boxes[j]["y"]
            # No axis gap can shrink by more than the combined path lengths.
            if any(abs(dx * x + dy * y) > r + travel[i] + travel[j] + EPS for x, y, r in axes):
                continue
            times = sorted(self._cuts(i, motion[i], dt) | self._cuts(j, motion[j], dt))
            for lo, hi in zip(times, times[1:]):
                p = self._quadratic(i, motion[i], lo, hi)
                q = self._quadratic(j, motion[j], lo, hi)
                ax, ay, bx, by, cx, cy = (u - v for u, v in zip(p, q))
                polys = [(ax * x + ay * y, bx * x + by * y, cx * x + cy * y, r) for x, y, r in axes]
                hit = _first_overlap(polys, hi - lo)
                if hit is not None:
                    if best is None or lo + hit < best["t"]:
                        best = dict(t=lo + hit, pair=[i, j], initial=(lo + hit == 0.0))
                    break
        return best
