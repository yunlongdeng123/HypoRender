"""Pin the measured lane pair and actor identities. Model inputs end at raw005."""
from pathlib import Path
from math import atan2, cos, sin, hypot
from bisect import bisect_right
import gzip, hashlib, json
from .contact import Edges

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
MAP = BASE / "hugsim_alignment_20261206/data/physics/map_tracks.json.gz"
NAMES = BASE / "scene065_edit_20261213/metric/candidates.json"
MAP_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
NAMES_SHA = "e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80"


def checked(p, h):
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest() != h:
        raise ValueError("Asset mismatch " + p.name)
    return json.loads(gzip.decompress(data) if p.suffix == ".gz" else data)


def clip(a, b):
    lo, hi = 0.0, 1.0
    for x, y, L, U in zip(a, b, [-52.0, -10.0], [53.0, 13.0]):
        if y == x:
            if x < L or x > U:
                return None
        else:
            s, t = (L - x) / (y - x), (U - x) / (y - x)
            lo = max(lo, min(s, t))
            hi = min(hi, max(s, t))
    if hi <= lo:
        return None
    return [[round(i + r * (j - i), 5) for i, j in zip(a, b)] for r in (lo, hi)]


def interpolate(p, x):
    i = bisect_right(p, (x, float("inf"))) - 1
    if i < 0 or x > p[-1][0]:
        raise ValueError("Out of surveyed road")
    i = min(i, len(p) - 2)
    (a, b), (c, d) = p[i : i + 2]
    return b + (x - a) * (d - b) / (c - a)


class Road:
    def __init__(self, frames=None):
        source = checked(MAP, MAP_SHA)
        catalog = checked(NAMES, NAMES_SHA)
        names = catalog["aliases"]
        history = (source["frames"] if frames is None else frames)[:6]
        if [x["raw"] for x in history] != list(range(6)) or catalog["scene_key"] != "waymo-val-065":
            raise ValueError("Wrong history")
        f = history[5]
        off = f["map_offset"]
        feats = {z["id"]: z for z in source["features"]}
        lanes = {k: feats[k]["lane"] for k in ("182", "186", "135", "143")}
        if not (
            lanes["182"]["exit_lanes"] == ["135"]
            and lanes["186"]["exit_lanes"] == ["143"]
            and any(z["feature_id"] == "182" for z in lanes["186"]["left_neighbors"])
            and any(z["feature_id"] == "186" for z in lanes["182"]["right_neighbors"])
            and all(
                any(z["boundary_feature_id"] == "46" for z in lanes[i][key])
                for i, key in [("182", "right_boundaries"), ("186", "left_boundaries")]
            )
            and feats["46"]["road_line"]["type"] == "TYPE_BROKEN_SINGLE_WHITE"
        ):
            raise ValueError("Unverified lane pair")
        p = lanes["182"]["polyline"]
        dx = p[-1]["x"] - p[0]["x"]
        dy = p[-1]["y"] - p[0]["y"]
        heading = atan2(dy, dx)
        u, w = cos(heading), sin(heading)
        tracks = {b["track_id"]: b for b in f["boxes"]}
        origin = [a + b for a, b in zip(tracks[names["a3"]]["xyz"][:2], off[:2])]

        def local(x, y):
            x -= origin[0]
            y -= origin[1]
            return (x * u + y * w, y * u - x * w)

        def ego(frame):
            T = frame["ego"]
            return local(
                *(T[i][3] + frame["map_offset"][i] + T[i][0] * 1.458 + T[i][2] * 0.9 for i in (0, 1))
            )

        observations = {}
        for n in ("a9", "a3", "ego"):
            if n == "ego":
                x, y = ego(f)
                T = f["ego"]
                yaw = atan2(T[1][0], T[0][0])
                length, width = 5.224, 2.05
                tid = "ego"
                old = ego(history[0])
            else:
                tid = names[n]
                z = tracks[tid]
                if z["type"] != 1:
                    raise ValueError("Wrong identity")
                x, y = local(z["xyz"][0] + off[0], z["xyz"][1] + off[1])
                yaw = z["yaw"]
                length, width = z["dimensions"][:2]
                b = next(b for b in history[0]["boxes"] if b["track_id"] == tid)
                old = local(*(b["xyz"][i] + history[0]["map_offset"][i] for i in (0, 1)))
            observations[n] = dict(
                x=x,
                y=y,
                length=length,
                width=width,
                track_id=tid,
                measured_yaw=yaw - heading,
                history_vx=(x - old[0]) * 1e6 / (f["timestamp_us"] - history[0]["timestamp_us"]),
            )
        self.lines = []
        edges = []
        self.xy = {}
        for k, z in feats.items():
            kind = next((a for a in ["lane", "road_line", "road_edge", "crosswalk"] if a in z), None)
            if not kind:
                continue
            q = z[kind]
            points = [local(r["x"], r["y"]) for r in q.get("polyline", q.get("polygon"))]
            if k in (*lanes, "46", "34", "35"):
                if not all(a[0] < b[0] for a, b in zip(points, points[1:])):
                    raise ValueError("Non-monotone lane")
                self.xy[k] = points
            if kind == "road_edge":
                edges.extend(zip(points, points[1:]))
            if kind == "crosswalk":
                points = points + points[:1]
            typ = q.get("type", "")
            tag = {
                "lane": "route" if k in ("182", "135") else "source" if k in ("186", "143") else "lane",
                "road_line": "yellow" if "YELLOW" in typ else "dash" if "BROKEN" in typ else "white",
                "road_edge": "edge",
                "crosswalk": "cross",
            }[kind]
            path = []
            for a, b in zip(points, points[1:]):
                seg = clip(a, b)
                if seg is None or seg[0] == seg[1]:
                    continue
                if not path or path[-1] != seg[0]:
                    path = [seg[0]]
                    self.lines.append(dict(kind=tag, points=path))
                path.append(seg[1])
        self.edges = Edges(edges)
        self.target = interpolate(self.xy["182"], 20.0)
        self.join = self.xy["46"][-1][0]
        self.actors = observations
        self.meta = dict(
            raw=5,
            origin=origin,
            rotation_rad=heading,
            actors=observations,
            scene=catalog["scene_key"],
            map_sha256=MAP_SHA,
            names_sha256=NAMES_SHA,
            source_lane=186,
            target_lane=182,
            dashed_boundary=46,
            dashed_end_x=self.join,
            target_y=self.target,
            target_center_error_upper_m=max(abs(y - self.target) for x, y in self.xy["182"]),
        )
        for n, b in observations.items():
            if self.lane(b["x"], b["y"]) != (186 if n == "a3" else 182):
                raise ValueError("Vehicle outside expected lane")

    def lane(self, x, y):
        if x <= self.join:
            return 182 if y > interpolate(self.xy["46"], x) else 186
        if x > min(self.xy["135"][-1][0], self.xy["143"][-1][0]):
            raise ValueError("End of route")
        a, b = self.xy["135"], self.xy["143"]
        return (
            135 if y > (interpolate(a, max(x, a[0][0])) + interpolate(b, max(x, b[0][0]))) / 2 else 143
        )

    def signed_distance(self, x, y):
        return y - interpolate(self.xy["46"], x)

    def setup(self, case):
        initial = {
            n: dict(x=b["x"], y=b["y"], length=b["length"], width=b["width"])
            for n, b in self.actors.items()
        }
        for name, field, sign in [("ego", "rear_gap", -1), ("a9", "front_gap", 1)]:
            gap = case.get(field)
            if gap is not None:
                b = initial[name]
                b["x"] = sign * (gap + (initial["a3"]["length"] + b["length"]) / 2)
                b["y"] += interpolate(self.xy["182"], b["x"]) - interpolate(
                    self.xy["182"], self.actors[name]["x"]
                )
        return initial
