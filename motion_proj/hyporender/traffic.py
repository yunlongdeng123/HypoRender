"""CPU adapter for the existing scene-065 StreetWorld feedback experiment.

World owns the clock, motion, ground queries, occupancy and swept contacts.
Ego actions and optional lead or pickup accelerations enter from outside.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np


def _pose(v):
    # Same box-centre transform as loop/sensors.pose, without loading the
    # legacy RGB-D projector, detector or model dependencies.
    c, s = math.cos(v["yaw"]), math.sin(v["yaw"])
    return np.array([[c, -s, 0, v["x"]], [s, c, 0, v["y"]],
                     [0, 0, 1, v["z"]], [0, 0, 0, 1]], dtype=float)


def _load_world(jobs):
    """Load the read-only downstream implementation in a single CPU worker."""
    root = jobs / "streetworld_recam_20261212"
    loop, official = root / "loop", root / "official"
    alignment = jobs / "hugsim_alignment_20261206"
    # PhysicalWorld would create missing road caches in the reference tree.
    for name in ("ground_cache.npz", "known_road.wkb", "candidate_road.wkb"):
        if not (alignment / "data/physics" / name).is_file():
            raise FileNotFoundError(f"Expected existing scene-065 road data: {name}")
    path = sys.path[:]
    # The old scripts use unqualified imports. Restore all displaced modules
    # before importing any renderer with its own 'prepare' or 'bridge'.
    names = ("sensors", "prepare", "align_common", "bridge", "physics", "road_map")
    saved = {key: sys.modules.pop(key) for key in names if key in sys.modules}
    try:
        sys.path[:0] = [str(loop), str(official), str(official / "repo")]
        sensors = ModuleType("sensors")
        sensors.pose = _pose
        sys.modules["sensors"] = sensors
        spec = importlib.util.spec_from_file_location("scene065_world", loop / "world.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.physics.ROOT.resolve() != alignment or module.DT != 0.1:
            raise ValueError("Wrong StreetWorld data root or simulation clock")
        return module.World(), module.REAR
    finally:
        sys.path[:] = path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def _catalog(jobs):
    path = Path(__file__).resolve().parents[2] / "_remote/scene065_edit_20261213/candidates.json"
    if not path.is_file():
        path = jobs / "scene065_edit_20261213/metric/candidates.json"
    data = json.loads(path.read_bytes())
    aliases = data["aliases"]
    if (data["scene_key"] != "waymo-val-065" or
            data["context_id"] != "15021599536622641101_556_150_576_150" or
            len(set(aliases.values())) != len(aliases)):
        raise ValueError("Ambiguous or incorrect scene-065 catalog")
    return aliases


def _bounded(value, lo, hi, name):
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, float, np.integer, np.floating)) or
            not lo <= value <= hi):
        raise ValueError(f"{name} outside [{lo}, {hi}]")
    return float(value)


class StreetWorldBridge:
    """Reuse one loaded world across independent raw070–150 branch resets."""

    def __init__(self, jobs: Path):
        jobs = Path(jobs).resolve()
        aliases = _catalog(jobs)
        w, rear = _load_world(jobs)
        self._world = w
        self._log, self._roles = w.log, w.roles
        self._by_track = {track: alias for alias, track in aliases.items()}
        # Physical log keys follow the *external* engine's storage convention.
        # Convert via track ID even for vehicles with no S1 owner.
        self._track = {}
        for track, idx in w.P.data["track_indices"].items():
            tag = w.mapping.get(track)
            key = "rear" if track == rear else (f"A{tag-1}" if tag else f"T{idx}")
            if key in self._track:
                raise ValueError(f"Duplicate simulator identity {key}")
            self._track[key] = track
        for key, alias in (("rear", "a0"), ("A9", "a9"), ("A3", "a3")):
            if self._track.get(key) != aliases[alias] or key not in self._roles:
                raise ValueError(f"Invalid controlled vehicle binding for {alias}")
        self._pickup = next((k for k, track in self._track.items()
                             if track == aliases.get("a20")), None)
        self._state = None

    def _alias(self, key):
        track = self._track[key]
        if track in self._by_track:
            return self._by_track[track]
        for frame in self._log.values():
            if key in frame:
                kind = frame[key]["type"]
                if kind in (2, 4):
                    return ("pedestrian_" if kind == 2 else "cyclist_") + track
                break
        raise ValueError(f"No candidate name for track {track}")

    def _snapshot(self, raw, ego, vehicles, metrics, *, controlled=(), deleted=False, lead=False):
        actors = {}
        for key, v in vehicles.items():
            alias = self._alias(key)
            if alias in actors:
                raise ValueError(f"Duplicate alias {alias} at raw{raw:03d}")
            active = not (deleted and alias == "a3")
            source = "controller" if key in controlled else "log"
            if not active or (lead and alias == "a9") or (key in controlled and key == self._pickup):
                source = "intervention"
            actors[alias] = dict(track_id=self._track[key], kind=int(v["type"]),
                                 dims=[v["length"], v["width"], v["height"]],
                                 active=active, source=source, pose=_pose(v))
        return dict(raw=raw, time_s=round((raw - 70) * .1, 3), ego_pose=_pose(ego),
                    speed_mps=float(ego["v"]), actors=actors, metrics=metrics)

    def reference(self, raw):
        """Logged box centres in the same map frame, independent of interventions."""
        if type(raw) is not int or not 70 <= raw <= 150:
            raise ValueError("Expected a raw070–150 reference")
        return self._snapshot(raw, self._world.refs[raw], self._log[raw], {})

    def _observe(self, state, hit=None, cmd=None, lead=False):
        w = self._world
        w.label(state, hit)
        self._state = state
        raw = state["raw"]
        rows = {v["id"]: v for v in state["agents"]}
        if len(rows) != len(state["agents"]):
            raise ValueError(f"Duplicate agent at raw{raw:03d}")
        if self._removed:
            if "A3" in rows:
                raise ValueError("Deleted a3 was reintroduced by the simulator")
            # Explicit tombstone in the render request only. The simulator's
            # occupancy, road and collision queries receive active objects only.
            rows["A3"] = self._log[raw]["A3"]
        metrics = {k: state[k] for k in ("collision", "contact", "road", "on_lane",
                                         "occupied_centres", "lead_gap_m", "rear_gap_m",
                                         "clearance_m", "feasible")}
        metrics = json.loads(json.dumps(metrics, allow_nan=False, default=lambda v: v.tolist()))
        contact = metrics["contact"]
        contact["dynamic_contacts"] = [self._alias(k) for k in contact["dynamic_contacts"]]
        metrics["actions"] = {
            ("ego" if k == "ego" else self._alias(k)):
                dict(a=float(v["a"]), steer=float(v["steer"]), reason=v["reason"])
            for k, v in (cmd or {}).items()
        }
        return self._snapshot(raw, state["ego"], rows, metrics, controlled=state["controlled"],
                              deleted=self._removed, lead=lead)

    def reset(self, *, remove_a3=False, control_a20=False):
        """Branch before the initial occupancy, observation and control queries."""
        if type(remove_a3) is not bool or type(control_a20) is not bool:
            raise ValueError("remove_a3 and control_a20 must be boolean")
        if control_a20 and (self._pickup not in self._log[70] or self._pickup in self._roles):
            raise ValueError("Expected a logged a20 at raw070")
        w = self._world
        self._state = None
        self._removed = remove_a3
        w.log, w.roles = self._log, self._roles
        w.P.deleted.discard(self._track["A3"])
        if remove_a3:
            w.P.deleted.add(self._track["A3"])
            w.roles = tuple(key for key in self._roles if key != "A3")
            # Exclude both the current controlled role and the fallback log.
            # This also removes a3 from the swept collision's destination set.
            w.log = {i: {k: v for k, v in row.items() if k != "A3"}
                     for i, row in self._log.items()}
        if control_a20:
            # Register before World.reset so its controller, steering history
            # and absolute box state are initialized from the same raw070 log.
            w.roles = (*w.roles, self._pickup)
        return self._observe(w.reset())

    def step(self, acceleration: float, steering: float, *, lead_accel=None, pickup_accel=None):
        """Apply m/s² and front-wheel radians over one external 100 ms step.

        A controlled a20 holds its heading and defaults to zero acceleration.
        a9 follows the current world via IDM unless lead_accel overrides it.
        """
        w, s = self._world, self._state
        if s is None or s["collision"] or s["raw"] >= 150:
            raise RuntimeError("Reset before stepping a missing or terminal episode")
        accel = _bounded(acceleration, -4.5, 2.5, "ego acceleration")
        limit = w.policies["ego"].steer_limit
        angle = _bounded(steering, -limit, limit, "ego steering")
        if abs(angle - w.last["ego"]) > .045 + 1e-12:
            raise ValueError("Exceeded ego steering slew limit")
        if lead_accel is not None:
            lead_accel = _bounded(lead_accel, -4.5, 2.5, "a9 acceleration")
        if pickup_accel is not None:
            if self._pickup not in w.roles:
                raise ValueError("a20 requires reset(control_a20=True)")
            pickup_accel = _bounded(pickup_accel, -4.5, 2.5, "a20 acceleration")
        # The original World computes all NPCs simultaneously from s. Discard
        # its ego placeholder and execute only the external policy's action.
        cmd = w.decision(s, {}, "blind")
        cmd["ego"] = dict(a=accel, steer=angle, reason="external")
        if lead_accel is not None:
            cmd["A9"] = dict(a=lead_accel, steer=cmd["A9"]["steer"], reason="intervention")
        if self._pickup in w.roles:
            cmd[self._pickup] = dict(a=0. if pickup_accel is None else pickup_accel,
                                     steer=0., reason="intervention")
        state, hit = w.step(s, cmd)
        return self._observe(state, hit, cmd, lead=lead_accel is not None)
