"""One-way snapshot -> camera -> policy interface for the scene-065 CPU loop."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from .s1 import CAMERAS, CHECKPOINT
from .state import Snapshot, rigid


def _digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@dataclass(frozen=True)
class Observation:
    state: Snapshot
    views: dict

    def act(self, policy):
        # Explicit allowlist: no track, owner, pose, branch, depth or future frame.
        return policy.act({name: self.views[name]["rgb"].copy() for name in CAMERAS},
                          self.state.speed_mps)

    def audit(self):
        result = {}
        for key, v in self.views.items():
            result[key] = dict(
                exposure_s=float(v["exposure_s"]), physics_only=list(v["physics_only"]),
                unavailable=list(v["unavailable"]),
                sha256={k: _digest(v[k]) for k in ("rgb", "owner", "depth", "alpha", "K", "T_map_camera")},
                pixels={name: int(np.count_nonzero(v["owner"] == tag))
                        for name, tag in v["owner_ids"].items() if name in ("a3", "a9", "a20")})
        return result


def observe(renderer, state, reference):
    """Check a complete native triplet before any camera reaches the driver."""
    if (getattr(renderer, "offline_only", None) is not False or
            getattr(renderer, "causal", None) is not True or
            getattr(renderer, "source", None) != "s1_35k_cpu"):
        raise ValueError("Only the native S1 CPU path is enabled for this loop")
    if (state.raw, state.time_s, state.step) != (reference.raw, reference.time_s, reference.step):
        raise ValueError(f"{state.state_id}: mismatched reference time")
    if state.actors.keys() != reference.actors.keys():
        raise ValueError(f"{state.state_id}: incomplete roster")
    for name, a in state.actors.items():
        ref = reference.actors[name]
        if (ref.source != "log" or not ref.active or ref.track_id != a.track_id or ref.kind != a.kind
                or (a.source == "log" and not np.array_equal(ref.pose, a.pose))):
            raise ValueError(f"{state.state_id}: invalid binding or log pose for {name}")
    views = renderer.render(state, reference)
    if set(views) != set(CAMERAS):
        raise ValueError("Incomplete camera triplet")
    for name, v in views.items():
        context = f"{state.state_id} {name}"
        if (v["raw"] != state.raw or v["checkpoint"] != CHECKPOINT
                or not np.isfinite(v["exposure_s"]) or v["K"].shape != (3, 3)
                or not np.isfinite(v["K"]).all() or min(v["K"][0, 0], v["K"][1, 1]) <= 0):
            raise ValueError(context + ": invalid time, checkpoint or intrinsics")
        rigid(v["T_map_camera"], context)
        for k in ("owner", "depth", "alpha", "rgb"):
            a = v[k]
            shape = (320, 480, 3) if k == "rgb" else (320, 480)
            if (a.shape != shape or (k in ("owner", "rgb") and a.dtype != np.uint8)
                    or (k in ("alpha", "depth") and a.dtype.kind != "f")
                    or not np.isfinite(a).all()):
                raise ValueError(context + ": bad " + k)
        for alias, tag in v["owner_ids"].items():
            if ((alias not in state.actors or not state.actors[alias].active)
                    and np.any(v["owner"] == tag)):
                raise ValueError(context + ": inactive owner " + alias)
    return Observation(state, views)


class ClosedLoop:
    """The external simulator alone advances time. Render and action are separate."""

    def __init__(self, world, renderer, policy):
        self.world, self.renderer, self.policy = world, renderer, policy
        self.current = None

    def _bind(self, data, branch, step):
        s = Snapshot.capture(data, branch=branch, step=step)
        if s.raw != 70 + step or abs(s.time_s - step * .1) > 1e-8:
            raise ValueError(f"{s.state_id}: expected a 10 Hz step from raw070")
        metrics = data["metrics"]
        if metrics["occupied_centres"] != sum(a.active for a in s.actors.values()):
            raise ValueError(f"{s.state_id}: physical roster mismatch")
        self.current, self.metrics = s, metrics
        return s

    def reset(self, branch, **options):
        self.current = None
        return self._bind(self.world.reset(**options), branch, 0)

    def query(self):
        s = self.current
        if s is None:
            raise RuntimeError("Reset the simulator first")
        ref = Snapshot.capture(self.world.reference(s.raw), branch="log", step=s.step)
        return observe(self.renderer, s, ref)

    def step(self, observation, action, **interventions):
        if self.current is None or observation.state is not self.current:
            raise ValueError("Stale observation or wrong branch")
        s = self.current
        self.current = None  # a failed external transition requires an explicit reset
        data = self.world.step(action["acceleration"], action["steering"], **interventions)
        return self._bind(data, s.branch, s.step + 1)

    def rollout(self, branch, steps, intervention, *, replay=None, on_frame=None, **options):
        """Replay replaces executed ego actions only. Still measure the visual policy."""
        self.reset(branch, **options)
        rows = []
        for i in range(steps + 1):
            s = self.current
            t = perf_counter()
            ob = self.query()
            t1 = perf_counter()
            info = ob.audit()
            row = dict(state_id=s.state_id, digest=s.digest, raw=s.raw, step=i, time_s=s.time_s,
                       views=info, metrics=self.metrics, speed_mps=s.speed_mps,
                       ego_xyz=s.ego_pose[:3, 3].tolist(),
                       actors={k: dict(xyz=a.pose[:3, 3].tolist(), active=a.active, source=a.source)
                               for k, a in s.actors.items() if k in ("a0", "a3", "a9", "a20")},
                       render_s=t1-t)
            rows.append(row)
            if on_frame:
                on_frame(branch, ob)
            if i == steps or self.metrics["collision"]:
                break
            t = perf_counter()
            decision = ob.act(self.policy)
            row.update(decision=decision, policy_s=perf_counter()-t)
            executed = decision if replay is None else replay[i]["executed"]
            row["executed"] = {key: executed[key] for key in ("acceleration", "steering")}
            row["intervention"] = intervention(i)
            t = perf_counter()
            self.step(ob, row["executed"], **row["intervention"])
            row["simulation_s"] = perf_counter()-t
        return rows
