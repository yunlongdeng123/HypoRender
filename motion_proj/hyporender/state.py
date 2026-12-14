"""Value objects on the simulator / renderer boundary. No model imports."""
from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np


def rigid(value, context):
    m = np.asarray(value, dtype=np.float64)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], (0, 0, 0, 1), rtol=0, atol=1e-9)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(m[:3, :3]) < 0):
        raise ValueError(f"{context}: expected rigid map transform")
    # bytes owns the buffer. A consumer cannot undo a write-protection flag.
    return np.frombuffer(m.tobytes(), dtype=np.float64).reshape(4, 4)


@dataclass(frozen=True, eq=False)
class Actor:
    track_id: str
    kind: int
    dims: tuple
    active: bool
    source: str
    pose: np.ndarray


@dataclass(frozen=True, eq=False)
class Snapshot:
    branch: str
    step: int
    raw: int
    time_s: float
    ego_pose: np.ndarray
    speed_mps: float
    actors: Mapping[str, Actor]
    digest: str

    @property
    def state_id(self):
        return f"waymo-val-065/{self.branch}/{self.step}/{self.digest}"

    @classmethod
    def capture(cls, data, *, branch, step):
        """Copy and validate the full frame before the first camera is queried."""
        raw = data["raw"]
        if (not isinstance(branch, str) or not branch or "/" in branch or
                type(step) is not int or step < 0 or type(raw) is not int or not 0 <= raw < 199):
            raise ValueError("Invalid branch, step or raw index")
        time_s, speed = data["time_s"], data["speed_mps"]
        if not all(not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in (time_s, speed)):
            raise ValueError(f"raw{raw:03d}: invalid time or speed")
        ego = rigid(data["ego_pose"], f"raw{raw:03d} ego")
        actors, tracks, records = {}, set(), []
        for alias, item in sorted(data["actors"].items()):
            where = f"raw{raw:03d} {alias}"
            try:
                actor = Actor(item["track_id"], item["kind"], tuple(map(float, item["dims"])),
                              item["active"], item["source"], rigid(item["pose"], where))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{where}: invalid actor fields: {exc}") from exc
            if (not isinstance(alias, str) or not alias or alias == "ego" or
                    not isinstance(actor.track_id, str) or not actor.track_id or actor.track_id in tracks
                    or type(actor.active) is not bool or type(actor.kind) is not int
                    or actor.kind not in (1, 2, 4) or len(actor.dims) != 3
                    or not all(math.isfinite(x) and x > 0 for x in actor.dims)
                    or actor.source not in ("controller", "log", "intervention")
                    or (not actor.active and actor.source != "intervention")):
                raise ValueError(f"{where}: invalid identity, dimensions or control source")
            actors[alias] = actor
            tracks.add(actor.track_id)
            records.append((alias, actor.track_id, actor.kind, actor.dims, actor.active,
                            actor.source, actor.pose.tolist()))
        # Branch names and private physical labels never enter the content hash.
        raw_bytes = json.dumps([raw, float(time_s), ego.tolist(), float(speed), records],
                               separators=(",", ":"), allow_nan=False).encode()
        return cls(branch, step, raw, float(time_s), ego, float(speed),
                   MappingProxyType(actors), hashlib.sha256(raw_bytes).hexdigest())
