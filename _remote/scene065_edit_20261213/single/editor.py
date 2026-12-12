"""One scene-065 intervention per call. All public identities are catalog names."""
from pathlib import Path
import json
import math
import numpy as np

from speed import CHECKPOINT, TRACK_SHA, A9, curve

HERE = Path(__file__).resolve().parent
CAMERAS = ("front_left", "front", "front_right")


def _check(value, message):
    if not value:
        raise ValueError(message)


class Editor:
    """Build one reusable GPU engine. Each raw is addressed independently."""

    def __init__(self, plan=HERE / "speed.json", renderer=None):
        if isinstance(plan, (str, Path)):
            plan = json.loads(Path(plan).read_bytes())
        _check(plan["scene"] == "waymo-val-065" and plan["actor"] == "a9" and plan["track_id"] == A9
               and plan["checkpoint_sha256"] == CHECKPOINT and plan["tracks_sha256"] == TRACK_SHA,
               "Plan identity does not match scene-065")
        # The stored 'window' belongs to the first ReCam input. Playback is all physical exposures.
        rows = plan["rows"]
        _check([r["raw"] for r in rows] == list(range(199)), "Need raw000 through raw198")
        self.raw_range = (0, 198)
        self._right = np.asarray([r["ego_right_map_m"] for r in rows], dtype=np.float64)
        self._move = np.asarray([r["a9_delta_map_m"] for r in rows], dtype=np.float64)
        _check(self._right.shape == self._move.shape == (199, 3)
               and np.allclose(np.linalg.norm(self._right, axis=1), 1, rtol=0, atol=1.e-7),
               "Bad rig axes")
        t = np.array([r["time_s"] for r in rows])
        yaw = np.array([r["a9_yaw_rad"] for r in rows])
        cfg = plan["control"]
        begin, end = cfg["start_raw"], cfg["end_raw"]
        _check(0 <= begin < end <= 198 and np.allclose(np.diff(t), .1, atol=.001)
               and plan["summary"]["swept_min_bound_m"] > 0, "Need checked exposure and motion plan")
        s, dv, _ = curve(t, begin, end, cfg["final_delta_m"])
        forward = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)))
        _check(np.isfinite(self._move).all() and np.allclose(self._move, forward*s[:, None])
               and np.allclose(dv, [r["a9_speed_delta_mps"] for r in rows]), "Inconsistent speed plan")
        if renderer is None:
            from native import Native
            renderer = Native()
        _check(renderer.checkpoint == CHECKPOINT, "Need the selected S1 35K render model")
        self.renderer = renderer

    def render(self, raw, *, speed=False, delete=None, right_m=None, cameras=CAMERAS, layers=False):
        """Return a dict keyed by camera name, in the specified order."""
        _check(type(raw) is int and 0 <= raw <= 198, "Invalid raw")
        _check(type(speed) is bool and type(layers) is bool, "Boolean switches required")
        _check(sum((speed, delete is not None, right_m is not None)) <= 1, "One edit at a time")
        _check(isinstance(cameras, (list,tuple)) and cameras and all(k in CAMERAS for k in cameras)
               and len(set(cameras)) == len(cameras), "Choose one or more different physical cameras")
        operation = {}
        if delete is not None:
            _check(type(delete) is str and delete.lower() in ("a7", "a9"), "Use catalog name a7 or a9")
            operation = dict(actor=delete.lower(), remove=True)
        elif speed:
            operation = dict(actor="a9", move=self._move[raw].tolist())
        elif right_m is not None:
            _check(type(right_m) in (int, float) and math.isfinite(right_m) and right_m >= 0,
                   "Expected nonnegative metres along ego right")
            operation = dict(shift=(self._right[raw]*right_m).tolist())
        return {k:self.renderer.render(raw, CAMERAS.index(k), layers=layers, **operation)
                for k in cameras}
