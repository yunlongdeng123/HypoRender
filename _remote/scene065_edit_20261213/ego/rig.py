"""Render audited 35K ego/a9 trajectories at the original three exposure times.

Import this adapter before constructing the native runtime, which swaps in S1's
own scene package. Only Rig construction loads CUDA and the frozen checkpoint.
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "single")]
from geometry import CAMS, MODEL, N, TRACK_SHA, VIEWS_SHA, camera_fingerprint, require, sha
import native

gpu = native.gpu
CAMERAS = ("front_left", "front", "front_right")
PLAN_FILES = ("profiles.json", "causal.json")
INPUTS = (*PLAN_FILES, "geometry.json")
OFFSET_SHA = "9cd1d545617442e29ca2ddd21f99b6034c0688bce8d9e3a7aec12b7bf2e4ab5a"


def _read(checks_dir):
    return {name: (Path(checks_dir) / name).read_bytes() for name in (*INPUTS, "rig.json")}


def _bind(files):
    receipt = json.loads(files["rig.json"])
    report = json.loads(files["geometry.json"])
    require(receipt["schema"] == "scene065.ego.rig.v1" and receipt["cpu_dispatch_pass"] is True
            and receipt["input_sha256"] == {f: sha(files[f]) for f in INPUTS}
            and report["plans"] == {f: sha(files[f]) for f in PLAN_FILES}, "Outdated audit")
    require(report["checkpoint_sha256"] == receipt["checkpoint_sha256"] == MODEL
            and report["tracks_sha256"] == TRACK_SHA and report["views_sha256"] == VIEWS_SHA
            and report["cameras"]["count"] == 3*N
            and report["cameras"]["fingerprint"] == receipt["camera_fingerprint"], "Scene mismatch")
    offsets = np.asarray(receipt["map_offsets_m"], dtype="<f8")
    require(offsets.shape == (N, 3) and sha(offsets.tobytes()) == OFFSET_SHA, "Wrong map offsets")
    plans = {}
    for f in PLAN_FILES:
        doc = json.loads(files[f])
        require(doc["scene"] == "waymo-val-065" and doc["checkpoint_sha256"] == MODEL
                and doc["tracks_sha256"] == TRACK_SHA and not plans.keys() & doc["branches"].keys(),
                "Mismatched or duplicate profile")
        plans.update(doc["branches"])
    require(set(plans) == set(report["cases"]) and "log" in plans, "Missing geometry evidence")
    ref = report["cases"]["log"]["rows"]
    times = [r["time_s"] for r in plans["log"]["rows"]]
    require(len(times) == N and times[0] == 0 and np.allclose(np.diff(times), .1, rtol=0, atol=.001),
            "Bad scene clock")
    approved = {}
    for name, case in plans.items():
        audit = report["cases"][name]
        r, rows, checked = audit["summary"], case["rows"], audit["rows"]
        require([x["raw"] for x in rows] == [x["raw"] for x in checked] == list(range(N))
                and np.allclose([x["time_s"] for x in rows], times, rtol=0, atol=1e-8), "Retimed profile")
        if not (r["clear"] is True and r["two_m_longitudinal"] is True
                and r["contact_frames"] == r["uncertified_intervals"] == 0
                and r["swept_lower_m"] > 0 and r["rig_error_m"] < 1e-8
                and min(r["min_forward_m"], r["min_rear_m"]) >= 2.
                and min(x["ego_to_a9_m"] for x in checked) >= 2.
                and min(x["a0_to_ego_m"] for x in checked if x["a0_to_ego_m"] is not None) >= 2.):
            continue
        translations = np.array([[x["ego_delta_map_m"], x["a9_delta_map_m"]] for x in rows], float)
        require(translations.shape == (N, 2, 3) and np.isfinite(translations).all()
                and not translations[:, :, 2].any(), "Invalid map translations")
        for j, key in enumerate(("ego_box", "a9_box")):
            base = np.array([x[key] for x in ref])
            base[:, :2] += translations[:, j, :2]
            # Both box tables round coordinates independently to micrometres.
            require(np.allclose(base, [x[key] for x in checked], rtol=0, atol=1.1e-6),
                    "Motion differs from checked physical states")
        translations.setflags(write=False)
        approved[name] = translations
    require("log" in approved and not approved["log"].any(), "Missing original replay")
    offsets.setflags(write=False)
    return approved, offsets, receipt["camera_fingerprint"]


class Rig:
    """One worker per process. Requests never advance other actors or the exposure clock."""

    def __init__(self, checks_dir):
        self._motion, self._offsets, self.fingerprint = _bind(_read(checks_dir))
        self.cases = tuple(self._motion)
        require(native.TAGS["a9"] == gpu.NAMES["a9"] == 10 and gpu.CAMS == CAMS, "Scene registry")
        self.native = native.Native()
        rt = self.native.rt
        require(self.native.checkpoint == MODEL and
                camera_fingerprint(self.native.views.values()) == self.fingerprint, "Camera fingerprint")
        # Verify all source cameras before the first edit, then check each queried
        # physical object again. Do not keep 597 extra image tensors in a cache.
        with gpu._LOCK, rt.torch.no_grad():
            for i in range(N):
                for name in CAMS:
                    self._physical(i, name)

    def _physical(self, raw, name):
        rt = self.native.rt
        row = self.native.views[raw, name]
        cam = rt.b.scene.get_physical(raw, name)
        K, anchor_pose = gpu.calibration(row)
        # The legacy S1 model uses one normalization at raw070. Keep that origin
        # for model-space checks, and use per-raw offsets in the returned map pose.
        expected = rt.model_from_map @ anchor_pose
        expected[:3, :3] /= rt.b.scale
        require(not cam.legacy_front and (cam.raw, cam.camera_name) == (raw, name)
                and (cam.image_width, cam.image_height) == (480, 320)
                and abs(float(cam.timestamp) - row["model_timestamp"]) < 1.e-7
                and np.allclose([cam.fx, cam.fy, cam.cx, cam.cy],
                                [K[0, 0], K[1, 1], K[0, 2]+.5, K[1, 2]+.5], rtol=0, atol=1.e-6)
                and np.allclose(gpu._array(cam.c2w), expected, rtol=0, atol=2.e-5),
                f"Physical camera mismatch at raw{raw:03d} {name}")
        pose = np.array(row["T_source_world_from_camera"], dtype=float)
        pose[:3, 3] += self._offsets[raw]
        return cam, K, pose

    def render(self, case, raw, cameras=CAMERAS, layers=False):
        """Return the original native.render fields, keyed by the requested camera names."""
        require(isinstance(case, str) and case in self._motion, "Unknown or unapproved case")
        require(type(raw) is int and 0 <= raw < N and type(layers) is bool, "Invalid raw or layers")
        require(isinstance(cameras, (tuple, list)) and cameras and all(c in CAMERAS for c in cameras)
                and len(set(cameras)) == len(cameras), "Choose distinct physical camera names")
        shift, move = self._motion[case][raw]
        delta = np.eye(4)
        delta[:3, 3] = shift
        motions = {}
        a9 = native.TAGS["a9"]
        if move.any():
            motions[a9] = np.eye(4)
            motions[a9][:3, 3] = move
        result = {}
        rt = self.native.rt
        with gpu._LOCK, rt.torch.no_grad():
            for key in cameras:
                index = CAMERAS.index(key)
                name = CAMS[index]
                camera, K, pose = self._physical(raw, name)
                if motions:
                    bank = rt.b.bank
                    require(bool(bank.pose(camera.timestamp)[2][bank.index[a9]]),
                            f"a9 absent at raw{raw:03d} {name}")
                exposure = native._Exposure(rt, camera)
                # A single native query applies both effects to the same world,
                # including the actor bank consulted by the shadow receiver.
                view = exposure._query(delta, motions, set(), (0,) if layers else None)
                if layers:
                    static = view.pop("parts")[0]
                    view.update({"static_"+k: value for k, value in static.items()})
                error = None
                if not motions and not shift.any():
                    require(np.array_equal(view["rgb"], self.native.gold(raw, index)),
                            f"Original 35K replay mismatch raw{raw:03d} {name}")
                    error = 0
                pose[:3, 3] += shift
                view.update(raw=raw, camera=name, timestamp=float(camera.timestamp), K=K,
                            T_map_camera=pose, shadow=exposure.last_shadow, gold_max_error=error,
                            checkpoint=MODEL)
                result[key] = view
        return result
