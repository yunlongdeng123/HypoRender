"""Scene-065 CPU ablation on raw072 and raw198. Launch like lane_render.py.

Run in a fresh progressive/lane_anchor01 beside the read-only lane_render01.
Both camera and active actors move between 35K coordinate charts. Physical
map poses, original times, rig and edit stay fixed. Static Gaussians stay
frozen. This is a local approximation, not a global map deformation.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"lane_render01" if HERE.name == "lane_anchor01" else HERE
sys.path.insert(0, str(SOURCE))
import lane_render as lr
from lane_render import CAM, MODEL, digest, edit_pose, read, require, sha, translation


def station(route, raw, case):
    """Interpolate the map offset at the new rear-axle station, before parking."""
    angle = route.plan["map"]["forward_yaw_rad"]
    axis = np.array([np.cos(angle), np.sin(angle)])
    positions = route.ego[:, :2, 3]
    along = (positions - positions[0]) @ axis
    stop = np.flatnonzero(np.diff(along) <= 0)
    n = int(stop[0]+1) if len(stop) else len(along)
    pose = edit_pose(route.ego[raw], route.plan["branches"][case]["rows"][raw])
    target = float((pose[:2, 3] - positions[0]) @ axis)
    require(along[0] <= target <= along[n-1], "Outside observed station range")
    location = float(np.interp(target, along[:n], np.arange(n)))
    reference = np.array([np.interp(target, along[:n], series) for series in route.offsets[:n].T])
    return location, route.offsets[raw] - reference


class StationRig(lr.TimedRig):
    shift = None

    def render(self, D, motion, removed):
        if self.shift is None:
            return super().render(D, motion, removed)
        A = translation(self.shift)
        active = self.backend.tags - removed
        require(active and set(motion) <= active, "Inconsistent actor set")
        adjusted = {int(k): A @ motion.get(k, np.eye(4)) for k in active}
        # Compare the full actor-to-camera transforms, including the local
        # axes. A translation of the optical centre alone fails this test.
        C = self.delta @ D @ self.backend.T
        old = np.linalg.inv(C)
        new = np.linalg.inv(A @ C)
        self.residual = max(float(np.max(abs(old @ motion.get(k, np.eye(4)) - new @ adjusted[k])))
                            for k in adjusted)
        require(self.residual < 1e-8, "Actor drift")
        self.count = len(active)
        self.expected = A @ self.expected
        self.delta = A @ self.delta
        return super().render(D, adjusted, removed)


def compare(initial, corrected, points):
    """Identical calibrated pixel positions and static support on both sides."""
    require(np.array_equal(initial["K"], corrected["K"])
            and np.array_equal(initial["T_map_camera"], corrected["T_map_camera"])
            and initial["exposure"] == corrected["exposure"], "Different camera or time")
    mask = (initial["owner"] != 0) | (corrected["owner"] != 0)
    a = np.minimum(initial["alpha"], corrected["alpha"])
    result = {k:lr.road_check(dict(v, owner=mask, alpha=a), points)
              for k, v in (("initial", initial), ("corrected", corrected))}
    require(result["initial"]["supported"] == result["corrected"]["supported"], "Support drift")
    return result


def pixels(view):
    return hashlib.sha256(view["rgb"].tobytes()).hexdigest()


def run():
    require(__debug__ and HERE.name == "lane_anchor01" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and len(os.sched_getaffinity(0)) <= 2, "Use a fresh two-CPU worker")
    start = time.monotonic()
    receipt = SOURCE/"probe/tri_lane_render.json"
    path = SOURCE/"tri_lane_change.json"
    data = read(receipt)
    require(sha(receipt) == "ce1d2ecb02a64c137cb150dac096499efd70158bdfd609e52dcc3bc1076ca6f9"
            and data["renderer_sha256"] == sha(lr.__file__) and data["plan_sha256"] == sha(path)
            and data["checkpoint"] == MODEL and data["cpu_replay_verified"]
            and sha(lr.replay.CHECKS/"poses.json") == lr.POSE_SHA
            and sha(lr.replay.__file__) == lr.REPLAY_SHA, "Changed control")
    route = lr.Route(path)
    points = lr.road_points(route)
    case = "right_merge"
    ids = (72, 198)
    previous = {r["raw"]: r for r in data["rows"] if r["case"] == case}
    output = HERE/"probe"
    output.mkdir()
    panels = {i:np.empty((640, 1440, 3), np.uint8) for i in ids}
    rows = {}
    for i in ids:
        ref, shift = station(route, i, case)
        rows[i] = dict(raw=i, case=case, station_raw=ref, shift_m=shift.tolist(), views=[],
                       traffic_hash=digest(route.frames[i]["boxes"]), panel=f"anchor_{i:03d}.png")
        require(rows[i]["traffic_hash"] == previous[i]["traffic_hash"], "Traffic changed")
    for k, cam in enumerate(CAM):
        worker = StationRig(route, k, output)
        for i in ids:
            ref = previous[i]["views"][k]
            initial = worker.query(i, case)
            require(pixels(initial) == ref["rgb_sha256"] and initial["actors"] == ref["actor_pose_hash"]
                    and lr.road_check(initial, points) == ref["road"]["edited"], "Replay mismatch")
            worker.shift = rows[i]["shift_m"]
            corrected = worker.query(i, case)
            worker.shift = None
            again = worker.query(i, case)
            require(all(np.array_equal(initial[key], again[key]) for key in
                        ("rgb", "depth", "alpha", "owner", "shadow", "actors")), "Restore failed")
            report = dict(camera=cam, active=worker.count, actor_camera_error=worker.residual,
                          pose_error=corrected["pose_error"], exposure=initial["exposure"],
                          road=compare(initial, corrected, points), initial_sha256=pixels(initial),
                          corrected_sha256=pixels(corrected), restored=True,
                          shadow_recomputed=initial["shadow"] != corrected["shadow"])
            rows[i]["views"].append(report)
            panels[i][:, 480*k:480*(k+1)] = np.vstack([initial["rgb"], corrected["rgb"]])
            print(i, cam, report["road"], flush=True)
        if hasattr(worker.rt, "temp"):
            worker.rt.temp.close()
        worker.rt.b = worker.backend
        del worker
    for i in ids:
        rows[i]["sha256"] = lr.replay.encode(panels[i], output/rows[i]["panel"])
    result = dict(schema="scene065.lane_anchor.v1", renderer_sha256=sha(__file__),
                  control_sha256=sha(receipt), plan_sha256=sha(path), checkpoint=MODEL,
                  method="Linear interpolation of 35K map offsets at the target rear-axle station, "
                         "shared model-space translation of cameras and moving instances",
                  support="Intersection of static LiDAR road projections with alpha >= 0.8 in both renders",
                  cameras=list(CAM), cpu_affinity=sorted(os.sched_getaffinity(0)), recam_queries=0,
                  gpu_queries=0, training=0, cpu_replay_verified=True, appearance_pass=None,
                  elapsed_s=round(time.monotonic()-start, 3), rows=list(rows.values()))
    with (output/"tri_lane_anchor.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
    print("Verified", result["elapsed_s"])


if __name__ == "__main__":
    run()
