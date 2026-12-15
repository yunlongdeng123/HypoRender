"""Scene-065 physical steering and lane-entry probes, CPU only.

Copy this file and tri_lane_change.json into a new progressive/lane_render01
directory. With the drivingeditor Python in that directory, run e.g.

  CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      taskset -c 88,89 nice -n 15 python -Bu lane_render.py

The first panel row is the unedited timed CPU render, the second the edited
render. No reference imagery is used as input to the rasterizer.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROG = HERE if (HERE/"native_adapter.py").is_file() else HERE.parent
sys.path.insert(0, str(PROG))
import native_adapter as na
if os.name == "posix":
    import cpu_replay as replay  # Linux rasterizer. Geometry also runs on Windows.
from schedule import CAM, MODEL, require
from scene import NAMES, read, rigid, sha


PROBES = dict(right065=(0, 19, 32, 44, 60, 100),
              right_merge=(0, 30, 55, 69, 72, 81, 109, 146, 198))
POSE_SHA = "f51d865b1630b18b513a011b50b2ced097873780783f48bea503eb93d4792ed7"
REPLAY_SHA = "76f5e166b8a8373bf0ee8eb2c62727728783436a4bf6329f9eb388449745a3a8"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                      separators=(",", ":")).encode()).hexdigest()


def translation(xyz):
    result = np.eye(4)
    result[:3, 3] = xyz
    return result


def edit_pose(logged, row):
    """Rear-axle motion. The yaw increment is around the map z axis."""
    original = rigid(logged)
    step = np.asarray(row["ego_delta_map_m"], float)
    angle = float(row["ego_delta_yaw_rad"])
    require(step.shape == (3,) and step[2] == 0 and np.isfinite(step).all()
            and np.isfinite(angle), "Invalid lane motion")
    c, s = np.cos(angle), np.sin(angle)
    result = original.copy()
    result[:3, 3] += step
    result[:2, :3] = np.array([[c, -s], [s, c]]) @ original[:2, :3]
    return rigid(result)


def camera_poses(logged, edited, cameras, offset, anchor_offset):
    """Return map and 35K-anchor transforms for one whole exposure triplet.

    The cached 35K cameras use raw070's map offset at every raw. Change the
    basis of the rigid edit before passing it to the raw070 rasterizer.
    """
    logged, edited = rigid(logged), rigid(edited)
    cameras = np.stack([rigid(T) for T in cameras])
    require(cameras.shape == (3, 4, 4), "One left, front and right triplet required")
    move = np.eye(4) if np.array_equal(logged, edited) else edited @ np.linalg.inv(logged)
    shifted = move @ cameras
    basis = translation(np.asarray(anchor_offset) - offset)
    delta = basis @ move @ np.linalg.inv(basis)
    error = np.max(abs(np.linalg.inv(logged) @ cameras - np.linalg.inv(edited) @ shifted))
    require(error < 1e-8 and np.max(abs(basis @ shifted - delta @ basis @ cameras)) < 1e-8,
            "Exposure rig changed")
    return shifted, rigid(delta), float(error)


class Route:
    def __init__(self, path):
        scene = na.check()
        plan = read(path)
        require(plan["schema"] == "scene065.lane_change.v1" and plan["frames"] == 199
                and plan["views_sha256"] == na.g.VIEWS_SHA and plan["checkpoint"] == MODEL
                and all(plan[k] == scene[k] for k in ("scene", "checkpoint", "tracks_sha256", "catalog_sha256"))
                and not plan["removed_actors"] and plan["other_actors_resimulated"] is False
                and plan["raw_clock"] == "unaltered", "Wrong lane-change source")
        self.plan = plan
        self.frames = json.loads(gzip.decompress((na.DATA/"physics/map_tracks.json.gz").read_bytes()))["frames"]
        self.views = {(v["raw"], v["camera"]): v for v in na.source_views()}
        self.offsets = np.array([r["map_offset"] for r in self.frames])
        self.ego = np.array([r["ego"] for r in self.frames], float)
        self.ego[:, :3, 3] += self.offsets
        require(np.max(abs(self.offsets[70] - na.gpu.OFFSET)) < 1e-9, "Unknown 35K origin")
        self.original, self.K, self.exposures = [], [], []
        for i, frame in enumerate(self.frames):
            views = [self.views[i, name] for name in na.g.CAMS]
            require(all(v["frame_timestamp_us"] == frame["timestamp_us"] and
                        abs((v["timestamp_s"] - frame["timestamp_us"] / 1e6) * 1e3
                            - v["exposure_offset_ms"]) < .001 for v in views), "Exposure mismatch")
            self.original.append(translation(self.offsets[i]) @ np.array(
                [v["T_source_world_from_camera"] for v in views]))
            self.K.append([na.gpu.calibration(v)[0] for v in views])
            self.exposures.append([v["model_timestamp"] for v in views])
        self.fp = scene["camera_fingerprint"]
        self.states = {}
        for case in PROBES:
            branch = plan["branches"][case]
            require(branch["geometry_pass"] is True and branch["probe_pass"] is True
                    and [r["raw"] for r in branch["rows"]] == list(range(199)), "Unaudited case")
            for i, row in enumerate(branch["rows"]):
                edited = edit_pose(self.ego[i], row)
                centre = (edited @ [1.458, 0, .9, 1])[:2]
                angle = np.arctan2(edited[1, 0], edited[0, 0])
                require(row["timestamp_us"] == self.frames[i]["timestamp_us"]
                        and np.max(abs(centre - row["ego_center_xy_m"])) < 1e-7
                        and abs(angle - row["ego_yaw_rad"]) < 1e-9 and row["min_sat_m"] > 0,
                        "Inconsistent physical state")
                self.states[case, i] = camera_poses(self.ego[i], edited, self.original[i],
                                                    self.offsets[i], self.offsets[70])


class TimedRig:
    """One timed 35K CPU worker for a physical camera. Inputs are immutable.

    Delegate all per-exposure actor poses, presence and shadows to Timed.
    Only inject the full SE(3) change immediately before 3D rasterization.
    """
    def __init__(self, route, k, scratch):
        self.route, self.k = route, k
        require(k in range(3), "Invalid camera")
        # Timed creates a temporary SH mapping. Keep that file in this job.
        factory = tempfile.TemporaryFile
        def private_tmp(*args, **kw):
            return factory(*args, **dict(kw, dir=scratch))
        with patch.object(tempfile, "TemporaryFile", private_tmp):
            self.rt = replay.Timed(k)
        self.backend, self.rt.b = self.rt.b, self
        expected = np.array([v[k] for v in route.original])
        expected[:, :3, 3] += route.offsets[70] - route.offsets
        require(np.max(abs(self.rt.data["camera"] - expected)) < 1e-8
                and np.max(abs(np.array(route.K)[:, k] - self.backend.K)) < .0001,
                "Camera pose cache disagrees with physical exposures")

    def render(self, D, motion, removed):
        self.actor_hash = digest([sorted(removed), {k: v.tolist() for k, v in motion.items()}])
        D = self.delta @ D
        self.error = float(np.max(abs(D @ self.backend.T - self.expected)))
        # The frozen CPU anchor was exported as float32 in local axes.
        require(self.error < .001, "Raster camera differs from requested physical pose")
        self.view = self.backend.render(D, motion, removed)
        return self.view

    def query(self, i, case=None):
        require(type(i) is int and 0 <= i < 199, "Invalid original raw")
        route = self.route
        poses, self.delta, _ = (route.states[case, i] if case else
                                (route.original[i], np.eye(4), 0.))
        self.expected = translation(route.offsets[70] - route.offsets[i]) @ poses[self.k]
        self.rt.render(i, dict(raw=i, ego_delta_map_m=[0.]*3, a9_delta_map_m=[0.]*3))
        v = self.view
        require(all(np.isfinite(v[k]).all() for k in ("rgb", "depth", "alpha")), "Invalid raster")
        return dict(v, T_map_camera=poses[self.k], K=route.K[i][self.k],
                    exposure=route.exposures[i][self.k], camera=CAM[self.k], raw=i,
                    actors=self.actor_hash, pose_error=self.error,
                    shadow=hashlib.sha256(self.backend.last_shadow.tobytes()).hexdigest())


def road_points(route):
    """Independent sparse LiDAR support with source class/instance screening."""
    points = []
    for raw in (*range(0, 199, 10), 198):
        for k, name in enumerate(na.g.CAMS):
            row = route.views[raw, name]
            for key in ("depth", "semantic", "instance", "valid"):
                require(sha(row[key]) == row["input_sha256"][key], "Changed road support")
            with np.load(row["depth"], allow_pickle=False) as archive:
                depth = archive["depth"]
            sem = np.load(row["semantic"], allow_pickle=False)
            with Image.open(row["valid"]) as valid, Image.open(row["instance"]) as inst:
                mask = ((np.asarray(valid) > 0) & (np.asarray(inst) == 0) & (sem == 0)
                        & (depth > 2.5) & (depth < 32))
            y, x = np.nonzero(mask)
            x, y = x[::4], y[::4]
            rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(route.K[raw][k]).T
            T = route.original[raw][k]
            points.append(rays * depth[y, x, None] @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(points)


def road_check(view, points):
    """Z-buffer road samples, mask rendered vehicle owners, record weak support.

    A static non-road occluder can also cause depth mismatch. Do not interpret
    disagreement as collision or project RGB back into the rendered scene.
    """
    T, K = view["T_map_camera"], view["K"]
    xyz = (points - T[:3, 3]) @ T[:3, :3]
    xyz = xyz[(xyz[:, 2] > 2.5) & (xyz[:, 2] < 28)]
    u, v = np.rint((xyz @ K.T)[:, :2] / xyz[:, 2:]).astype(int).T
    keep = (u >= 0) & (u < 480) & (v >= 160) & (v < 320)
    z = np.full((320, 480), np.inf)
    np.minimum.at(z, (v[keep], u[keep]), xyz[keep, 2])
    static = np.isfinite(z) & (view["owner"] == 0)
    valid = static & (view["alpha"] >= .8)
    err = abs(z[valid] - view["depth"][valid])
    gray = view["rgb"][valid] @ [.299, .587, .114]
    return dict(projected=int(np.isfinite(z).sum()), static=int(static.sum()), supported=len(err),
                depth_abs_p50_p90_m=np.percentile(err, [50, 90]).round(4).tolist() if len(err) else None,
                luma_under40_fraction=round(float((gray < 40).mean()), 5) if len(err) else None)


def capture(route, points, k, output, panels):
    worker = TimedRig(route, k, output)
    manifest = read(replay.REF/"manifest.json")
    require(manifest["sha256"] == MODEL and not manifest["engineering"], "Wrong gold reference")
    results = {}
    for case, frames in PROBES.items():
        for i in frames:
            require(sha(replay.REF/f"raw{i:03d}.png") == manifest["frames"][i]["sha256"], "Changed gold")
            base, edited, restored = worker.query(i), worker.query(i, case), worker.query(i)
            cal = replay.delta(base["rgb"], replay.gold(i, k))
            require(cal["mae"] < .12 and cal["p999"] <= 6, f"35K replay drift {case}/{i}/{k} {cal}")
            require(all(base[m] == edited[m] == restored[m] for m in ("exposure", "actors", "shadow"))
                    and all(np.array_equal(base[m], restored[m]) for m in ("rgb", "depth", "owner", "alpha")),
                    "Original scene changed during edit")
            changed = int(np.any(base["rgb"] != edited["rgb"], 2).sum())
            if np.array_equal(route.states[case, i][1], np.eye(4)):
                require(changed == 0, "Shifted original frame")
            else:
                require(changed > 0, "Ignored pose edit")
            def visible(view):
                return {a:int(np.sum((view["owner"] == NAMES[a]) & (view["alpha"] > .15)))
                        for a in ("a3", "a9", "a20", "a17", "a28") if a in NAMES}
            panel = panels.setdefault((case, i), np.empty((640, 1440, 3), np.uint8))
            panel[:, 480*k:480*(k+1)] = np.vstack([base["rgb"], edited["rgb"]])
            results[case, i] = dict(camera=CAM[k], exposure=edited["exposure"], calibration=cal,
                render_pose_max_error=edited["pose_error"], changed_px=changed,
                actor_pose_hash=edited["actors"], restored=True, shadows_equal=True,
                T_map_camera=edited["T_map_camera"].round(10).tolist(),
                rgb_sha256=hashlib.sha256(edited["rgb"].tobytes()).hexdigest(),
                visibility_px=dict(log=visible(base), edited=visible(edited)),
                road=dict(log=road_check(base, points), edited=road_check(edited, points)))
            print(case, i, CAM[k], changed, "gold", round(cal["mae"], 5), flush=True)
    if hasattr(worker.rt, "temp"):
        worker.rt.temp.close()
    worker.rt.b = worker.backend
    return results


def run():
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            len(os.sched_getaffinity(0)) <= 2 and HERE != PROG, "Use an isolated 2-CPU worker")
    start = time.monotonic()
    path = HERE/"tri_lane_change.json"
    route = Route(path)
    pose_path = replay.CHECKS/"poses.json"
    require(sha(pose_path) == POSE_SHA and sha(replay.__file__) == REPLAY_SHA, "Unpinned CPU runtime")
    poses = read(pose_path)
    require(poses["cameras"] == route.fp and poses["checkpoint"] == MODEL and poses["exposures"] == 597
            and all(sha(replay.cpu_backend.ANCHOR/name) == h for name, h in poses["assets"].items()),
            "35K CPU assets changed")
    points = road_points(route)
    require(len(points) > 0, "No road support")
    output = HERE/"probe"
    output.mkdir()
    panels = {}
    reports = [capture(route, points, k, output, panels) for k in range(3)]
    rows = []
    for (case, raw), panel in panels.items():
        name = f"{case}_{raw:03d}.png"
        row = route.plan["branches"][case]["rows"][raw]
        views = [report[case, raw] for report in reports]
        require([v["camera"] for v in views] == list(CAM), "Camera order")
        rows.append(dict(case=case, raw=raw, timestamp_us=row["timestamp_us"],
                         delta_m=row["ego_delta_map_m"], yaw_deg=float(np.degrees(row["ego_delta_yaw_rad"])),
                         min_sat_m=row["min_sat_m"], rig_error=route.states[case, raw][2],
                         traffic_hash=digest(route.frames[raw]["boxes"]), views=views,
                         panel=name, sha256=replay.encode(panel, output/name)))
    require(all(len({r["views"][k]["actor_pose_hash"] for r in rows}) > 1 for k in range(3)),
            "Frozen traffic")
    data = dict(schema="scene065.lane_render.v1", checkpoint=MODEL, plan_sha256=sha(path),
                renderer_sha256=sha(__file__), pose_sha256=POSE_SHA, replay_sha256=REPLAY_SHA,
                camera_fingerprint=route.fp, cameras=list(CAM), cpu_affinity=sorted(os.sched_getaffinity(0)),
                gpu_queries=0, recam_queries=0, training=0, native_edited_frames=len(rows)*3,
                road_points=len(points), cpu_replay_verified=True, appearance_pass=None,
                review="Logged above, edited below. Native 35K CPU only. No visual or closed-loop approval.",
                road_source="Static semantic road LiDAR samples, every tenth raw and 198, all three cameras. "
                            "Median and P90 absolute camera-z mismatch on supported static projections.",
                elapsed_s=round(time.monotonic()-start, 3), rows=rows)
    with (output/"tri_lane_render.json").open("x", encoding="utf8") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
    print("CPU native triplets", len(rows), "elapsed", data["elapsed_s"], flush=True)


if __name__ == "__main__":
    run()
