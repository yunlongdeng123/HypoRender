"""Independent CPU audit of Waymo vehicle clocks. Does not supply training inputs."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from waymo_open_dataset import dataset_pb2 as pb

cv2.setNumThreads(1)
W = Path("/root/autodl-tmp/_wsjob")
OUT = W / "s1_unified_20261223/clock_check.json"
INDEX = W / "scene065_edit_20261213/metric/candidates.json"
SOURCES = {
    "065": (Path(json.loads((W / "s1_multiview_a9_20261204/data/receipt.json").read_bytes())["source"]),
            "15021599536622641101_556_150_576_150", 199,
            "286c3b2f627234a85a67005589b577bf4358e9a6a947aef2c42587807d1a1912"),
    "692": (W / "scene692_rebuild/data/source.tfrecord", "7458568461947999548_700_000_720_000", 198,
            "91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8")
}
FRONT = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pose(m):
    return np.asarray(m.transform, dtype=np.float64).reshape(4, 4)


def center(b):
    return np.array([b.center_x, b.center_y, b.center_z])


def world(tf, p):
    return tf[:3, :3] @ p + tf[:3, 3]


def scan(p):
    return 0.1 * (0.5 - np.arctan2(p[1], p[0]) / (2 * np.pi))


class Sensor:
    def __init__(self, c, im, t0):
        self.c = c
        self.ego_to_camera = np.linalg.inv(pose(c.extrinsic))
        self.rtl = c.rolling_shutter_direction == pb.CameraCalibration.RIGHT_TO_LEFT
        check(self.rtl or c.rolling_shutter_direction == pb.CameraCalibration.LEFT_TO_RIGHT,
              "Expect horizontal sensor readout")
        fx, fy, cx, cy, *d = c.intrinsic
        self.K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        self.dist = np.array(d, dtype=np.float64)
        self.origin = im.camera_trigger_time - t0 + 0.5 * im.shutter
        self.readout = im.camera_readout_done_time - im.camera_trigger_time - im.shutter
        self.t = im.pose_timestamp - t0
        self.tf = pose(im.pose)
        m = im.velocity
        self.v = np.array([m.v_x, m.v_y, m.v_z])
        self.w = np.array([m.w_x, m.w_y, m.w_z])
        check(0 < self.readout < .1 and 0 < self.t < .1, "invalid sensor clock")

    def observed(self, p):
        # A synced label is tested as an ego-frame observation at column time.
        # Projection of that local centre gives a timestamp shared by every method.
        x, y, z = world(self.ego_to_camera, p)
        q = np.array([-y, -z, x])
        uv = cv2.projectPoints(q, np.zeros(3), np.zeros(3), self.K, self.dist)[0][0, 0]
        col = (uv[0] + .5) / self.c.width
        frac = 1 - col if self.rtl else col
        return self.origin + self.readout * frac, x, uv

    def ego(self, t):
        # Full rotating lever arm is implicit in composing the extrapolated ego
        # with the camera extrinsic. Never add a second lever-arm correction.
        dt = t - self.t
        return (self.tf[:3, :3] @ Rotation.from_rotvec(self.w * dt).as_matrix(),
                self.tf[:3, 3] + self.v * dt)

    def predict(self, p0, v, anchor):
        # Independent check of the forward problem. No synchronized label here.
        t = self.t
        for _ in range(8):
            R, o = self.ego(t)
            q = R.T @ (p0 + v * (t - anchor) - o)
            new, z, uv = self.observed(q)
            if not np.isfinite(new) or z <= 0 or abs(new - self.t) > .2:
                return None
            if abs(new - t) < 1e-8:
                return new
            t = new
        return None


def records(source, scene_id, n, expected):
    h = hashlib.sha256()
    with source.open("rb") as f:
        for raw in range(n):
            header = f.read(12)
            size = struct.unpack("<QI", header)[0]
            check(0 < size < 64_000_000, "record length")
            buf = f.read(size + 4)
            h.update(header)
            h.update(buf)
            frame = pb.Frame.FromString(buf[:-4])
            check(frame.context.name == scene_id, "source id")
            yield raw, frame
        check(not f.read(1), "unexpected extra records")
    check(h.hexdigest() == expected, "source digest")


def observations(key):
    actors = {v:k for k, v in json.loads(INDEX.read_bytes())["aliases"].items()} if key == "065" else {}
    rows, tracks = [], {}
    counts = Counter()
    moves = {c: [] for c in FRONT}
    for raw, frame in records(*SOURCES[key]):
        ego = pose(frame.pose)
        top = next(pose(c.extrinsic)[:3, 3] for c in frame.context.laser_calibrations if c.name == pb.LaserName.TOP)
        images = {im.name: im for im in frame.images}
        t0 = frame.timestamp_micros * 1e-6
        sensors = {pb.CameraName.Name.Name(c.name): Sensor(c, images[c.name], t0)
                   for c in frame.context.camera_calibrations if pb.CameraName.Name.Name(c.name) in FRONT}
        for cam in FRONT:
            s = sensors[cam]
            moves[cam].append([s.t*1000, np.linalg.norm(ego[:3, 3]-s.tf[:3, 3])*100,
                               1000*(s.origin + .5*s.readout - s.t), s.readout*1000, float(s.rtl)])
        for obj in frame.laser_labels:
            if obj.type != 1:
                continue
            counts["vehicles"] += 1
            m = obj.metadata
            if not (m.HasField("speed_x") and m.HasField("speed_y")):
                counts["missing_speed"] += 1
                continue
            v = np.array([m.speed_x, m.speed_y, 0.])
            v3 = np.array([m.speed_x, m.speed_y, m.speed_z])
            a = center(obj.box)
            p = world(ego, a)
            tracks[raw, obj.id] = t0, p, v3, ego[:3, :3] @ v3
            name = obj.most_visible_camera_name
            if name not in FRONT:
                counts["other_camera_or_missing"] += 1
                continue
            if not obj.HasField("camera_synced_box") or obj.camera_synced_box.length <= 0:
                counts["missing_sync"] += 1
                continue
            synced = center(obj.camera_synced_box)
            s = sensors[name]
            t, z, uv = s.observed(synced)
            if not (z > 0 and 0 <= uv[0]+.5 < s.c.width and 0 <= uv[1]+.5 < s.c.height):
                counts["synced_center_out_of_frame"] += 1
                continue
            R, o = s.ego(t)
            reference = R @ synced + o
            anchor = scan(a)
            estimates = dict(unshifted=p, frame_start=p+v*t, mid_50ms=p+v*(t-.05),
                             sweep=p+v*(t-anchor), rotated_speed=p+(ego[:3,:3]@v)*(t-anchor),
                             sweep_xyz=p+v3*(t-anchor), top_origin=p+v*(t-scan(a-top)),
                             at_pose_time=p+v*(s.t-anchor))
            errors = {k: float(100*np.linalg.norm(estimate-reference)) for k, estimate in estimates.items()}
            check(np.isfinite(list(errors.values())).all(), "nonfinite prediction")
            solved = s.predict(p, v, anchor)
            counts["evaluated"] += 1
            if solved is None:
                counts["forward_solver_failure"] += 1
            rows.append(dict(raw=raw, camera=name, speed=float(np.linalg.norm(v)),
                             actor=actors.get(obj.id, obj.id), ego_speed=float(np.linalg.norm(s.v)),
                             errors=errors, anchor_ms=anchor*1000, capture_ms=t*1000,
                             solved_ms=None if solved is None else abs(t-solved)*1000,
                             solved_cm=None if solved is None else 100*np.linalg.norm(p+v*(solved-anchor)-reference),
                             frame_cm=100*np.linalg.norm(p-world(ego, synced)),
                             pose_cm=100*np.linalg.norm(p-world(s.tf, synced))))
    check(counts["vehicles"] == sum(counts[k] for k in ("missing_speed", "other_camera_or_missing",
          "missing_sync", "synced_center_out_of_frame", "evaluated")), "coverage accounting")
    return rows, tracks, moves, dict(counts)


def stats(values):
    x = np.asarray(values, np.float64)
    if not len(x):
        return None
    check(np.isfinite(x).all(), "nonfinite summary")
    return {k: round(float(v), 6) for k, v in zip(("mean", "p50", "p95"), (x.mean(), *np.percentile(x,[50,95])))}


def summarize(rows):
    out = dict(n=len(rows), raw_count=len({x["raw"] for x in rows}), actors=len({x["actor"] for x in rows}))
    if not rows:
        return out
    errors = {k:np.array([r["errors"][k] for r in rows]) for k in rows[0]["errors"]}
    out["error_cm"] = {k:stats(a) for k,a in errors.items()}
    out["sweep_better_than_unshifted"] = int((errors["sweep"] < errors["unshifted"] - 1e-8).sum())
    out["sweep_worse_than_unshifted"] = int((errors["sweep"] > errors["unshifted"] + 1e-8).sum())
    out["anchor_ms"] = stats([r["anchor_ms"] for r in rows])
    out["capture_ms"] = stats([r["capture_ms"] for r in rows])
    out["forward_n"] = sum(x["solved_ms"] is not None for x in rows)
    out["forward_error_cm"] = stats([x["solved_cm"] for x in rows if x["solved_cm"] is not None])
    out["forward_abs_dt_ms"] = stats([x["solved_ms"] for x in rows if x["solved_ms"] is not None])
    return out


def audit(key):
    rows, tracks, moves, counts = observations(key)
    fast = [x for x in rows if x["speed"] >= 4.]
    slow = [x for x in rows if x["speed"] < .1 and x["ego_speed"] >= 4.]
    def by_camera(group):
        return {c:summarize([r for r in group if r["camera"] == c]) for c in FRONT}
    def static_check(group):
        return dict(n=len(group), frame_pose=stats([r["frame_cm"] for r in group]),
                    image_pose=stats([r["pose_cm"] for r in group]),
                    column_pose=stats([r["errors"]["unshifted"] for r in group]))
    def by_actor(group):
        return {a:summarize([r for r in group if r["actor"]==a]) for a in sorted({r["actor"] for r in group})}
    speed = []
    for (i, k), (_, _, v, rv) in tracks.items():
        if np.linalg.norm(v) < 4 or (i-2,k) not in tracks or (i+2,k) not in tracks:
            continue
        ta, pa, *_ = tracks[i-2,k]
        tb, pb_, *_ = tracks[i+2,k]
        diff = (pb_ - pa)/(tb - ta)
        speed.append([np.linalg.norm(diff - v), np.linalg.norm(diff - rv)])
    actors = by_actor(fast)
    a = np.asarray(speed)
    source, scene, n, digest = SOURCES[key]
    cameras = {c: {k:stats(x) for k, x in zip(("pose_from_start_ms","pose_translation_from_frame_cm",
               "sensor_mid_minus_pose_ms","readout_ms","right_to_left"),np.array(m).T)}
               for c,m in moves.items()}
    return dict(source=str(source), sha256=digest, frames=n, scene=scene, counts=counts,
                cameras=cameras, velocity_fd_mps=dict(n=len(speed), direct=stats(a[:,0]), rotated=stats(a[:,1])),
                static_pose_check_cm={c:static_check([r for r in slow if r["camera"]==c]) for c in FRONT},
                all=summarize(rows), all_by_camera=by_camera(rows), fast=summarize(fast),
                fast_by_camera=by_camera(fast), fast_by_actor=actors,
                all_by_actor=by_actor(rows) if key == "065" else None,
                fast_fit=summarize([x for x in fast if x["raw"]%5!=4]),
                fast_holdout=summarize([x for x in fast if x["raw"]%5==4]),
                fast_actor_macro_mean_cm={k:round(float(np.mean([x["error_cm"][k]["mean"] for x in actors.values()])),6)
                                          for k in ("unshifted","frame_start","sweep")})


def main():
    base = "https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/"
    output = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  aliases=str(INDEX), aliases_sha256=hashlib.sha256(INDEX.read_bytes()).hexdigest(),
                  assumptions=[
                    "Diagnostic only. Same rows for every method. One vote per vehicle label, only its most visible front camera, positive depth and in-bounds synced centre. No score-driven exclusions. Fast is XY speed >=4 m/s. Also report equal-weight means over fast actors.",
                    "Frame pose transforms original ego-frame box to world. World velocity [speed_x,speed_y,0]. All dt relative to timestamp_micros in seconds. sweep = .1*(.5-atan2(y,x)/(2*pi)) uses box centre in frame coordinates, an estimate rather than a labelled timestamp.",
                    "Synced box interpreted in the ego frame at its observed column time. Verify on vehicles <0.1 m/s with ego >=4 m/s. Native Brown camera, t = trigger + shutter/2 + (done-trigger-shutter)*frac, frac=(u+.5)/width or 1-frac for reverse. Ego translated by world velocity and rotated by body angular velocity from image pose_timestamp.",
                    "Compare 3D centres in cm. Synced centre sets one observation time for all candidates. Forward also solves column time from predicted sweep-anchored centre alone and reports coverage. No synced labels passed to training. These reference boxes are derived labels, not independent physical observations.",
                    "unshifted leaves the world centre unchanged. frame_start, mid_50ms and sweep shift from the named anchor. rotated_speed additionally multiplies velocity by frame R, sweep_xyz retains vz, top_origin subtracts TOP origin before azimuth, at_pose_time targets camera pose time instead of column.",
                    "velocity_fd uses all vehicle tracks with XYZ speed >=4 m/s and +/-2 adjacent raw indices available. Compare 3D velocities to central differences of world centres over actual frame-start intervals. No camera visibility requirement.",
                    "This audit is independent of the training sampler, uses all labels for diagnostics, and keeps raw%5==4 separate for fast vehicles. It does not train or fit any thresholds."
                  ], references=[base+"dataset.proto#L315-L335", base+"dataset.proto#L366-L384",
                     base+"label.proto#L97-L124",base+"wdl_limited/camera/camera_model.cc#L216-L293"],
                  scenes={key:audit(key) for key in SOURCES})
    payload=(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    if OUT.exists():
        check(OUT.read_bytes()==payload, "Existing clock audit differs")
    else:
        with OUT.open("xb") as f:
            f.write(payload)
    for k,v in output["scenes"].items():
        print(k, v["counts"], v["fast"], v["velocity_fd_mps"])
    print("sha256", hashlib.sha256(payload).hexdigest(), len(payload))


if __name__=="__main__":
    main()
