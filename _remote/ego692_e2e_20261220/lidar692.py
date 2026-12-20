"""Reconstruct sparse optical depth for scene 692, CPU only.

Range image geometry follows Waymo's frame_utils and range_image_utils
https://github.com/waymo-research/waymo-open-dataset/tree/master/src/waymo_open_dataset/utils
Camera associations use dataset.proto's camera_projection_compressed.
Timing follows Waymo's rolling shutter model and uses the known projected pixel
https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/camera/camera_model.cc
The full/ canvas and camera timestamps are checked against prepare.py's packets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from waymo_open_dataset import dataset_pb2 as wod

SCENE = "7458568461947999548_700_000_720_000"
SOURCE = "91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8"
FRAMES = sorted([*range(60, 116, 5), 96])
CAMERAS = {1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT"}
W, H = 1600, 900
LIMIT = 4.0  # corrected pixels, check against the exposure-pose projection
OPT = np.eye(4)
OPT[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def records(path, selected):
    require(sha(path) == SOURCE, "Unexpected scene.tfrecord content")
    with path.open("rb") as f:
        for raw in range(max(selected) + 1):
            n = struct.unpack("<Q", f.read(8))[0]
            require(0 < n < 64_000_000, "Invalid TFRecord length")
            f.seek(4, 1)
            if raw in selected:
                frame = wod.Frame.FromString(f.read(n))
                require(frame.context.name == SCENE, "Wrong scene")
                yield raw, frame
            else:
                f.seek(n, 1)
            f.seek(4, 1)


def matrix(blob, proto=wod.MatrixFloat):
    value = proto.FromString(zlib.decompress(blob))
    dtype = np.float64 if proto is wod.MatrixFloat else np.int32
    return np.asarray(value.data, dtype=dtype).reshape(value.shape.dims)


def pose(t):
    return np.asarray(t.transform).reshape(4, 4)


def apply(t, xyz):
    return xyz @ t[:3, :3].T + t[:3, 3]


def measurements(frame):
    """Return world points with both camera slots of each positive return."""
    calib = {c.name: c for c in frame.context.laser_calibrations}
    world, projected = [], []
    for laser in frame.lasers:
        c = calib[laser.name]
        mount = pose(c.extrinsic)
        correction = np.arctan2(mount[1, 0], mount[0, 0])
        # Waymo supplies a single pose map for both TOP returns.
        top = laser.name == wod.LaserName.TOP
        poses = matrix(laser.ri_return1.range_image_pose_compressed) if top else None
        for r in (laser.ri_return1, laser.ri_return2):
            ranges = matrix(r.range_image_compressed)[..., 0]
            cp = matrix(r.camera_projection_compressed, wod.MatrixInt32)
            h, w = ranges.shape
            require(cp.shape == (h, w, 6), "Range and projection shapes disagree")
            cp = cp.reshape(h, w, 2, 3)
            hit = ((cp[..., 0] >= 1) & (cp[..., 0] <= 3)).any(axis=-1)
            rows, cols = np.nonzero((ranges > 0) & hit)
            if not len(rows):
                continue
            inclinations = np.array(c.beam_inclinations)
            if not inclinations.size:
                step = (c.beam_inclination_max - c.beam_inclination_min) / h
                inclinations = c.beam_inclination_min + (np.arange(h) + 0.5) * step
            require(inclinations.size == h, "Unexpected beam count")
            inc = inclinations[::-1][rows]
            az = np.pi * (1.0 - (2 * cols + 1) / w) - correction
            radius = ranges[rows, cols]
            radial = radius * np.cos(inc)
            sensor = np.column_stack((radial * np.cos(az), radial * np.sin(az),
                                      radius * np.sin(inc)))
            vehicle = apply(mount, sensor)
            if top:
                p = poses[rows, cols]
                xyz = Rotation.from_euler("xyz", p[:, :3]).apply(vehicle) + p[:, 3:]
            else:
                xyz = apply(pose(frame.pose), vehicle)
            world.append(xyz)
            projected.append(cp[rows, cols])
    return np.concatenate(world), np.concatenate(projected)


def percentiles(values):
    return [round(float(x), 5) for x in np.percentile(values, [5, 50, 95, 99])]


def rolling_shutter(c, im, optical, view, uv, K, native, dist):
    """Get the optical vector at each sensor line's exposure midpoint."""
    d = c.rolling_shutter_direction
    C = wod.CameraCalibration
    if d == C.GLOBAL_SHUTTER:
        return optical
    axis = int(d in (C.TOP_TO_BOTTOM, C.BOTTOM_TO_TOP))
    reverse = d in (C.BOTTOM_TO_TOP, C.RIGHT_TO_LEFT)
    size = (c.width, c.height)[axis]
    edges = np.tile([c.width/2, c.height/2], (2, 1))
    edges[:, axis] = [0, size]
    rect = cv2.undistortPoints(edges[:, None], native, np.array(dist), P=K)[:, 0]
    span = rect[1, axis] - rect[0, axis]
    fraction = native[axis, 2]/size + (uv[:, axis] - K[axis, 2])/span
    if reverse:
        fraction = 1 - fraction
    readout = im.camera_readout_done_time - im.camera_trigger_time - im.shutter
    dt = (im.camera_trigger_time - im.pose_timestamp + im.shutter/2 + fraction*readout)[:, None]
    v = im.velocity
    rotation = pose(im.pose)[:3, :3]
    omega = rotation @ [v.w_x, v.w_y, v.w_z]
    arm = rotation @ pose(c.extrinsic)[:3, 3]
    velocity = np.array([v.v_x, v.v_y, v.v_z]) + np.cross(omega, arm)
    displaced = optical - dt * (view[:3, :3] @ velocity)
    return displaced - dt*np.cross(view[:3, :3] @ omega, displaced)


def camera_depth(c, im, decision, packet, xyz, cp):
    name = CAMERAS[c.name]
    params = packet["state"]["cam_params"][name]
    fx, fy, cx, cy, *dist = c.intrinsic
    native = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    scale = 880 / c.height
    expected = np.array([[fx * scale, 0, (cx - (c.width - 1)/2) * scale + (W - 1)/2],
                         [0, fy * scale, (cy - (c.height - 1)/2) * scale + (H - 1)/2],
                         [0, 0, 1]])
    K = np.asarray(params["K"])
    view = OPT @ np.linalg.inv(pose(c.extrinsic)) @ np.linalg.inv(pose(im.pose))
    require(np.allclose(K, expected, rtol=0, atol=1e-8), "Canvas mismatch")
    require(np.allclose(view @ pose(decision.pose), params["ego2camera"],
                        rtol=0, atol=1e-7), "Camera pose mismatch")
    require(abs(packet["age_s"][name] - (decision.pose_timestamp - im.pose_timestamp))
            < 1e-7, "Camera age mismatch")
    index, slot = np.nonzero(cp[..., 0] == c.name)
    observed = cp[index, slot, 1:].astype(np.float64)
    # Use original camera pixel indices, then invert the full/ remap.
    uv = cv2.undistortPoints(observed[:, None], native, np.array(dist), P=K)[:, 0]
    central = apply(view, xyz[index])
    optical = rolling_shutter(c, im, central, view, uv, K, native, dist)
    z = optical[:, 2]
    inside = (np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0) &
              (uv[:, 0] >= -0.5) & (uv[:, 0] < W - 0.5) &
              (uv[:, 1] >= -0.5) & (uv[:, 1] < H - 0.5))
    uv, z = uv[inside], z[inside]
    reference = (optical[inside] @ K.T)[:, :2] / z[:, None]
    prior = (central[inside] @ K.T)[:, :2] / central[inside, 2, None]
    error = np.linalg.norm(uv - reference, axis=1)
    keep = error <= LIMIT
    require(len(error) and np.median(error) < 2.0, f"{name} projection check failed")
    pixels, z = np.floor(uv[keep] + 0.5).astype(np.int32), z[keep]
    pixel_id = pixels[:, 1] * W + pixels[:, 0]
    order = np.lexsort((z, pixel_id))
    nearest = order[np.r_[True, np.diff(pixel_id[order]) != 0]]
    points = dict(u=pixels[nearest, 0].astype(np.float32),
                  v=pixels[nearest, 1].astype(np.float32),
                  z=z[nearest].astype(np.float32))
    meta = dict(official_projections=len(index), second_camera_slot=int(slot.sum()),
                central_pose_residual_px=percentiles(np.linalg.norm(uv - prior, axis=1)),
                in_canvas_positive_z=len(error), residual_px=percentiles(error),
                discarded_residual=int((~keep).sum()), valid_pixels=len(nearest),
                duplicate_pixel_hits=len(z)-len(nearest), depth_m=percentiles(points["z"]),
                coverage_pct=round(100 * len(nearest) / (W*H), 5))
    return points, meta


def write_points(path, points):
    # Replay is read-only for previous results. Detect stale or damaged files.
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **points)
    with np.load(path, allow_pickle=False) as loaded:
        require(set(loaded.files) == set(points), "Unexpected sparse depth fields")
        for k, v in points.items():
            data = loaded[k]
            require(data.dtype == np.float32 and np.array_equal(data, v),
                    f"Different depth payload at {path} {k}")
    return sha(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--frames", nargs="+", type=int, default=FRAMES)
    args = parser.parse_args()
    selected = sorted(set(args.frames))
    require(min(selected) >= 0 and max(selected) < 199, "Invalid raw index")
    cv2.setNumThreads(1)
    out = args.root / "lidar_sparse"
    out.mkdir(exist_ok=True)
    stats = dict(scene=SCENE, source_sha256=SOURCE, script_sha256=sha(Path(__file__)),
                 raws=selected, projection="full-height-v2", dimensions=[W, H],
                 fields="u,v float32 pixel indices in full/, z float32 optical depth in m",
                 method="Waymo both returns, both projection slots, TOP per-beam vehicle poses. "
                        "Use rolling shutter timing, first-order rotation and lever arm "
                        "velocity for optical depth, rectify official pixel "
                        "indices, keep nearest z per pixel. No label or densification.",
                 limits="Sparse support only. Beam-to-camera occlusions, mixed returns, motion "
                        "of other agents and rolling shutter can still cause mismatches. "
                        "Projection residual compares two reconstructions using the same calibration.",
                 percentiles=[5, 50, 95, 99], residual_gate_px=LIMIT, samples={})
    for raw, frame in records(args.root / "scene.tfrecord", selected):
        stem = f"raw{raw:03d}"
        packet = json.loads((args.root / "full" / (stem + ".json")).read_text())
        imgs = {i.name: i for i in frame.images if i.name in CAMERAS}
        decision = max(imgs.values(), key=lambda i: i.pose_timestamp)
        require(packet["raw"] == raw and packet["source"] == SOURCE and
                packet["projection"] == stats["projection"] and
                abs(packet["state"]["current_timestamp"] - decision.pose_timestamp) < 1e-7,
                f"{stem} frame mismatch")
        xyz, cp = measurements(frame)
        row = {}
        for c in frame.context.camera_calibrations:
            if c.name not in CAMERAS:
                continue
            name = CAMERAS[c.name]
            png = args.root / "full" / f"{stem}_{name}.png"
            require(sha(png) == packet["rgb"][name], f"{png} digest mismatch")
            points, meta = camera_depth(c, imgs[c.name], decision, packet, xyz, cp)
            file = out / f"{raw:03d}_{name}.npz"
            meta.update(rgb_sha256=packet["rgb"][name], sha256=write_points(file, points))
            row[name] = meta
        require(set(row) == set(CAMERAS.values()), "Some cameras missing")
        stats["samples"][stem] = row
        print(stem, [(name, d["valid_pixels"], d["residual_px"]) for name, d in row.items()],
              flush=True)
    for name in CAMERAS.values():
        values = [row[name] for row in stats["samples"].values()]
        stats.setdefault("totals", {})[name] = dict(
            valid_pixels=sum(d["valid_pixels"] for d in values),
            min_per_frame=min(d["valid_pixels"] for d in values),
            max_per_frame=max(d["valid_pixels"] for d in values),
            max_frame_p95_px=max(d["residual_px"][2] for d in values),
            discarded_residual=sum(d["discarded_residual"] for d in values))
    label = "summary" if selected == FRAMES else "probe_" + "_".join(map(str, selected))
    report = out / (label + ".json")
    payload = json.dumps(stats, indent=2, allow_nan=False) + "\n"
    if not report.exists():
        with report.open("x") as f:
            f.write(payload)
    require(report.read_text() == payload, "Different summary already exists")
    print(report, stats["totals"], flush=True)


if __name__ == "__main__":
    main()
