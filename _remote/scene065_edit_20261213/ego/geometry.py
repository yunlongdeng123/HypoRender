"""CPU verification of scene-065 edits against the original physical box and exposure tables.

Run after profiles.json and causal.json have been built. All corrections are metric
translations at a fixed raw index. No vehicle interpolation across missing labels.
This module deliberately does not import the trajectory generators or the renderer.
"""
import argparse
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "_remote/hugsim_alignment_20261206/restore_assets/data"
CHECKS = ROOT / "deliverables/research/scene065_edit_20261213/ego/checks"
ALIASES = ROOT / "context/reference_actor_candidates/actor_aliases.csv"
TRACK_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
VIEWS_SHA = "bbebabefee31bd2de35cc56b8a76bfdca64e5725324d95ef2a12aa1e9d84a8fe"
OLD_SHA = "67b32dc5c9a633b46fd14c5cc28a53b73e2cf202fcc54265b11d7aba972b35e5"
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
N = 199
BINS = 10
PLOT = ("a0", "a1", "a2", "a3", "a4", "a5", "a7", "a11", "a13", "a17", "a19", "a20", "a28")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def camera_fingerprint(rows):
    """Compare against runtime views without depending on JSON formatting or image paths."""
    keys = [(r["raw"], r["camera"]) for r in rows]
    require(len(keys) == 3*N and set(keys) == set(product(range(N), CAMS)), "Camera roster")
    canon = []
    for r in sorted(rows, key=lambda v: (v["raw"], v["camera"])):
        values = np.r_[np.ravel(r["K"]), np.ravel(r["T_source_world_from_camera"]), r["model_timestamp"]]
        require(values.shape == (26,) and np.isfinite(values).all(), "Camera fields")
        canon.append([r["raw"], r["camera"], *np.rint(values * 1e7).astype(np.int64).tolist()])
    return sha(json.dumps(canon, separators=(",", ":")).encode())


def source():
    track_data = (DATA / "physics/map_tracks.json.gz").read_bytes()
    camera_data = (DATA / "geometry/views.json").read_bytes()
    require(sha(track_data) == TRACK_SHA and sha(camera_data) == VIEWS_SHA, "Physical source changed")
    frames = json.loads(gzip.decompress(track_data))["frames"]
    require([r["raw"] for r in frames] == list(range(N)), "Raw coverage")
    aliases = {r["track_id"]: r["actor_alias"] for r in
               csv.DictReader(ALIASES.read_text(encoding="utf-8-sig").splitlines())
               if r["scene_key"] == "waymo-val-065"}
    require(len(aliases) == 29 and aliases["NTjq-OhZ_97OMJ4xwJAxXg"] == "a9", "Catalog")
    viewed = json.loads(camera_data)
    cameras = {"fingerprint": camera_fingerprint(viewed), "count": len(viewed),
               "width": 480, "height": 320, "pixel_centers": "0-based"}
    K = np.empty((N, 3, 3, 3))
    poses = np.empty((N, 3, 4, 4))
    offsets = np.array([f["map_offset"] for f in frames])
    for v in viewed:
        i, j = v["raw"], CAMS.index(v["camera"])
        require((v["W"], v["H"]) == (480, 320) and
                v["frame_timestamp_us"] == frames[i]["timestamp_us"], "Camera frame mismatch")
        K[i, j] = v["K"]
        K[i, j, :2, 2] -= .5
        poses[i, j] = v["T_source_world_from_camera"]
        poses[i, j, :3, 3] += offsets[i]
    R = poses[:, :, :3, :3]
    require(np.allclose(R.swapaxes(-1, -2) @ R, np.eye(3), atol=1e-8, rtol=0)
            and (np.linalg.det(R) > 0).all(), "Camera rotation")
    ids = sorted({b["track_id"] for f in frames for b in f["boxes"]})
    types = {b["track_id"]: b["type"] for f in frames for b in f["boxes"]}
    require(set(aliases) == {tid for tid in ids if types[tid] == 1}, "Unmapped vehicle")
    names = [aliases.get(tid, ("pedestrian" if types[tid] == 2 else "sign") + "_" + tid)
             for tid in ids]
    boxes = np.full((N, len(ids), 5), np.nan)
    a9_z = np.empty(N)
    a9_h = np.empty(N)
    for i, frame in enumerate(frames):
        for obj in frame["boxes"]:
            j = ids.index(obj["track_id"])
            require(np.isnan(boxes[i, j, 0]), "Duplicate observation")
            x, y, z = offsets[i] + obj["xyz"]
            l, w, h = obj["dimensions"]
            boxes[i, j] = x, y, obj["yaw"], l, w
            if names[j] == "a9":
                a9_z[i], a9_h[i] = z, h
    require(np.isfinite(boxes[:, names.index("a9")]).all(), "a9 coverage")
    require(np.where(np.isfinite(boxes[:, names.index("a0"), 0]))[0].tolist()
            == list(range(50, N)), "a0 coverage")
    require(np.nanmax(np.nanmax(boxes[..., 3:], axis=0) - np.nanmin(boxes[..., 3:], axis=0)) < 1e-10,
            "Sweep assumes fixed dimensions")
    rig = np.array([f["ego"] for f in frames])
    # Match the physical vehicle centre in StreetWorld, measured from the rear axle.
    centers = rig[:, :3, 3] + offsets + rig[:, :3, :3] @ [1.458, 0., .9]
    ego = np.c_[centers[:, :2], np.arctan2(rig[:, 1, 0], rig[:, 0, 0]), np.tile([5.224, 2.05], (N, 1))]
    return dict(names=names, boxes=boxes, ego=ego, K=K, poses=poses, cameras=cameras,
                a9_z=a9_z, a9_h=a9_h, stamps=[f["timestamp_us"] for f in frames])


def unit(theta):
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1)


def axis_test(a, b):
    """Signed forward bumper distance and largest face separation on a's two axes."""
    d = b[..., :2] - a[..., :2]
    u = unit(a[..., 2])
    x = (u*d).sum(axis=-1)
    y = u[..., 0]*d[..., 1] - u[..., 1]*d[..., 0]
    c, s = np.moveaxis(np.abs(unit(a[..., 2] - b[..., 2])), -1, 0)
    hx = .5*(a[..., 3] + c*b[..., 3] + s*b[..., 4])
    hy = .5*(a[..., 4] + c*b[..., 4] + s*b[..., 3])
    return x - hx, np.maximum(np.abs(x) - hx, np.abs(y) - hy)


def sat(a, b):
    """The largest of four axis gaps is a lower bound on Euclidean clearance."""
    return np.maximum(axis_test(a, b)[1], axis_test(b, a)[1])


def swept(a, b, bins=BINS):
    """Certify each adjacent interval via fixed-axis witnesses at subinterval centres.

    For linear relative XY and shortest-arc yaw, the maximum loss in a witness gap
    is bounded by centre travel plus the arc lengths of the two furthest corners.
    A nonpositive bound alone is unresolved, not a confirmed contact.
    """
    def segment(x):
        d = np.diff(x, axis=0)
        d[..., 2] = (d[..., 2] + np.pi) % (2*np.pi) - np.pi
        arcs = np.abs(d[..., 2]) * np.linalg.norm(x[:-1, ..., 3:], axis=-1) / 2
        return d, arcs
    da, ra = segment(a)
    db, rb = segment(b)
    loss = (np.linalg.norm((da-db)[..., :2], axis=-1) + ra + rb)/(2*bins)
    best = np.full_like(loss, np.inf)
    for u in (np.arange(bins) + .5) / bins:
        best = np.minimum(best, sat(a[:-1] + u*da, b[:-1] + u*db))
    return best - loss, best


def project(src, a9, shift):
    """Project all eight corners of a9. Use per-raw map offsets for all three exposures."""
    T = src["poses"].copy()
    T[..., :3, 3] += shift[:, None, :]
    def relative(t):
        return np.linalg.solve(t[:, 1:2], t)
    err = np.linalg.norm((relative(T)-relative(src["poses"]))[..., :3, 3], axis=-1).max()
    require(err < 1e-8, "Inter-camera transform changed")
    corner = np.array(list(product((-.5, .5), repeat=3)))[None] * np.c_[a9[:, 3:], src["a9_h"]][:, None]
    axis = unit(a9[:, 2])[:, None]
    xyz = np.stack((corner[..., 0]*axis[..., 0] - corner[..., 1]*axis[..., 1],
                    corner[..., 0]*axis[..., 1] + corner[..., 1]*axis[..., 0],
                    corner[..., 2]), axis=-1)
    xyz += np.c_[a9[:, :2], src["a9_z"]][:, None]
    ray = (xyz - T[:, 1, None, :3, 3]) @ T[:, 1, :3, :3]
    require(np.min(ray[..., 2]) > .2, "a9 crosses near plane")
    screen = ray @ src["K"][:, 1].transpose(0, 2, 1)
    uv = screen[..., :2] / screen[..., 2:]
    return np.c_[uv.min(axis=1), uv.max(axis=1)], float(err)


def rounded(x):
    return x.round(6).tolist()


def displacement(rows, key, boxes):
    v = np.array([row[key+"_delta_map_m"] for row in rows], float)
    s = np.array([row[key+"_longitudinal_delta_m"] for row in rows], float)
    expect = np.c_[s[:, None]*unit(boxes[:, 2]), np.zeros(N)]
    require(v.shape == (N, 3) and np.isfinite(v).all() and np.max(np.abs(expect-v)) < 1e-6,
            "Expected same-frame horizontal longitudinal translation for "+key)
    return v


def audit(src, rows, base_px):
    require([row["raw"] for row in rows] == list(range(N)), "Profile coverage")
    require(all(row.get("timestamp_us", stamp) == stamp and
                abs(row["time_s"] - (stamp - src["stamps"][0])*1e-6) < 1e-8
                for row, stamp in zip(rows, src["stamps"])),
            "Retimed source")
    names = src["names"]
    ego, traffic = src["ego"].copy(), src["boxes"].copy()
    a9 = traffic[:, names.index("a9")]
    shift = displacement(rows, "ego", ego)
    move = displacement(rows, "a9", a9)
    ego[:, :2] += shift[:, :2]
    a9[:, :2] += move[:, :2]
    fw = axis_test(ego, a9)[0]
    rear = axis_test(traffic[:, names.index("a0")], ego)[0]
    gap_err = np.max(abs(fw - [r["gap_m"] for r in rows]))
    require(gap_err < 1e-5, f"Forward gap mismatch {gap_err}")
    if "rear_gap_m" in rows[0]:
        require(np.allclose(rear, np.array([r["rear_gap_m"] for r in rows], float),
                            rtol=0, atol=1e-5, equal_nan=True), "Rear gap mismatch")
    # All ego/observed and a9/observed pairs, including signs and pedestrians.
    # The ego/a9 pair is counted once. Unobserved tracks stay NaN.
    others = [j for j, name in enumerate(names) if name != "a9"]
    pairs = [["ego", name] for name in names] + [["a9", names[j]] for j in others]
    left = np.concatenate([np.broadcast_to(ego[:, None], traffic.shape),
                           np.broadcast_to(a9[:, None], (N, len(others), 5))], axis=1)
    right = np.concatenate([traffic, traffic[:, others]], axis=1)
    margins = sat(left, right)
    lower, samples = swept(left, right)
    valid = np.isfinite(right[..., 0])
    adjacent = valid[:-1] & valid[1:]
    require(np.isfinite(margins[valid]).all() and np.isfinite(lower[adjacent]).all(), "Nonfinite gap")
    i, j = np.unravel_index(np.nanargmin(margins), margins.shape)
    ii, jj = np.unravel_index(np.nanargmin(lower), lower.shape)
    ego_sweep = lower[:, :len(names)]
    ei, ej = np.unravel_index(np.nanargmin(ego_sweep), ego_sweep.shape)
    px, rig = project(src, a9, shift)
    dw = px[:, 2] - px[:, 0] - (base_px[:, 2] - base_px[:, 0])
    k = int(np.argmax(np.abs(dw)))
    contact = np.flatnonzero(np.any(margins <= 0, axis=1))
    pair_near = np.nanargmin(margins, axis=1)
    summary = dict(clear=bool(margins[i, j] > 0 and lower[ii, jj] > 0),
                   min_forward_m=float(fw.min()), min_forward_raw=int(fw.argmin()),
                   min_rear_m=float(np.nanmin(rear)), min_rear_raw=int(np.nanargmin(rear)),
                   min_margin_m=float(margins[i, j]), limiting_pair=pairs[j], limiting_raw=int(i),
                   swept_lower_m=float(lower[ii, jj]), swept_pair=pairs[jj], swept_start_raw=int(ii),
                   ego_swept_lower_m=float(ego_sweep[ei, ej]), ego_swept_actor=names[ej],
                   ego_swept_start_raw=int(ei), two_m_longitudinal=bool(min(fw.min(), np.nanmin(rear)) >= 2.),
                   crossing_swept_lower_m={actor: float(np.nanmin(ego_sweep[:, names.index(actor)]))
                                           for actor in ("a1", "a11", "a19")},
                   contact_frames=len(contact), contact_raw=contact.tolist(),
                   sampled_contact_intervals=int(np.any(samples <= 0, axis=1).sum()),
                   uncertified_intervals=int(np.any(lower <= 0, axis=1).sum()),
                   observed_pairs=int(valid.sum()), adjacent_pairs=int(adjacent.sum()),
                   peak_abs_width_px=float(abs(dw[k])), peak_width_raw=k,
                   peak_signed_width_px=float(dw[k]), rig_error_m=rig,
                   clipped_frames=int(((px[:, :2] < -.5) | (px[:, 2:] > [479.5, 319.5])).any(axis=1).sum()),
                   forward_gap_error_m=float(gap_err))
    records = [dict(raw=t, ego_box=rounded(ego[t]), a9_box=rounded(a9[t]), a9_xyxy_px=rounded(px[t]),
                    ego_to_a9_m=round(float(fw[t]), 6),
                    a0_to_ego_m=round(float(rear[t]), 6) if np.isfinite(rear[t]) else None,
                    min_margin_m=round(float(margins[t, p]), 6), pair=pairs[p])
               for t, p in enumerate(pair_near)]
    return dict(summary=summary, rows=records)


def longitudinal_bounds(src):
    """Constrain a constant ego-only shift by both observed 2 m follower-axis gaps."""
    ego, names, boxes = src["ego"], src["names"], src["boxes"]
    front = boxes[:, names.index("a9")]
    rear = boxes[:, names.index("a0")]
    scale = np.cos(ego[:, 2] - rear[:, 2])
    require(np.nanmin(scale) > 0, "Reversed rear track")
    lower = (2. - axis_test(rear, ego)[0]) / scale
    upper = axis_test(ego, front)[0] - 2.
    return dict(lower_m=float(np.nanmax(lower)), lower_raw=int(np.nanargmax(lower)),
                upper_m=float(upper.min()), upper_raw=int(upper.argmin()),
                scope="constant ego shift, observed ego-a9 and a0-ego follower gaps >= 2 m only")


def old_speed(src, base_px):
    data = (HERE.parent / "single/speed.json").read_bytes()
    require(sha(data) == OLD_SHA, "Previous a9 speed profile changed")
    old = json.loads(data)
    require(old["checkpoint_sha256"] == MODEL and old["tracks_sha256"] == TRACK_SHA, "Previous source")
    a9 = src["boxes"][:, src["names"].index("a9")].copy()
    a9[:, :2] += displacement(old["rows"], "a9", a9)[:, :2]
    xyxy, _ = project(src, a9, np.zeros((N, 3)))
    diff = xyxy[:, 2] - xyxy[:, 0] - (base_px[:, 2] - base_px[:, 0])
    start, end = (old["control"][k] for k in ("start_raw", "end_raw"))
    return dict(sha256=OLD_SHA, active_window=[start, end],
                peak_abs_width_during_pulse_px=float(abs(diff[start:end+1]).max()),
                peak_abs_width_px=float(abs(diff).max()),
                peak_raw=int(np.argmax(abs(diff))),
                width_change_px={str(t): float(diff[t]) for t in (10, 30, 50, 62, 70, 90, 119, 198)})


def build(paths):
    src = source()
    base_px, _ = project(src, src["boxes"][:, src["names"].index("a9")], np.zeros((N, 3)))
    traffic = [dict(raw=i, boxes={name: rounded(box) for name, box in zip(src["names"], line)
                                  if name in PLOT and np.isfinite(box[0])})
               for i, line in enumerate(src["boxes"])]
    result = dict(schema="scene065.ego.geometry.v1", checkpoint_sha256=MODEL,
                  tracks_sha256=TRACK_SHA, views_sha256=VIEWS_SHA, cameras=src["cameras"],
                  units=dict(box="map x,y (m), yaw (rad), length,width (m)",
                             gaps="support distance along following vehicle heading",
                             margin="max of four planar separating axis gaps",
                             sweep=f"{BINS} subdivisions, linear XY, shortest yaw, adjacent observations only",
                             projection="front 480x320 unclipped 3D box envelope, no occlusion model"),
                  roster=dict(total=len(src["names"]), vehicles=29, observed_boxes=int(np.isfinite(src["boxes"][..., 0]).sum()),
                              a0_observed_raw=[50, 198], displayed=list(PLOT)),
                  previous_a9_speed=old_speed(src, base_px), two_m_bounds=longitudinal_bounds(src),
                  plans={}, cases={}, traffic=traffic)
    for path in paths:
        data = path.read_bytes()
        plan = json.loads(data)
        require(plan["tracks_sha256"] == TRACK_SHA and plan["checkpoint_sha256"] == MODEL
                and plan["scene"] == "waymo-val-065", "Wrong profile source")
        result["plans"][path.name] = sha(data)
        for name, case in plan["branches"].items():
            require(name not in result["cases"], "Duplicate case "+name)
            if name == "log":
                require(all(r["ego_longitudinal_delta_m"] == r["a9_longitudinal_delta_m"] == 0
                            for r in case["rows"]), "Reference changed")
            result["cases"][name] = audit(src, case["rows"], base_px)
    require("log" in result["cases"], "Missing unedited log")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=Path, default=CHECKS)
    parser.add_argument("--check", action="store_true", help="Recompute and compare to stored audit")
    args = parser.parse_args()
    report = build([args.checks / name for name in ("profiles.json", "causal.json")])
    output = args.checks / "geometry.json"
    payload = (json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if not args.check:
        output.write_bytes(payload)
    require(payload == output.read_bytes(), "Stored geometry receipt differs")
    print("SHA256", sha(payload))
    for k, v in report["cases"].items():
        s = v["summary"]
        print(k, "clear", s["clear"], "front/rear/SAT/swept", *(round(s[key], 4) for key in
              ("min_forward_m", "min_rear_m", "min_margin_m", "swept_lower_m")),
              "a9 width delta", round(s["peak_signed_width_px"], 2), "px at raw", s["peak_width_raw"])


if __name__ == "__main__":
    main()
