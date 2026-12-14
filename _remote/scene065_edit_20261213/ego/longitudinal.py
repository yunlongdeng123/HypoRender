"""Longitudinal ego intervention on the scene-065 physical clock (no retiming).

Displace along the instantaneous horizontal ego axis. Preserve height and
attitude, all three exposure extrinsics, all actor states and annotation times.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "single"))
import speed

OUT = HERE.parents[2] / "deliverables/research/scene065_edit_20261213/ego/checks"
PRESETS = {
    "log": ("原轨迹", 0., 62, 108),
    "slow4": ("落后 4 米", -4., 62, 108),
    "fast4": ("提前 4 米", 4., 62, 108),
    "slow2": ("落后 2 米", -2., 62, 108),
    "fast2": ("提前 2 米", 2., 62, 108),
    "stop_back": ("停车后移 1.2 米", -1.2, 80, None),
    "stop_forward": ("停车前移 1.2 米", 1.2, 80, None),
}


def read_scene(tracks=speed.TRACKS, aliases=speed.ALIASES):
    blob = Path(tracks).read_bytes()
    speed.require(hashlib.sha256(blob).hexdigest() == speed.TRACK_SHA, "Wrong scene tracks")
    frames = json.loads(gzip.decompress(blob))["frames"]
    with Path(aliases).open(encoding="utf-8-sig") as stream:
        catalog = {b["track_id"]: b["actor_alias"] for b in csv.DictReader(stream)
                   if b["scene_key"] == "waymo-val-065"}
    speed.require(catalog[speed.A9] == "a9" and catalog[speed.A20] == "a20", "Wrong vehicle aliases")
    speed.require([f["raw"] for f in frames] == list(range(199)), "Missing exposures")
    stamp = np.array([f["timestamp_us"] for f in frames], dtype=np.int64)
    t = (stamp - stamp[0]) * 1.e-6
    speed.require(np.all(abs(np.diff(t) - .1) < .001), "Bad clock")
    ego = np.array([f["ego"] for f in frames])
    offset = np.array([f["map_offset"] for f in frames])
    x = ego[:, :3, 3] + offset
    axis = ego[:, :3, 0].copy()
    axis[:, 2] = 0
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    heading = np.arctan2(axis[:, 1], axis[:, 0])
    centre = x + ego[:, :3, :3] @ [1.458, 0., .9]
    boxes = np.column_stack((centre[:, :2], heading, np.tile([5.224, 2.05], (199, 1))))
    by_id = [{b["track_id"]: b for b in f["boxes"]} for f in frames]
    ids = sorted(set().union(*by_id))
    others = np.full((199, len(ids), 5), np.nan)
    for j, tid in enumerate(ids):
        dims = np.median([r[tid]["dimensions"][:2] for r in by_id if tid in r], axis=0)
        for i, r in enumerate(by_id):
            if tid in r:
                b = r[tid]
                others[i, j] = [*(b["xyz"] + offset[i])[:2], b["yaw"], *dims]
    a9 = others[:, ids.index(speed.A9)]
    a0 = others[:, next(i for i, tid in enumerate(ids) if catalog.get(tid) == "a0")]
    label = np.array([r[speed.A9]["speed_vehicle"] for r in by_id])
    a9_v = np.einsum("ij,ijk,ik->i", np.stack([np.cos(a9[:, 2]), np.sin(a9[:, 2])], axis=1),
                     ego[:, :2, :2], label)
    return dict(t=t, stamp=stamp, x=x, axis=axis, boxes=boxes, others=others, a9=a9, a0=a0, a9_v=a9_v)


def velocity(x, t, axis):
    return (np.gradient(x, t, axis=0) * axis).sum(axis=1)


def build(*, delta_m=None, peak_speed_delta_mps=None, start_raw=10, peak_raw=62, return_raw=108,
          scene=None, label="自定义"):
    """Specify signed travel difference or the first lobe's peak speed change.

    return_raw=None retains the chosen stop offset. The second lobe otherwise
    cancels the displacement with its own duration. This function checks the
    full trajectory, including the rear car where annotated.
    """
    speed.require(all(type(i) is int for i in (start_raw, peak_raw)) and 0 <= start_raw < peak_raw <= 198
                  and (return_raw is None or (type(return_raw) is int and peak_raw < return_raw <= 198)),
                  "Invalid raw window")
    speed.require((delta_m is None) != (peak_speed_delta_mps is None), "Choose one control")
    value = peak_speed_delta_mps if delta_m is None else delta_m
    speed.require(type(value) in (float, int) and np.isfinite(value), "Nonfinite control")
    data = read_scene() if scene is None else scene
    t, x, axis = (data[k] for k in ("t", "x", "axis"))
    if delta_m is None:
        delta_m = float(peak_speed_delta_mps * (t[peak_raw] - t[start_raw]) / 1.875)
    end = return_raw or peak_raw
    ds, dv, da = speed.curve(t, start_raw, peak_raw, delta_m)
    if return_raw is not None:
        ds, dv, da = np.add([ds, dv, da], speed.curve(t, peak_raw, return_raw, -delta_m))
    delta = ds[:, None] * axis
    pos = x + delta
    v0, v = velocity(x, t, axis), velocity(pos, t, axis)
    acc = np.gradient(v, t)
    boxes = data["boxes"].copy()
    boxes[:, :2] += delta[:, :2]
    gap = speed.projections(boxes, data["a9"])[0]
    rear = speed.projections(data["a0"], boxes)[0]
    bounds, pairs = speed.swept(boxes[:, None, :], data["others"])
    # Preset envelope for this experiment. No claim about unannotated obstacles.
    speed.require(gap.min() >= 2. and np.nanmin(rear) >= 2., "Less than 2 m front/rear clearance")
    active = slice(start_raw, end + 1)
    segment_v = (np.diff(pos, axis=0) * axis[:-1]).sum(axis=1) / np.diff(t)
    speed.require(segment_v[start_raw:end].min() > 0 and v[active].min() > 0, "Stop or reverse during pulse")
    speed.require(np.max(abs(acc[active])) <= 3.2, "Acceleration outside the experiment envelope")
    jerk_bound = max(60.*abs(delta_m)/(t[j]-t[i])**3 for i, j in
                     ([(start_raw, peak_raw)] + ([(peak_raw, end)] if return_raw else [])))
    speed.require(jerk_bound <= 3., "Control jerk exceeds 3 m/s^3")
    speed.require(np.max(abs(ds)) <= 4.0000001, "Outside 4 m camera study")
    speed.require(abs(ds[peak_raw] - delta_m) < 1e-9 and not ds[:start_raw+1].any()
                  and np.allclose(ds[end:], 0. if return_raw else delta_m, atol=1e-9)
                  and np.allclose(dv[[start_raw, peak_raw, end]], 0.), "Pulse boundary error")
    rows = [dict(raw=i, time_s=t[i], timestamp_us=int(data["stamp"][i]),
                 ego_longitudinal_delta_m=ds[i], ego_delta_map_m=delta[i].tolist(),
                 ego_speed_mps=v[i], ego_reference_mps=v0[i], speed_command_delta_mps=dv[i],
                 accel_command_delta_mps2=da[i], ego_accel_mps2=acc[i],
                 gap_m=gap[i], rear_gap_m=rear[i] if np.isfinite(rear[i]) else None,
                 a9_longitudinal_delta_m=0., a9_delta_map_m=[0., 0., 0.], a9_speed_mps=data["a9_v"][i])
            for i in range(199)]
    return dict(label=label, control=dict(delta_m=delta_m, start_raw=start_raw, peak_raw=peak_raw,
                                        return_raw=return_raw),
                summary=dict(peak_speed_change_mps=float(np.max(abs(dv))), peak_speed_raw=int(abs(dv).argmax()),
                             max_control_jerk_mps3=jerk_bound, max_sampled_abs_accel_mps2=max(abs(acc)),
                             min_active_speed_mps=min(v[active]), min_forward_m=min(gap),
                             min_rear_m=np.nanmin(rear), final_delta_m=ds[-1],
                             swept_lower_m=bounds, swept_pairs=pairs), rows=rows)


def generate():
    scene = read_scene()
    cases = {name: build(scene=scene, label=label, delta_m=d, peak_raw=peak, return_raw=end)
             for name, (label, d, peak, end) in PRESETS.items()}
    return dict(schema="scene065.ego.v1", scene="waymo-val-065", checkpoint_sha256=speed.CHECKPOINT,
                tracks_sha256=speed.TRACK_SHA, axes="current ego heading, normalized XY in map, fixed Z",
                speed="centred position derivative on sensor timestamps with one-sided endpoints",
                input_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), branches=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "profiles.json")
    args = parser.parse_args()
    plan = generate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(json.dumps(plan, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
    for name, case in plan["branches"].items():
        print(name, case["summary"])
