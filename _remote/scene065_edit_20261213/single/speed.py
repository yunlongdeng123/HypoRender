"""Deterministic scene-065 single-variable replay. Run speed.py to write speed.json.

Use native.render(raw, cam, **render_kwargs(plan, raw)) for a9, OR select
branch="ego_right" for a distinct ego-only translation. Never retime the scene.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACKS = ROOT / "_remote/hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz"
ALIASES = ROOT / "context/reference_actor_candidates/actor_aliases.csv"
TRACK_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
CHECKPOINT = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
A9 = "NTjq-OhZ_97OMJ4xwJAxXg"
A20 = "bzFbWRrSGOgEaXxnuGV0tw"
START, END, LAG_M = 10, 50, 1.6


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def render_kwargs(plan, raw, branch="a9_speed"):
    """Only the specified actor OR the ego receives a translation, in map metres."""
    require(isinstance(raw, (int, np.integer)) and not isinstance(raw, bool)
            and 0 <= raw < 199 and plan["rows"][raw]["raw"] == raw, "Invalid raw index")
    require(plan["checkpoint_sha256"] == CHECKPOINT and plan["tracks_sha256"] == TRACK_SHA,
            "Mismatched playback source")
    row = plan["rows"][raw]
    if branch == "a9_speed":
        return {"actor": "a9", "move": row["a9_delta_map_m"]}
    if branch == "ego_right":
        return {"shift": row["ego_right_map_m"]}
    raise ValueError("Select a9_speed or ego_right, separately")


def curve(t, start=START, end=END, delta=-LAG_M):
    """Additional signed distance, speed and acceleration vs. the same log time."""
    duration = t[end] - t[start]
    u = np.clip((t - t[start]) / duration, 0., 1.)
    return (delta * u**3 * (10. + u * (-15. + 6. * u)),
            30. * delta * u**2 * (1. - u)**2 / duration,
            60. * delta * u * (1. - u) * (1. - 2. * u) / duration**2)


def projections(a, b):
    """Front and lateral face gaps of oriented rectangles, projected onto a's axes."""
    x, y = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    angle = a[..., 2] - b[..., 2]
    ca, sa = abs(np.cos(angle)), abs(np.sin(angle))
    dx, dy = c*x + s*y, c*y - s*x
    hx = .5 * (a[..., 3] + ca*b[..., 3] + sa*b[..., 4])
    hy = .5 * (a[..., 4] + sa*b[..., 3] + ca*b[..., 4])
    return dx - hx, np.maximum(abs(dx) - hx, abs(dy) - hy)


def margin(a, b):
    """Positive separating-axis margin lower-bounds planar clearance."""
    return np.maximum(projections(a, b)[1], projections(b, a)[1])


def swept(a, b):
    """Bound clearance throughout each interval of linear XY + shortest-arc yaw.

    Use the separating axis at each subinterval midpoint as a fixed witness.
    The relative centre motion and both corner rotation arc lengths bound
    the maximum gap reduction from that midpoint. Constant median box sizes.
    """
    def interpolate(x):
        d = np.diff(x, axis=0)
        d[..., 2] = (d[..., 2] + np.pi) % (2*np.pi) - np.pi
        return d, abs(d[..., 2]) * np.linalg.norm(x[:-1, ..., 3:], axis=-1) * .5

    da, ra = interpolate(a)
    db, rb = interpolate(b)
    valid = np.isfinite(b[:-1, :, 0]) & np.isfinite(b[1:, :, 0])
    n = 10
    budget = (np.linalg.norm((da-db)[..., :2], axis=-1) + ra + rb) / (2*n)
    bounds = [margin(a[:-1] + u*da, b[:-1] + u*db) - budget
              for u in (np.arange(n) + .5) / n]
    lower = np.min(bounds, axis=0)
    require(np.isfinite(lower[valid]).all() and lower[valid].min() > 0,
            "Cannot certify continuous box separation")
    return float(lower[valid].min()), int(valid.sum())


def build(tracks=TRACKS, aliases=ALIASES, *, start_raw=START, end_raw=END,
          final_delta_m=None, peak_delta_mps=None):
    """Configure one speed pulse. Positive values advance a9 in its original heading.

    The peak is the analytical centre of the pulse. Samples use the actual sensor
    clock, so the nearest raw need not be exactly at the peak.
    """
    require(all(type(i) is int for i in (start_raw, end_raw)) and 0 <= start_raw < end_raw <= 198,
            "Expected two ordered raw frame numbers")
    require(final_delta_m is None or peak_delta_mps is None, "Specify either offset or speed")
    for val in (final_delta_m, peak_delta_mps):
        require(val is None or (type(val) in (int, float) and np.isfinite(val)), "Non-finite motion")

    blob = Path(tracks).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == TRACK_SHA, "Unexpected trajectory SHA256")
    with Path(aliases).open(encoding="utf-8-sig") as stream:
        names = {r["track_id"]: r["actor_alias"] for r in csv.DictReader(stream)
                 if r["scene_key"] == "waymo-val-065"}
    require((names.get(A9), names.get(A20)) == ("a9", "a20"), "Alias mismatch")
    frames = json.loads(gzip.decompress(blob))["frames"]
    require([f["raw"] for f in frames] == list(range(199)), "Incomplete time base")
    stamps = np.array([f["timestamp_us"] for f in frames], np.int64)
    t = (stamps - stamps[0]) * 1e-6
    require(np.allclose(np.diff(t), .1, atol=.001), "Incorrect clock")
    ego = np.array([f["ego"] for f in frames])
    offsets = np.array([f["map_offset"] for f in frames])
    right = -ego[:, :3, 1]
    require(np.allclose(np.linalg.norm(right, axis=1), 1., atol=1e-7, rtol=0),
            "Ego basis is not orthonormal")
    # Match StreetWorld's centre offset from rear axle, and PhysicalWorld dimensions.
    ego_centres = ego[:, :3, 3] + offsets + ego[:, :3, :3] @ [1.458, 0., .9]
    obs = [{b["track_id"]: b for b in f["boxes"]} for f in frames]
    require(all(len(o) == len(f["boxes"]) and A9 in o for o, f in zip(obs, frames)),
            "Duplicate track or missing a9")
    ids = ["ego"] + sorted(set().union(*obs) - {A9})
    sizes = {tid: np.median([o[tid]["dimensions"][:2] for o in obs if tid in o], axis=0)
             for tid in ids[1:] + [A9]}
    boxes = np.full((199, len(ids), 5), np.nan)
    boxes[:, 0, :2] = ego_centres[:, :2]
    boxes[:, 0, 2] = np.arctan2(ego[:, 1, 0], ego[:, 0, 0])
    boxes[:, 0, 3:] = [5.224, 2.05]
    for i, o in enumerate(obs):
        for j, tid in enumerate(ids[1:], start=1):
            if tid in o:
                b = o[tid]
                boxes[i, j] = [*(np.asarray(b["xyz"]) + offsets[i])[:2], b["yaw"], *sizes[tid]]
    lead = boxes[:, ids.index(A20)]
    require(np.where(~np.isfinite(lead[:, 0]))[0].tolist() == [0], "Unexpected a20 time base")
    yaw = np.array([o[A9]["yaw"] for o in obs])
    forward = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
    centres = np.array([o[A9]["xyz"] for o in obs]) + offsets
    speed_vehicle = np.array([o[A9]["speed_vehicle"] for o in obs])
    speed = np.einsum("ij,ijk,ik->i", forward, ego[:, :3, :2], speed_vehicle)
    if peak_delta_mps is not None:
        final_delta_m = peak_delta_mps * (t[end_raw] - t[start_raw]) / 1.875
    final_delta_m = -LAG_M if final_delta_m is None else float(final_delta_m)
    distance, dv, da = curve(t, start_raw, end_raw, final_delta_m)
    delta = distance[:, None] * forward
    edited = centres + delta

    def longitudinal(x):
        return np.sum(np.gradient(x, t, axis=0, edge_order=2) * forward, axis=1)

    v_orig, v_edit = longitudinal(centres), longitudinal(edited)
    active = slice(start_raw, end_raw+1)
    require(min((speed + dv)[active].min(), v_edit[active].min()) > 0,
            "Speed pulse includes a stop or reversal")
    require(np.all(np.diff(distance)*np.sign(final_delta_m) >= 0) and np.all(distance[:start_raw+1] == 0)
            and np.all(distance[end_raw:] == final_delta_m) and np.all(dv[[start_raw, end_raw]] == 0)
            and np.all(da[[start_raw, end_raw]] == 0), "Invalid movement boundary")
    require(abs(delta[:, 0]*forward[:, 1] - delta[:, 1]*forward[:, 0]).max() < 1e-12
            and not delta[:, 2].any(), "Non-longitudinal motion")
    original = np.column_stack((centres[:, :2], yaw, np.tile(sizes[A9], (199, 1))))
    target = original.copy()
    target[:, :2] = edited[:, :2]
    rear = projections(boxes[:, 0], original)[0]
    rear_edit = projections(boxes[:, 0], target)[0]
    front = projections(original, lead)[0]
    front_edit = projections(target, lead)[0]
    lower, pairs = swept(target[:, None, :], boxes)
    all_margins = margin(target[:, None, :], boxes)
    require(np.nanmin(all_margins) > 0 and rear_edit.min() >= 2.
            and np.nanmin(front_edit) > 0, "Insufficient separation")
    rows = []
    for i in range(len(t)):
        j = int(np.nanargmin(all_margins[i]))
        rows.append(dict(
            raw=i, timestamp_us=int(stamps[i]), time_s=t[i],
            a9_delta_map_m=delta[i].tolist(), ego_right_map_m=right[i].tolist(),
            a9_yaw_rad=yaw[i], a9_longitudinal_delta_m=distance[i],
            a9_position_map_m=centres[i].tolist(), a9_edited_position_map_m=edited[i].tolist(),
            a9_speed_mps=speed[i], a9_edited_speed_mps=speed[i]+dv[i],
            a9_speed_delta_mps=dv[i], a9_accel_delta_mps2=da[i],
            a9_finite_speed_mps=v_orig[i], a9_finite_edited_speed_mps=v_edit[i],
            ego_to_a9_m=rear[i], ego_to_a9_edited_m=rear_edit[i],
            a9_to_a20_m=front[i] if i else None, a9_to_a20_edited_m=front_edit[i] if i else None,
            min_margin_m=all_margins[i, j], limiting_track=names.get(ids[j], ids[j])))
    return dict(
        schema="scene065.single.speed.v1", scene="waymo-val-065", checkpoint_sha256=CHECKPOINT,
        tracks_sha256=TRACK_SHA, actor="a9", track_id=A9, owner=10, window=[0, 120],
        control=dict(start_raw=start_raw, end_raw=end_raw, final_delta_m=final_delta_m,
                     distance="final_delta_m * (10u^3 - 15u^4 + 6u^5), u = clipped elapsed time fraction",
                     axis="a9 heading XY at source raw, original yaw and z",
                     preserved="ego, camera times, all other tracks, roster, dimensions",
                     independent_ego_branch="ego_right_map_m = -ego_R[:,1], never combined with a9"),
        units=dict(position="XYZ in map metres, including source map_offset",
                   speed="heading projection of velocity annotation + longitudinal control derivative",
                   finite_speed="heading projection of nonuniform timestamp differences of map centres",
                   gap="signed bumper separation along following vehicle heading, projected OBB extents",
                   margin="positive lower bound from separating axes of a9 vs ego and observed boxes"),
        summary=dict(peak_slowdown_mps=float(-dv.min()), peak_slowdown_raw=int(np.argmin(dv)),
                     max_extra_abs_accel_mps2=float(abs(da).max()),
                     min_ego_to_a9_m=float(rear.min()), min_ego_to_a9_edited_m=float(rear_edit.min()),
                     min_a9_to_a20_m=float(np.nanmin(front)), min_a9_to_a20_edited_m=float(np.nanmin(front_edit)),
                     missing_a20_raw=[0], min_margin_m=float(np.nanmin(all_margins)),
                     box_pairs=int(np.isfinite(all_margins).sum()), swept_pairs=pairs,
                     swept_min_bound_m=lower,
                     swept_scope="linear XY and shortest yaw between adjacent observations of each pair"),
        rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", type=Path, default=TRACKS)
    p.add_argument("--aliases", type=Path, default=ALIASES)
    p.add_argument("--output", type=Path, default=HERE / "speed.json")
    p.add_argument("--check", action="store_true", help="recompute and compare existing JSON")
    p.add_argument("--start-raw", type=int, default=START)
    p.add_argument("--end-raw", type=int, default=END)
    direction = p.add_mutually_exclusive_group()
    direction.add_argument("--final-delta-m", type=float)
    direction.add_argument("--peak-delta-mps", type=float)
    args = p.parse_args()
    varying = args.start_raw != START or args.end_raw != END or args.final_delta_m is not None or args.peak_delta_mps is not None
    if varying and args.output.resolve() == (HERE/"speed.json").resolve():
        p.error("Use --output for an alternate motion plan")
    plan = build(args.tracks, args.aliases, start_raw=args.start_raw, end_raw=args.end_raw,
                 final_delta_m=args.final_delta_m, peak_delta_mps=args.peak_delta_mps)
    data = (json.dumps(plan, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if not args.check:
        args.output.write_bytes(data)
    require(args.output.read_bytes() == data, "Playback plan differs from recomputed evidence")
    print(json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(), **plan["summary"])))
    print("raw | original x -> edited x | original v -> edited v | rear gap -> edited | front gap -> edited")
    for i in (0, 1, 10, 20, 30, 40, 50, 60, 90, 120, 150, 198):
        row = plan["rows"][i]
        def pair(a, b):
            return "unobserved" if a is None else f"{a:.3f} -> {b:.3f}"
        print(f"{i:03d}", pair(row["a9_position_map_m"][0], row["a9_edited_position_map_m"][0]),
              pair(row["a9_speed_mps"], row["a9_edited_speed_mps"]),
              pair(row["ego_to_a9_m"], row["ego_to_a9_edited_m"]),
              pair(row["a9_to_a20_m"], row["a9_to_a20_edited_m"]), sep=" | ")


if __name__ == "__main__":
    main()
