"""CPU-only scene-065 stage two. One lateral rig pulse or the removal of a3.

All queries keep the source exposure clock. A lateral pulse moves all three
optical centres with their attitudes fixed to the recorded values. Moving the
ego footprint with them is a geometry check, not a steering simulation.
"""
import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "ego"), str(HERE.parent / "single")]
import geometry as geo
from speed import curve

OUT = geo.CHECKS.parents[1] / "progressive/checks/lateral.json"
SCENE = "waymo-val-065"
PEAKS = {"right025": .25, "right05": .5, "left05": -.5}
WINDOW = (20, 58, 96)
CAMERAS = ("front_left", "front", "front_right")
require = geo.require


def catalog():
    reference = json.loads((HERE.parent / "candidates.json").read_bytes())
    registry = json.loads((HERE.parent / "registry.json").read_bytes())
    entries = csv.DictReader(geo.ALIASES.read_text(encoding="utf-8-sig").splitlines())
    ids = {r["actor_alias"]: r["track_id"] for r in entries if r["scene_key"] == SCENE}
    require(reference["scene_key"] == SCENE and reference["aliases"] == ids
            and len(set(ids.values())) == 29 and
            geo.sha(geo.ALIASES.read_bytes()) == reference["sha256"] == registry["catalog_sha"],
            "Scene designation or candidate mapping changed")
    a3 = registry["aliases"]["a3"]
    require(a3["renderable"] and a3["in_world"] and a3["tag"] is not None, "a3 has no asset")
    return ids, reference["sha256"]


def pulse(time, yaw, metres, window=WINDOW):
    """Quintic approach and return, signed along the level local right axis."""
    i, j, k = window
    require(all(type(x) is int for x in window) and 0 <= i < j < k < geo.N
            and min(j-i, k-j) >= 2, "Each pulse phase needs an interior exposure")
    require(type(metres) in (float, int) and np.isfinite(metres) and 0 < abs(metres) <= .5,
            "Outside the lateral experiment range")
    require(time.shape == yaw.shape == (geo.N,) and np.isfinite(yaw).all()
            and time[0] == 0. and np.allclose(np.diff(time), .1, rtol=0, atol=.001), "Invalid clock or yaw")
    dist, speed, accel = np.add(curve(time, i, j, metres), curve(time, j, k, -metres))
    require(np.all(dist[:i+1] == 0) and np.all(dist[k:] == 0) and dist[j] == metres
            and not speed[[i,j,k]].any() and not accel[[i,j,k]].any()
            and np.all(np.diff(dist[i:j+1]) * metres > 0)
            and np.all(np.diff(dist[j:k+1]) * metres < 0), "Invalid pulse")
    forward = geo.unit(yaw)
    right = np.column_stack((forward[:, 1], -forward[:, 0], np.zeros(geo.N)))
    shift = dist[:, None] * right
    require(np.max(abs((shift[:, :2]*forward).sum(axis=1))) < 1.e-12
            and np.max(abs((shift*right).sum(axis=1)-dist)) < 1.e-12, "Wrong lateral axis")
    return shift, dist, speed, accel


def _clip(poly, axis, edge, sign):
    """Half-plane clip of one convex polygon."""
    clipped = []
    for a, b in zip(poly, poly[1:]+poly[:1]):
        x, y = sign*(a[axis]-edge), sign*(b[axis]-edge)
        if x >= 0:
            clipped.append(a)
        if (x < 0) != (y < 0):
            clipped.append(a + (b-a)*(x/(x-y)))
    return clipped


# Face corner indices follow itertools.product, with height varying fastest.
FACES = ((0,1,3,2), (4,5,7,6), (0,1,5,4), (2,3,7,6), (0,2,6,4), (1,3,7,5))


def projected_envelope(rays, K):
    """Return in-frame xyxy after clipping the 3D box faces at z=0.2 m.

    Especially important for the left camera. Some corners of a3 pass behind
    its optical centre. A naive pointwise divide produces false detections.
    """
    points = []
    for f in FACES:
        face = _clip([rays[x] for x in f], 2, .2, 1)
        if len(face) < 3:
            continue
        uvw = np.asarray(face) @ K.T
        poly = list(uvw[:, :2] / uvw[:, 2:])
        for axis, edge, sign in ((0,-.5,1), (0,479.5,-1), (1,-.5,1), (1,319.5,-1)):
            poly = _clip(poly, axis, edge, sign)
        points.extend(poly)
    if not points:
        return None
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    return np.r_[lo, hi].round(5).tolist() if np.all(hi > lo) else None


def a3_projection(src, track_id):
    """Pre-deletion spatial support. Visibility and shadows require the renderer."""
    stream = (geo.DATA / "physics/map_tracks.json.gz").read_bytes()
    require(geo.sha(stream) == geo.TRACK_SHA, "Track input changed")
    frames = json.loads(gzip.decompress(stream))["frames"]
    obs = [next(x for x in f["boxes"] if x["track_id"] == track_id) for f in frames]
    xyz = np.array([np.add(f["map_offset"], x["xyz"]) for f, x in zip(frames, obs)])
    size = np.array([x["dimensions"] for x in obs])
    boxes = src["boxes"][:, src["names"].index("a3")]
    require(np.array_equal(boxes, np.c_[xyz[:, :2], [x["yaw"] for x in obs], size[:, :2]])
            and np.isfinite(boxes).all(), "a3 observations do not match the catalog")
    offsets = np.array(list(product((-.5,.5), repeat=3))) * size[:, None]
    x, y, z = offsets.transpose(2,0,1)
    c, s = geo.unit(boxes[:, 2]).T
    corners = xyz[:, None] + np.stack((x*c[:, None]-y*s[:, None], x*s[:, None]+y*c[:, None], z), -1)
    pose = src["poses"]
    rays = (corners[:, None]-pose[:, :, None, :3, 3]) @ pose[:, :, :3, :3]
    return [{cam: projected_envelope(rays[i, j], src["K"][i, j]) for j, cam in enumerate(CAMERAS)}
            for i in range(geo.N)]


def occupancy(src, remove):
    """Filter the per-frame physical roster by name, without filling absent tracks."""
    names, boxes = src["names"], src["boxes"]
    active = np.isfinite(boxes[..., 0])
    j = names.index("a3")
    require(active[:, j].all(), "Missing a3 observation")
    keep = np.ones(len(names), dtype=bool)
    if remove:
        keep[j] = False
    others = boxes[:, keep]
    remaining = [name for name, ok in zip(names, keep) if ok]
    require(np.array_equal(others, boxes[:, [names.index(n) for n in remaining]], equal_nan=True)
            and np.all(np.isfinite(others[..., 0]).sum(axis=1) == active.sum(axis=1)-int(remove))
            and ("a3" in remaining) != remove, "Unexpected change in the retained roster")
    return others, remaining


def audit(src, shift, remove):
    require(shift.shape == (geo.N, 3) and np.isfinite(shift).all() and not shift[:, 2].any()
            and not (remove and shift.any()), "Require a single horizontal edit")
    others, names = occupancy(src, remove)
    ego = src["ego"].copy()
    ego[:, :2] += shift[:, :2]
    valid = np.isfinite(others[..., 0])
    adjacent = valid[1:] & valid[:-1]
    margin = geo.sat(ego[:, None], others)
    lower, _ = geo.swept(ego[:, None], others)
    require(np.isfinite(margin[valid]).all() and np.isfinite(lower[adjacent]).all()
            and np.min(margin[valid]) > 0 and np.min(lower[adjacent]) > 0, "Uncertified ego separation")
    i, j = np.unravel_index(np.nanargmin(lower), lower.shape)
    a9 = others[:, names.index("a9")]
    front = geo.axis_test(ego, a9)[0]
    rear = geo.axis_test(others[:, names.index("a0")], ego)[0]
    require(min(front.min(), np.nanmin(rear)) >= 2., "Front or rear clearance")
    px, err = geo.project(src, a9, shift)
    summary = dict(clear=True, observed_pairs=int(valid.sum()), adjacent_pairs=int(adjacent.sum()),
                   contact_frames=int(np.any(margin <= 0, axis=1).sum()),
                   uncertified_intervals=int(np.any(lower <= 0, axis=1).sum()),
                   min_forward_m=float(front.min()), min_rear_m=float(np.nanmin(rear)),
                   min_margin_m=float(np.nanmin(margin)), swept_lower_m=float(lower[i, j]),
                   swept_actor=names[j], swept_start_raw=int(i), rig_error_m=err)
    return summary, px, front, rear, margin


def branch(src, t, projection, name):
    remove = name == "delete_a3"
    if remove:
        shift = np.zeros((geo.N,3))
        dist, speed, accel = np.zeros((3,geo.N))
        control = dict(kind="delete", actor="a3", start_raw=0, end_raw=geo.N-1)
    else:
        shift, dist, speed, accel = pulse(t, src["ego"][:, 2], PEAKS[name])
        control = dict(kind="rig_lateral", peak_right_m=PEAKS[name], start_raw=WINDOW[0],
                       peak_raw=WINDOW[1], return_raw=WINDOW[2], preserve_attitude=True)
    summary, px, front, rear, margins = audit(src, shift, remove)
    summary.update(peak_lateral_speed_mps=float(abs(speed).max()),
                   peak_lateral_accel_mps2=float(abs(accel).max()),
                   shifted_raw_count=int(np.count_nonzero(dist)), a3_removed_raw_count=geo.N if remove else 0)
    rows = []
    for i in range(geo.N):
        row = dict(raw=i, time_s=float(t[i]), timestamp_us=src["stamps"][i],
                   ego_delta_map_m=shift[i].tolist(), a9_delta_map_m=[0.,0.,0.],
                   a3_active=not remove, ego_right_m=float(dist[i]),
                   ego_right_speed_mps=float(speed[i]), ego_right_accel_mps2=float(accel[i]),
                   gap_m=float(front[i]), rear_gap_m=float(rear[i]) if np.isfinite(rear[i]) else None,
                   min_margin_m=float(np.nanmin(margins[i])), a9_front_xyxy_px=geo.rounded(px[i]))
        if remove:
            row["a3_before_xyxy_px"] = projection[i]
        rows.append(row)
    if remove:
        visible = {cam: [i for i, x in enumerate(projection) if x[cam]] for cam in CAMERAS}
        summary.update(a3_box_in_frame_raw=visible,
                       a3_front_right_overlap_raw=sorted(set(visible["front"]) & set(visible["front_right"])))
    return dict(control=control, summary=summary, rows=rows)


def build():
    ids, digest = catalog()
    src = geo.source()
    t = (np.array(src["stamps"])-src["stamps"][0])*1.e-6
    before = a3_projection(src, ids["a3"])
    cases = {name: branch(src, t, before, name) for name in (*PEAKS, "delete_a3")}
    return dict(schema="scene065.progressive.lateral.v1", scene=SCENE,
                checkpoint_sha256=geo.MODEL, tracks_sha256=geo.TRACK_SHA, views_sha256=geo.VIEWS_SHA,
                cameras=src["cameras"], catalog_sha256=digest, a3_track_id=ids["a3"],
                conventions=dict(shift="horizontal ego right positive, original recorded attitude",
                                 clock="original exposure times, no actor retiming",
                                 scope="ego footprint against each retained observed box, a0 from raw050",
                                 sweep=f"adjacent observations, linear XY and shortest yaw, {geo.BINS} subdivisions",
                                 projection="480x320 box envelopes, no occlusion; a3 clipped before deletion",
                                 verification="CPU geometry only"),
                branches=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    payload = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if not args.check:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_bytes(payload)
    require(args.out.read_bytes() == payload, "Stored lateral case audit differs")
    print(geo.sha(payload), len(payload))
    for name, case in data["branches"].items():
        s = case["summary"]
        print(name, "swept lower bound", round(s["swept_lower_m"], 6), s["swept_actor"], s["swept_start_raw"])


if __name__ == "__main__":
    main()
