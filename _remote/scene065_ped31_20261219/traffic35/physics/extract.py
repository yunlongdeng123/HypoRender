"""Rebuild the published matched traffic example, without RGB or future labels as inputs.

Run python -B extract.py using Linux x86_64, NumPy 1.26.4 with AVX512F.
Windows and other math kernels can differ at floating-point precision. Refuse
to publish if the replay hashes differ from the study. The archived Waymo Perception
record and the StreetWorld numerical scripts are read-only. No new training data
is emitted. The article's two trajectories are also verified against frames.js.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "streetworld_iteration_20261212"
SCENE = ROOT / "hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz"
EVIDENCE = ROOT.parent / "deliverables/research/StreetWorld_iteration_20261212/checks/cross_ablate.json"
SITE = ROOT / "streetworld_recam_20261212/homepage/site"
ALIASES = ROOT / "scene065_edit_20261213/candidates.json"
SOURCE_HASH = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
KEYS = {"ego": 0, "a9": 10, "a20": 24, "ped31": 31}
EGO_OFFSET = [1.458, 0, .9]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def f32(x):
    return float(np.float32(x))


def observed(frame):
    """Original Waymo world box centers, accounting for ego's pose reference point."""
    T = np.array(frame["ego"])
    obs = {0: (T[:3, 3] + T[:3, :3] @ EGO_OFFSET, math.atan2(T[1, 0], T[0, 0]), [5.224, 2.05, 1.8], 1)}
    for b in frame["boxes"]:
        if b["type"] in (1, 2, 4):
            k = b["track_index"] + 1
            assert k not in obs
            obs[k] = (np.array(b["xyz"]), b["yaw"], b["dimensions"], {1: 1, 2: 2, 4: 3}[b["type"]])
    return obs


def build_history(scene):
    """Equivalent to prepare.history(local_scenario()). Verify the exact bytes before use."""
    frames = scene["frames"][60:71]
    assert [f["raw"] for f in frames] == list(range(60, 71))
    obs = [observed(f) for f in frames]
    times = [(f["timestamp_us"] - frames[0]["timestamp_us"]) / 1e6 for f in frames]
    tracks, lanes = [], []
    for k in sorted(obs[-1]):
        states = []
        for i, frame in enumerate(frames):
            if k not in obs[i]:
                states.append(None)
                continue
            xyz, yaw, _, _ = obs[i][k]
            center = xyz + frame["map_offset"]
            v = np.zeros(3)
            if i and states[-1]:
                v = (center - states[-1][:3]) / (times[i] - times[i-1])
            states.append([*center, f32(yaw), f32(v[0]), f32(v[1])])
        _, _, dims, kind = obs[-1][k]
        tracks.append(dict(id=k, kind=kind, states=states, dims=list(map(f32, dims))))
    for f in scene["features"]:
        if "lane" not in f or len(f["lane"]["polyline"]) < 2:
            continue
        lane = f["lane"]
        kind = {"TYPE_SURFACE_STREET": 2, "TYPE_BIKE_LANE": 3}[lane["type"]]
        points = [[p.get(k, 0.) for k in "xyz"] for p in lane["polyline"]]
        lanes.append(dict(id=int(f["id"]), kind=kind, speed_mph=lane["speed_limit_mph"],
                          exits=[int(v) for v in lane.get("exit_lanes", [])], points=points))
    return dict(sdc=0, time=times, tracks=tracks, lanes=lanes, signals=[])


def load_policies(study, evidence):
    """Import only original numerical routines, never the training or camera workers."""
    sys.path.insert(0, str(study / "wosac"))
    from adaptive import Adaptive
    ctx = {"np": np, "Adaptive": Adaptive}
    for filename, part, pin in [("crossing", "start_queue", evidence["policy"]),
                                ("cross_ablate", "Factor", evidence["script"]),
                                ("queue_test", "overlap", "347a476b04f17e65e376919b9c5bb31eb9bb873115d85566c8bc26e5fefd95cf")]:
        path = study / "visual" / (filename + ".py")
        src = path.read_bytes().replace(b"\r\n", b"\n")
        assert sha(src) == pin
        node = next(n for n in ast.parse(src).body if getattr(n, "name", "") == part)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ctx)
    return Adaptive, ctx["start_queue"], ctx["Factor"], ctx["overlap"]


def rollout(model, start_queue, Factor, on, mode="go"):
    x = model.init()
    states = [x]
    policy = Factor(model, True, on)
    for t in range(80):
        x = start_queue(t, x, policy, mode, True)
        states.append(x)
    z = np.stack(states, axis=1)
    assert z.shape == (32, 81, len(model.ids), 8) and np.isfinite(z).all()
    return z


def site_pair():
    sync = json.loads((SITE / "results.json").read_bytes())["sync_player"]
    frames = (SITE / "assets/drive/frames.js").read_bytes().replace(b"\r\n", b"\n")
    assert sha(frames) == sync["frames_sha256"]
    assert frames.startswith(b"window.DRIVING=")
    pair = json.loads(frames.split(b"=", 1)[1].strip().rstrip(b";"))["paired"]
    assert json.loads((ROOT / "motion_page_20261213/cross.json").read_bytes()) == pair
    assert sync["traffic"]["seed"] == 113 and sync["traffic"]["draw"] == 0
    return sync, pair


def pose(xyz, yaw):
    return dict(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]), yaw=float(yaw))


def world_frames(episode, records, indices, others):
    result = []
    for step, (state, ref) in enumerate(zip(episode, records)):
        raw = 70 + step
        assert ref["raw"] == raw
        offset = np.array(ref["map_offset"])
        obs = observed(ref)
        # Reference actors never feed the policy. Their centers are for checking
        # the simulated transforms against the camera renderer at the same raw.
        original = {k: pose(*obs[v][:2]) if v in obs else None for k, v in KEYS.items()}
        row = dict(step=step, t=step / 10, raw=raw, map_timestamp=ref["timestamp_us"],
                   map_offset=offset.tolist(), original=original)
        for name, i in indices.items():
            a = state[i]
            row[name] = dict(**pose(a[:3] - offset, a[3]), speed=float(a[4]), accel=float(a[5]),
                             yaw_rate=float(a[6]), distance=float(a[7]))
        row["others"] = {track: pose(state[i, :3] - offset, state[i, 3]) for track, i in others.items()}
        result.append(row)
    assert len(result) == 81
    return result


def build_pair(scene, evidence, sim, sync, displayed):
    Adaptive, start, Factor, overlap = sim
    hist = build_history(scene)
    assert sha(encode(hist)) == evidence["source"]
    m = Adaptive(hist, 113, int(evidence["source"][:8], 16))
    idx = {int(k): i for i, k in enumerate(m.ids)}
    indices = {name: idx[v] for name, v in KEYS.items()}
    actors = ["a9", "a20", "ped31"]
    sel = [indices[name] for name in actors]
    assert m.dims[sel, :2].tolist() == displayed["dims"]
    records = scene["frames"][70:151]
    by_id = {b["track_index"] + 1: b["track_id"] for b in records[0]["boxes"]}
    alias = json.loads(ALIASES.read_bytes())["aliases"]
    assert by_id[10] == alias["a9"] and by_id[24] == alias["a20"]
    assert by_id[31] == "hwjbzpqVKF5st6Cw21qCyg"
    others = {by_id[k]: i for k, i in idx.items() if k not in KEYS.values()}
    out = dict(schema="scene065.traffic-pair.v1", fps=10, raw_start=70, seed=113, draw=0,
               map_timestamp_unit="us", position="Waymo world box center in metres",
               map_convention="map_xyz = world_xyz + map_offset", yaw_unit="radian",
               dims_order=["length", "width", "height"], ego_center_in_vehicle=EGO_OFFSET,
               bev_origin_xy=hist["tracks"][0]["states"][-1][:2], branches={},
               dims={name: m.dims[i].tolist() for name, i in indices.items()},
               track_ids={name: by_id[v] for name, v in KEYS.items() if v},
               others={k: dict(kind=int(m.types[i]), dims=m.dims[i].tolist()) for k, i in others.items()})
    checks = {}
    states = []
    for on, name in enumerate(("plain", "yield")):
        seq = rollout(m, start, Factor, bool(on))
        show = displayed[str(on)]
        old = evidence["results"][f"113_go_1{on}"]
        assert old["sha"] == show["sha"] == sync["traffic"]["summary"][on]["trial_sha256"][0]
        s = seq[0]
        projected = s[:, sel][:, :, [0, 1, 3]].copy()
        projected[:, :, :2] -= out["bev_origin_xy"]
        assert np.array_equal(projected.round(4), show["frames"])
        # The website reports the first 100 ms tick containing a 10 ms SAT contact.
        hit = next((t for t in range(1, 81) if [24, 31] in overlap(s[:t+1, :, :4], m)["new"]), None)
        assert hit == show["first"]
        frames = world_frames(s, records, indices, others)
        out["branches"][name] = dict(first_contact=hit, frames=frames)
        checks[name] = dict(source_sha=old["sha"], replay_sha=sha(seq.tobytes()),
                            bitwise_equal=old["sha"] == sha(seq.tobytes()),
                            site_scalars_equal_at_4dp=int(projected.size),
                            site_position_max_abs_m=float(np.max(abs(projected - show["frames"])[:, :, :2])),
                            site_yaw_max_abs_rad=float(np.max(abs(projected - show["frames"])[:, :, 2])),
                            first_contact_step=hit, sat=overlap(s[:, :, :4], m))
        states.append(seq)
    assert np.array_equal(states[0][:, :, sel[2]], states[1][:, :, sel[2]])
    assert np.array_equal(states[0][:, 0], states[1][:, 0])
    checks["first_pose_difference_step"] = {}
    for name, i in indices.items():
        diff = np.flatnonzero(np.any(states[0][0, :, i, :4] != states[1][0, :, i, :4], axis=1))
        checks["first_pose_difference_step"][name] = int(diff[0]) if len(diff) else None
    return out, checks


def main():
    assert __debug__, "Run with checks enabled"
    assert sha(SCENE.read_bytes()) == SOURCE_HASH
    scene = json.load(gzip.open(SCENE))
    evidence = json.loads(EVIDENCE.read_bytes())
    sync, displayed = site_pair()
    sim = load_policies(STUDY, evidence)
    out, checks = build_pair(scene, evidence, sim, sync, displayed)
    for branch in out["branches"]:
        if not checks[branch]["bitwise_equal"]:
            raise RuntimeError(f"{branch} replay differs from published SHA. Use original Linux NumPy kernels.")
    payload = encode(out) + b"\n"
    (HERE / "pair.json").write_bytes(payload)
    audit = dict(map_tracks_sha256=SOURCE_HASH, history_sha256=evidence["source"],
                 source=sync["source"], site_frames_sha256=sync["frames_sha256"],
                 numpy=np.__version__, pair_sha256=sha(payload), pair_bytes=len(payload), checks=checks)
    (HERE / "checks.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("pair.json", len(payload), sha(payload))


if __name__ == "__main__":
    main()
