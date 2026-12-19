"""Verify the already exported pair on any CPU, or replay all 256 cases (--replay).

Generate the numerical record with python -B verify.py --replay in the same
Linux/NumPy environment as extract.py. The default check reads pair.json and
checks.json only. It requires no scene assets.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def interpolated(frames, name):
    # 10 Hz -> 100 Hz using the original rule for wrapped heading differences.
    a = np.array([[row[name][k] for k in ("x", "y", "z", "yaw")] for row in frames])
    a[:, :3] += np.array([row["map_offset"] for row in frames])
    delta = np.diff(a, axis=0)
    delta[:, 3] = np.arctan2(np.sin(delta[:, 3]), np.cos(delta[:, 3]))
    steps = a[:-1, None] + delta[:, None] * np.arange(1, 11)[None, :, None] / 10
    return np.concatenate([a[:1], steps.reshape(-1, 4)])


def calc_geometry(state, dims):
    # A continuous planar rectangle, not a circular approximation.
    c, s = np.cos(state[:, 3]), np.sin(state[:, 3])
    axes = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], axis=1)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * np.array(dims[:2]) / 2
    return axes, state[:, None, :2] + corners @ axes


def vertex_to_box(vertices, center, axes, dims):
    local = np.einsum("nki,nji->nkj", vertices - center[:, None, :2], axes)
    excess = np.maximum(np.abs(local) - np.array(dims[:2]) / 2, 0)
    return np.min(np.linalg.norm(excess, axis=-1), axis=1)


def pair_measurement(branch, dims):
    frames = branch["frames"]
    truck, person = [interpolated(frames, k) for k in ("a20", "ped31")]
    dt, dp = dims["a20"], dims["ped31"]
    a, va = calc_geometry(truck, dt)
    b, vb = calc_geometry(person, dp)
    axes = np.concatenate([a, b], axis=1)
    pa, pb = [np.einsum("nki,nji->nkj", v, axes) for v in (va, vb)]
    overlap = (pa.max(1) > pb.min(1)) & (pb.max(1) > pa.min(1))
    contact_xy = np.all(overlap, axis=1)
    contact = contact_xy & (np.abs(truck[:, 2] - person[:, 2]) < .5 * (dt[2] + dp[2]))
    assert not contact[0]
    # For disjoint convex polygons the closest pair has at least one vertex.
    dist = np.minimum(vertex_to_box(va, person, b, dp), vertex_to_box(vb, truck, a, dt))
    dist[contact_xy] = 0.
    hits = np.flatnonzero(contact)
    first = int(hits[0]) if len(hits) else None
    assert branch["first_contact"] == (math.ceil(first / 10) if first is not None else None)
    stop = next(f["step"] for f in frames if f["step"] > 46 and f["a20"]["speed"] < 1e-8)
    return dict(contact_s=None if first is None else first / 100,
                displayed_contact_step=branch["first_contact"], stop_s=stop / 10,
                min_xy_box_gap_m=float(dist.min()), first_min_gap_s=int(np.argmin(dist)) / 100,
                speed_at_screenshot_m_s=frames[61]["a20"]["speed"],
                speed_at_step68_m_s=frames[68]["a20"]["speed"],
                a20_distance_m=frames[-1]["a20"]["distance"],
                a9_distance_m=frames[-1]["a9"]["distance"],
                ego_distance_m=frames[-1]["ego"]["distance"])


def verify_export():
    pair = json.loads((HERE / "pair.json").read_bytes())
    checks = json.loads((HERE / "checks.json").read_bytes())
    assert hashlib.sha256((HERE / "pair.json").read_bytes()).hexdigest() == checks["pair_sha256"]
    assert pair["seed"] == 113 and pair["draw"] == 0
    assert pair["fps"] == 10 and pair["raw_start"] == 70
    assert len(pair["others"]) == 23
    assert pair["track_ids"]["ped31"] == "hwjbzpqVKF5st6Cw21qCyg"
    branches = pair["branches"]
    metrics = {}
    for name, branch in branches.items():
        frames = branch["frames"]
        assert checks["checks"][name]["source_sha"] == checks["checks"][name]["replay_sha"]
        assert len(frames) == 81
        for t, f in enumerate(frames):
            assert f["step"] == t and f["raw"] == 70 + t and f["t"] == t / 10
            if t:
                assert 99000 < f["map_timestamp"] - frames[t-1]["map_timestamp"] < 101000
            assert set(f["others"]) == set(pair["others"])
            for state in [*(f[k] for k in pair["dims"]), *f["others"].values()]:
                assert all(math.isfinite(v) for v in state.values())
        for k in pair["dims"]:
            original = frames[0]["original"][k]
            assert max(abs(frames[0][k][j] - original[j]) for j in ("x", "y", "z")) < 1e-9
            assert abs(frames[0][k]["yaw"] - original["yaw"]) < 1e-6
        metrics[name] = pair_measurement(branch, pair["dims"])
    for a, b in zip(branches["plain"]["frames"], branches["yield"]["frames"]):
        assert all(a[k] == b[k] for k in ("ped31", "raw", "map_timestamp", "original", "map_offset"))
    assert branches["plain"]["frames"][0] == branches["yield"]["frames"][0]
    assert metrics["plain"]["displayed_contact_step"] == 68
    assert metrics["yield"]["displayed_contact_step"] is None
    return dict(pair_sha256=checks["pair_sha256"], pair_metrics=metrics,
                objects_per_step=27, shared_pedestrian_states=81, interpolation_ms=10)


def check_roundtrip(scene, pair, name, model, states):
    """Match every serialized world-space pose back to an original map-space state."""
    track_ids = {b["track_index"] + 1: b["track_id"] for b in scene["frames"][70]["boxes"]}
    explicit = {track: key for key, track in pair["track_ids"].items()}
    order = ["ego" if k == 0 else explicit.get(track_ids[k], track_ids[k]) for k in model.ids]
    max_delta = 0.
    for i, frame in enumerate(pair["branches"][name]["frames"]):
        raw = scene["frames"][70+i]
        assert frame["map_offset"] == raw["map_offset"] and frame["map_timestamp"] == raw["timestamp_us"]
        rows = [frame[key] if key in pair["dims"] else frame["others"][key] for key in order]
        world = np.array([[p[k] for k in ("x", "y", "z", "yaw")] for p in rows])
        world[:, :3] += raw["map_offset"]
        assert np.array_equal(world[:, 3], states[i, :, 3])
        max_delta = max(max_delta, float(np.max(abs(world[:, :3] - states[i, :, :3]))))
    assert max_delta < 1e-10
    return dict(max_abs_xyz_m=max_delta, exact_heading=True, state_count=len(states) * len(order))


def replay_all():
    from extract import (STUDY, SCENE, SOURCE_HASH, EVIDENCE, load_policies, build_history,
                         rollout, sha, encode, site_pair)
    assert sha(SCENE.read_bytes()) == SOURCE_HASH
    scene = json.load(gzip.open(SCENE))
    hist = build_history(scene)
    evidence = json.loads(EVIDENCE.read_bytes())
    sync, _ = site_pair()
    assert sha(encode(hist)) == evidence["source"]
    Adaptive, start, Factor, overlap = load_policies(STUDY, evidence)
    pair = json.loads((HERE / "pair.json").read_bytes())
    groups, trials, roundtrip = {}, {}, {}
    for mode in ("go", "slow"):
        for seed in (113, 17):
            model = Adaptive(hist, seed, int(evidence["source"][:8], 16))
            ped = int(np.flatnonzero(model.ids == 31)[0])
            reference = None
            for on, name in enumerate(("plain", "yield")):
                key = f"{seed}_{mode}_1{on}"
                ref = evidence["results"][key]
                z = rollout(model, start, Factor, bool(on), mode)
                assert sha(z.tobytes()) == ref["sha"]
                assert sha(z[:, :, ped].tobytes()) == ref["ped_sha"]
                if seed == pair["seed"] and mode == "go":
                    roundtrip[name] = check_roundtrip(scene, pair, name, model, z[pair["draw"]])
                if reference is not None:
                    assert np.array_equal(reference, z[:, :, ped])
                reference = z[:, :, ped].copy()
                pairs = [overlap(row[:, :, :4], model)["new"] for row in z]
                count = sum(bool(p) for p in pairs)
                kinds = Counter(f"{a}-{b}" for p in pairs for a, b in p)
                assert ref["affected"] == count and dict(kinds) == ref["counts"]
                assert set(kinds) <= {"24-31"}
                assert len(z) == ref["episodes"] == 32
                agg = groups.setdefault(mode, {}).setdefault(name, {"new_contacts": 0, "cases": 0})
                agg["new_contacts"] += count
                agg["cases"] += len(z)
                trials[key] = dict(replay_sha256=sha(z.tobytes()), exact_match=True,
                                   new_contacts=count, episodes=len(z), ped_sha256=ref["ped_sha"])
                if mode == "go":
                    page = sync["traffic"]["summary"][on]
                    assert ref["sha"] in page["trial_sha256"]
                print(key, count, len(z), flush=True)
    for on, name in enumerate(("plain", "yield")):
        page = sync["traffic"]["summary"][on]
        assert groups["go"][name] == dict(new_contacts=page["contacts"], cases=page["cases"])
        assert groups["slow"][name] == dict(new_contacts=0, cases=64)
    return dict(groups=groups, trials=trials, roundtrip=roundtrip, episodes=256, input_history_raw=[60, 70],
                future_labels_used_by_policy=False, new_contact_pair=["a20", "ped31"],
                contact_rule="strict 2D OBB overlap and overlapping height, excluding initially overlapping pairs")


if __name__ == "__main__":
    assert __debug__, "Run with checks enabled"
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    out = verify_export()
    print(json.dumps(out, indent=2), flush=True)
    if args.replay:
        out["replay"] = replay_all()
        (HERE / "verification.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
