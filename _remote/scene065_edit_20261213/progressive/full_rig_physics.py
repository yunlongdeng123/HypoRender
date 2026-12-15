"""CPU-only scene-065 R17–19 paired counterfactuals and independent replay.

Run CPU only (CUDA_VISIBLE_DEVICES empty). First run wosac/recheck.py
<absolute output>/sdk.json cases/s17/local065/adaptive, then this file with
the SDK's NumPy 1.23.5 and CPU features at their default. The crossing
replay launches the original visual CPU environment with NumPy 1.26.4.
Only small digests are exported.
"""
import ast
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "full_rig_physics01"
ST = HERE.parents[2] / "streetworld_iteration_20261212"
W = ST / "wosac"
V = ST / "visual"
SRC = W / "inputs/local065.json"
CASE = W / "cases/s17/local065/adaptive"
REG = HERE.parent / "registry.json"
CAT = HERE.parent / "candidates.json"
sys.path.insert(0, str(W))
from adaptive import Adaptive


def sha(p):
    return hashlib.sha256(p.read_bytes() if isinstance(p, Path) else p.tobytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda a: a.item() if isinstance(a, np.generic) else a.tolist())
    tmp = p.with_suffix(".tmp")
    tmp.write_text(data + "\n", encoding="utf-8")
    tmp.replace(p)


def physical_fn(name, sym):
    # Load only the original pure functions. Avoid visual imports and GPU setup.
    p = V / name
    func, = [f for f in ast.parse(p.read_bytes()).body
             if isinstance(f, (ast.FunctionDef, ast.ClassDef)) and f.name == sym]
    env = {"np": np}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(p), "exec"), env)
    return env[sym]


overlap = physical_fn("queue_test.py", "overlap")
start_queue = physical_fn("crossing.py", "start_queue")
Factor = physical_fn("cross_ablate.py", "Factor")
registry = read(REG)
roster = {v["object_id"]: dict(name=k, independent_35k=v["renderable"])
          for k, v in registry["aliases"].items() if v["in_world"]}
roster[0] = dict(name="ego", independent_35k=False)
for pid in (15, 16, 31, 41):
    roster[pid] = dict(name="pedestrian_" + str(pid), independent_35k=False)


def label(oid):
    return roster[oid]["name"]


def load(seed):
    model = Adaptive(read(SRC), seed, int(sha(SRC)[:8], 16))
    assert set(roster) == set(model.ids) and model.ego == 0
    assert sum(a["independent_35k"] for a in roster.values()) == 13
    assert [label(i) for i in (40, 10, 24, 4)] == ["a0", "a9", "a20", "a3"]
    return model


def collect(z, m):
    assert z.shape == (32, 81, 27, 8) and np.isfinite(z).all()
    rows = [overlap(row[:, :, :4], m) for row in z]
    assert all(d["initial"] == rows[0]["initial"] for d in rows)
    def names(pair):
        return " / ".join(map(label, pair))
    counts = {}
    for row in rows:
        for pair in row["new"]:
            counts[names(pair)] = counts.get(names(pair), 0) + 1
    return dict(initial=list(map(names, rows[0]["initial"])), new_pair_rollouts=counts,
                affected_rollouts=sum(bool(r["new"]) for r in rows),
                ego_contact_rollouts=sum(r["ego"] for r in rows))


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def stats(nums):
    if not len(nums):
        return None
    return dict(n=len(nums), minimum=np.min(nums), median=np.median(nums), maximum=np.max(nums))


def separation(a, b):
    # [x,y,yaw,length,width]. Positive separation along at least one SAT axis
    # guarantees disjoint boxes. Not a Euclidean distance for diagonal pairs.
    c, s = np.abs(np.cos(a[:, 2]-b[:, 2])), np.abs(np.sin(a[:, 2]-b[:, 2]))
    dx, dy = (a[:, :2]-b[:, :2]).T
    axes = []
    for p, q in ((a, b), (b, a)):
        C, S = np.cos(p[:, 2]), np.sin(p[:, 2])
        axes += [np.abs(dx*C+dy*S)-.5*(p[:, 3]+q[:, 3]*c+q[:, 4]*s),
                 np.abs(dy*C-dx*S)-.5*(p[:, 4]+q[:, 4]*c+q[:, 3]*s)]
    return np.maximum.reduce(axes)


def substeps(box):
    d = np.diff(box, axis=0)
    d[:, 2] = np.arctan2(np.sin(d[:, 2]), np.cos(d[:, 2]))
    between = box[:-1, None]+d[:, None]*(np.arange(10)[None, :, None]/10)
    return np.vstack((between.reshape(-1, 5), box[-1]))


def rear():
    meta = read(W / "sources.json")["local065"]
    p = W / meta["path"]
    assert sha(p) == meta["sha256"] and registry["catalog_sha"] == read(CAT)["sha256"]
    g = json.loads(gzip.decompress(p.read_bytes()))
    logs = [[], [], []]
    valid = []
    for f in g["frames"]:
        ids = {a["track_id"]: a for a in f["boxes"]}
        if read_cache["a0"] not in ids:
            continue
        valid.append(f["raw"])
        T, off = np.array(f["ego"]), np.array(f["map_offset"])
        center = T[:3, 3]+T[:3, :3]@[1.458, 0, .9]+off
        logs[0].append([*center[:2], math.atan2(T[1, 0], T[0, 0]), 5.224, 2.05])
        for i, alias in enumerate(("a0", "a9"), 1):
            b = ids[read_cache[alias]]
            assert label(b["track_index"]+1) == alias
            logs[i].append([*(np.array(b["xyz"])+off)[:2], b["yaw"], *b["dimensions"][:2]])
    assert valid == list(range(50, 199))
    ego, rear, front = np.asarray(logs)
    t0 = 5  # raw055, after 0.5 s of shared observed history
    def head(box):
        return np.array([np.cos(box[t0, 2]), np.sin(box[t0, 2])])
    def init(box):
        return float((box[t0, :2]-box[t0-2, :2])@head(box)/.2)
    def pair(a, b):
        aa, bb = substeps(a), substeps(b)
        gap = separation(aa, bb)
        hit = first(gap <= 0)
        return dict(min_sat_clearance_m=gap.min(), raw_at_min=50+np.argmin(gap)/10,
                    first_contact_raw=None if hit is None else 50+hit/10,
                    contact=hit is not None, initial_gap_m=gap[0])
    results, states = {}, {}
    for mode, delay, decel in (("hold_1s", 10, 1.6), ("brake_now", 0, 1.6),
                               ("hold_1s_strong", 10, 2.0), ("brake_now_strong", 0, 2.0)):
        # Longitudinal stress test only. Hold is bounded to avoid running into a9.
        e, r = ego.copy(), rear.copy()
        u, w = head(e), head(r)
        ev, rv = init(e), init(r)
        speeds = []
        for i in range(t0, len(e)-1):
            gap = (e[i, :2]-r[i, :2])@w-.5*(e[i, 3]+r[i, 3])
            desired = 2.1+1.38*rv+rv*max(0, rv-ev)/(2*math.sqrt(1.8*2.6))
            a = np.clip(1.8*(1-(rv/init(rear))**4-(desired/max(.25, gap))**2), -6.5, 1.8)
            rv1 = max(0., rv+.1*a)
            ev1 = max(0., ev-(.1*decel if i >= t0+delay else 0))
            for boxes, h, v, v1 in ((e, u, ev, ev1), (r, w, rv, rv1)):
                boxes[i+1] = boxes[i]
                boxes[i+1, :2] += .05*(v+v1)*h
            speeds.append([ev1, rv1])
            ev, rv = ev1, rv1
        states[mode] = e, r, np.asarray(speeds)
        results[mode] = dict(delay_s=delay/10, decel_mps2=decel, ego_vs_a9=pair(e, front),
                             log_a0=pair(e, rear), idm_a0=pair(e, r), ego_sha256=sha(e),
                             idm_sha256=sha(r), idm_end_speed_mps=rv)
    comparisons = {}
    for suffix in ("", "_strong"):
        e0, r0, s0 = states["hold_1s"+suffix]
        e1, r1, s1 = states["brake_now"+suffix]
        assert np.array_equal(e0[:t0+1], e1[:t0+1]) and np.array_equal(r0[:t0+2], r1[:t0+2])
        first_ego, first_rear = [56+first(v) for v in (s0 != s1).T]
        assert (first_ego, first_rear) == (56, 57)
        decel = results["hold_1s"+suffix]["decel_mps2"]
        assert results["brake_now"+suffix]["decel_mps2"] == decel
        comparisons[str(decel)] = dict(hold="hold_1s"+suffix, immediate="brake_now"+suffix,
            first_ego_speed_delta_raw=first_ego, first_a0_speed_delta_raw=first_rear,
            peak_reactive_speed_delta_mps=np.max(abs(s0[:, 1]-s1[:, 1])))
    return dict(status="paired_longitudinal_physics_only", valid_raw=[50, 198], missing_raw=[0, 49],
                log_sha256=sha(p), logged_ego_vs_logged_rear=pair(ego, rear), log_a0_sha256=sha(rear),
                raw055_speeds_mps=dict(ego=init(ego), a0=init(rear)),
                intervention_raw=55, same_history=True, log_a0_speed_delta=0, matched_deceleration=comparisons,
                arms=results, parameters=dict(rear_policy="isolated longitudinal IDM, prior state only",
                cruise_mps=init(rear), standstill_m=2.1, headway_s=1.38, max_accel=1.8,
                comfortable_brake=2.6, max_brake=6.5, fixed_heading_from_raw=55),
                gaps=["No independent a0 appearance", "Pair intervention only; no other response or camera updates",
                      "Hold is 1 s then stop; both branches include a9 as a logged forward guard"])


def corridor(z, m):
    # Independent reconstruction of the crossing predictor for a20 and pedestrian 31.
    a, p = [int(np.flatnonzero(m.ids == k)[0]) for k in (24, 31)]
    car, ped = z[:, :-1, a], z[:, :-1, p]
    dx, dy = np.moveaxis(ped[:, :, :2]-car[:, :, :2], -1, 0)
    h, phi = car[:, :, 3], ped[:, :, 3]-car[:, :, 3]
    c, s = np.cos(h), np.sin(h)
    length, width = m.dims[p, :2]
    L = .5*(m.dims[a, 0]+abs(np.cos(phi))*length+abs(np.sin(phi))*width)
    B = .5*(m.dims[a, 1]+abs(np.cos(phi))*width+abs(np.sin(phi))*length)
    tau = np.arange(0., 3.01, .2)
    travel = ped[:, :, 4, None]*tau
    px = (dx*c+dy*s)[:, :, None]+np.cos(phi+m.slip[p])[:, :, None]*travel
    py = (dy*c-dx*s)[:, :, None]+np.sin(phi+m.slip[p])[:, :, None]*travel
    inside = (abs(car[:, :, 2]-ped[:, :, 2]) < 2.5)[:, :, None] & (px > 0) & (abs(py) < B[:, :, None]+.55)
    gap = np.where(inside, px-L[:, :, None], np.inf).min(axis=2)
    return gap, inside.any(axis=2)


def crossing():
    src = read(V / "cross_ablate.json")
    assert src["source"] == sha(SRC) and src["policy"] == sha(V/"crossing.py")
    assert src["script"] == sha(V/"cross_ablate.py")
    summaries = {}
    for seed in (17, 113):
        m = load(seed)
        idx = {label(k): i for i, k in enumerate(m.ids)}
        for mode in ("go", "slow"):
            outputs, paired = {}, []
            for use in (False, True):
                ref = src["results"][f"{seed}_{mode}_1{int(use)}"]
                f = Factor(m, True, use)
                x = m.init()
                frames = [x]
                for t in range(80):
                    x.setflags(write=False)
                    x = start_queue(t, x, f, mode, True)
                    frames.append(x)
                z = np.stack(frames, axis=1)
                assert sha(z) == ref["sha"] and sha(z[:, :, idx["pedestrian_31"]]) == ref["ped_sha"]
                contact = collect(z, m)
                assert contact["affected_rollouts"] == ref["affected"]
                expected = {" / ".join(label(int(i)) for i in k.split("-")): v
                            for k, v in ref["counts"].items()}
                assert expected == contact["new_pair_rollouts"]
                outputs["on" if use else "off"] = dict(state_sha256=sha(z), exact_archive_replay=True,
                    contacts=contact, final_travel_m={k: stats(z[:, -1, idx[k], 7]) for k in ("a20", "a9", "ego")})
                paired.append(z)
            off, on = paired
            assert np.array_equal(off[:, :, m.ped], on[:, :, m.ped])
            gap, inside = corridor(on, m)
            delta = abs(off[:, :, :, 4]-on[:, :, :, 4]) > 1e-8
            starts = {k: stats([t/10 for r in delta[:, :, idx[k]] if (t := first(r)) is not None])
                      for k in ("a20", "a9", "ego")}
            a = idx["a20"]
            brakes, stop, clearance, first_inside, start_gap = [], [], [], [], []
            for i in range(32):
                h = first(inside[i])
                if h is not None:
                    first_inside.append(h/10)
                t = first(delta[i, :, a])
                if t is None:
                    continue
                assert t > 0 and inside[i, t-1]
                start_gap.append(gap[i, t-1])
                row = on[i, :, a]
                j = first((row[:, 5] < -1e-6) & (np.arange(len(row)) >= t))
                if j is not None:
                    brakes.append((j-1)/10)
                    k = first((row[:, 4] <= 1.e-6) & (np.arange(len(row)) >= j))
                    if k is not None:
                        stop.append(row[k, 7]-row[j-1, 7])
                        if k < 80 and inside[i, k]:
                            clearance.append(gap[i, k])
            summaries[f"{seed}_{mode}"] = dict(**outputs, pedestrian_trajectories_identical=True,
                pedestrian_sha256=sha(on[:, :, m.ped]), noise_sha256=sha(m.r),
                first_speed_difference_s=starts, first_forecast_for_pedestrian31_s=stats(first_inside),
                a20_forecast_gap_before_first_effect_m=stats(start_gap),
                a20_first_deceleration_command_after_effect_s=stats(brakes),
                a20_distance_from_decel_to_zero_m=stats(stop),
                a20_still_in_predicted_corridor_gap_when_stopped_m=stats(clearance),
                a20_no_speed_effect=32-len(start_gap), a20_effect_without_subsequent_stop=len(start_gap)-len(stop))
            print("R18", seed, mode, outputs["off"]["contacts"], outputs["on"]["contacts"], flush=True)
    return dict(status="physics_replayed", crossing_only_factor=True, follow=True,
                acceleration_clip_mps2=[-3.8, 2.0], nominal_accel_mps2=dict(go=1.50, slow=.90),
                lookahead_s=3., lookahead_step_s=.2, corridor_extra_width_m=.55, arms=summaries,
                gaps=["No independent pedestrian appearance, occlusion or detector verification",
                      "Stopping distance only recorded when speed reaches zero within this horizon"])


def joint():
    from waymo_open_dataset.protos import sim_agents_submission_pb2
    m = load(17)
    sample, resume = [read(CASE / (k+".json")) for k in ("sample", "resume")]
    assert sample["input_sha"] == sha(SRC) and sample["noise_sha"] == sha(m.r)
    assert all(sha(W/name) == v for name, v in sample["code_sha"].items())
    x = m.init()
    frames = [x]
    # Inspect exactly the controls actually used. Invoking a second vectorized
    # control pass can change last bits solely due to allocation alignment.
    controls, actions = m.controls, []
    def trace(old, step):
        assert old is x and step == t and not old.flags.writeable and not actions
        a, w = controls(old, step)
        actions.append((a.copy(), w.copy()))
        return a, w
    m.controls = trace
    for t in range(80):
        x.setflags(write=False)
        y = m.advance(x, t)
        a, w = actions.pop()
        v = np.maximum(0, x[:, :, 4]+.1*a)
        ds = .05*(v+x[:, :, 4])
        h = x[:, :, 3]+.05*np.where(ds > 0, w, 0)+m.slip
        assert np.array_equal(y[:, :, 4], v)
        assert np.array_equal(y[:, :, 0], x[:, :, 0]+ds*np.cos(h))
        assert np.array_equal(y[:, :, 1], x[:, :, 1]+ds*np.sin(h))
        frames.append(y)
        x = y
    z = np.stack(frames, axis=1)
    states = np.ascontiguousarray(z[:, 1:, :, :4].transpose(0, 2, 1, 3))
    assert sample["trajectory_sha"] == resume["trajectory_sha"]
    for name in ("sample", "resume"):
        with np.load(CASE/(name+".npz"), allow_pickle=False) as f:
            reference = f["states"]
            assert sha(reference) == sample["trajectory_sha"] and np.array_equal(f["ids"], m.ids)
            assert np.array_equal(reference.astype("f"), states.astype("f"))
            float64_error = float(np.max(np.abs(reference-states)))
    submission = sim_agents_submission_pb2.ScenarioRollouts.FromString((CASE/"rollouts.pb").read_bytes())
    assert len(submission.joint_scenes) == 32
    for i, bundle in enumerate(submission.joint_scenes):
        ts = bundle.simulated_trajectories
        assert [r.object_id for r in ts] == list(m.ids)
        got = np.array([[list(r.center_x), list(r.center_y), list(r.center_z), list(r.heading)] for r in ts])
        assert np.array_equal(got.transpose(0, 2, 1), states[i].astype("f"))
    sdk, score = read(OUT/"sdk.json"), read(CASE/"score.json")
    assert sdk["pb_exact"] and sdk["max_abs_error"] == 0 and score["validator_pass"]
    assert sha(CASE/"rollouts.pb") == sdk["rollouts_sha"] == score["rollouts_sha"]
    diagnostics = score["diagnostics"]
    baseline = read(W/"cases/forensics/local065.json")
    initial = []
    for oa, ob in baseline["initial_pairs"]:
        a, b = [int(np.flatnonzero(m.ids == k)[0]) for k in (oa, ob)]
        dz = abs(m.start[a, 2]-m.start[b, 2])-.5*(m.dims[a, 2]+m.dims[b, 2])
        initial.append(dict(pair=[label(oa), label(ob)], vertical_clearance_m=dz,
                            overlapping_vertically=bool(dz < 0)))
    agents = [dict(**roster[k], source="pedestrian kinematics" if m.ped[j] else "adaptive IDM",
                   moving_at_start=bool(m.moving[j])) for j, k in enumerate(m.ids)]
    history = read(W/"cases/vision_summary.json")
    archived = {}
    for k, rec in history.items():
        proof = rec["verification"]
        assert proof["npc_step_count"] == 66560 and proof["equal_float32"]
        archived[k] = dict(ego_contacts=rec["ego_collision_n"], ego_offroad=rec["ego_offroad_n"],
                           npc_steps=proof["npc_step_count"], raw_anchor=proof["frozen_anchor_raw"],
                           SHA256=rec["rollouts_sha"])
    return dict(status="joint_physics_replayed_sdk_rechecked", seed=17, agents=agents, rollouts=32, steps=80,
                state_layout="27 actors x 80 steps x (x,y,z,yaw), float64 C order per future",
                global_sha256=sha(states), futures_sha256=[sha(row) for row in states],
                replay_float64_exact=sha(states) == sample["trajectory_sha"],
                archived_float64_sha256=sample["trajectory_sha"], replay_max_abs_error=float64_error,
                noise_sha256=sha(m.r), readonly_old_state_and_independent_step=True,
                exact_restart_step=40, exact_float32_submission=True, sdk=dict(**sdk, version=score["sdk"]),
                SAT_all_actors=collect(z, m), sdk_evaluation_actors=["ego", "a3", "a9", "a0"],
                archived_sdk_all_actors=dict(initial_planar_pairs=initial,
                    counts=baseline["branches"]["adaptive"],
                    difference="SAT additionally checks vertical interval overlap"),
                sdk_counts={k: diagnostics[k] for k in ("n_collisions", "n_offroad", "incidence_denominator")},
                sdk_scores=score["scores"], archived_separate_triview_comparisons=archived,
                gaps=["Local Perception scenario adapted to WOSAC, not an official benchmark result",
                      "Historical RGB uses a frozen raw070 anchor with separate policies",
                      "No new three-camera ReCam sequences for all joint rollouts"])


read_cache = read(CAT)["aliases"]
if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__
    vis = OUT/"crossing.json"
    if sys.argv[1:] == ["--crossing"]:
        result = crossing()
        result.update(numpy=np.__version__, script_sha256=sha(Path(__file__)))
        save(vis, result)
        sys.exit(0)
    assert not sys.argv[1:] and not os.environ.get("NPY_DISABLE_CPU_FEATURES")
    output = dict(schema="scene065.downstream.cpu.v1", scene="waymo-val-065",
        source_sha256={str(p.relative_to(HERE.parents[2])): sha(p) for p in [
            Path(__file__).resolve(), SRC, REG, CAT, V/"cross_ablate.py", V/"crossing.py", V/"queue_test.py",
            V/"cross_ablate.json", W/"cases/vision_summary.json", W/"recheck.py", W/"dynamics.py", W/"adaptive.py",
            W/"cases/forensics/local065.json", W/"idm.py", CASE/"sample.json", CASE/"score.json", OUT/"sdk.json"]},
        observations="physical states only; image outputs cannot change physical presence",
        sampling="10 Hz, SAT at 10 ms linearly interpolated substeps; initial pairs excluded from new pair counts",
        joint_initial_raw=70, joint_final_raw=150, simulator_training_updates=0, gpu_calls=0,
        numpy=np.__version__, cpu_features="default")
    for k, fn in (("R17", rear), ("R19", joint)):
        output[k] = fn()
        print(k, output[k]["status"], flush=True)
    child = ST.parent/"streetworld_recam_20261212/official/venv/bin/python"
    subprocess.run([str(child), "-Bu", str(Path(__file__).resolve()), "--crossing"],
                   env={k:v for k,v in os.environ.items() if k != "PYTHONPATH"}, check=True)
    output["R18"] = read(vis)
    assert output["R18"]["script_sha256"] == sha(Path(__file__))
    save(OUT/"report.json", output)
    print(sha(OUT/"report.json"), flush=True)
