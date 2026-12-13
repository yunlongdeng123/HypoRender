"""Prepare CPU counterfactuals for scene-065. Run causal_check.py to export.

The longitudinal policy consumes one timestamp at a time. The controlled vehicle
is the ego. Only a9 is perturbed externally. All turns, heights, lateral motion
and all other identities follow the original clock. No image is used by IDM.
"""
import csv
import gzip
import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "single"))
import speed

CHECKS = HERE.parents[2] / "deliverables/research/scene065_edit_20261213/ego/checks"
SPEED_SHA = "67b32dc5c9a633b46fd14c5cc28a53b73e2cf202fcc54265b11d7aba972b35e5"
TAKEOVER = 10
IDM_CLEARANCE = 3.25
RESIDUAL_CLEARANCE = 3.50
PAIRS = (
    ("replay", "replay", 0, "原轨迹回放"),
    ("idm", "idm", 3, "跟车 · 3 帧延迟"),
    ("residual", "residual", 3, "轨迹残差 · 3 帧延迟"),
    ("instant", "idm", 0, "跟车 · 无延迟"),
    ("delayed", "idm", 6, "跟车 · 6 帧延迟"),
)


@dataclass(frozen=True)
class Sample:
    raw: int
    time: float
    ego: np.ndarray        # centre x, y, yaw, length, width
    forward: np.ndarray    # horizontal unit vector
    rear_xy: np.ndarray
    a9: np.ndarray         # original lead state
    pulse: np.ndarray      # x,y,z in metres, z=0
    distance: float
    v_a9: float            # annotations, for display only
    dv_a9: float

    def lead(self, brake):
        box = self.a9.copy()
        if brake:
            box[:2] += self.pulse[:2]
        return box


def load(tracks=speed.TRACKS, aliases=speed.ALIASES, plan=speed.HERE / "speed.json"):
    raw = Path(tracks).read_bytes()
    pulse = Path(plan).read_bytes()
    speed.require(hashlib.sha256(raw).hexdigest() == speed.TRACK_SHA and
                  hashlib.sha256(pulse).hexdigest() == SPEED_SHA, "Unexpected physical input")
    data = json.loads(pulse)
    frames = json.loads(gzip.decompress(raw))["frames"]
    with Path(aliases).open(encoding="utf-8-sig") as stream:
        names = {r["track_id"]: r["actor_alias"] for r in csv.DictReader(stream)
                 if r["scene_key"] == "waymo-val-065"}
    speed.require(names[speed.A9] == data["actor"] == "a9" and data["track_id"] == speed.A9 and
                  data["checkpoint_sha256"] == speed.CHECKPOINT and len(frames) == len(data["rows"]) == 199,
                  "Candidate identity, model or time base changed")
    observations = [{b["track_id"]: b for b in f["boxes"]} for f in frames]
    rear_id, = [tid for tid, alias in names.items() if alias == "a0"]
    others = [rear_id] + sorted(set().union(*observations) - {speed.A9, rear_id})
    # Median dimensions of passive tracks are for the offline separation test only.
    dims = {tid: np.median([o[tid]["dimensions"][:2] for o in observations if tid in o], axis=0)
            for tid in others}
    passive = np.full((199, len(others), 5), np.nan)
    samples = []
    for i, (f, obs, row) in enumerate(zip(frames, observations, data["rows"])):
        speed.require(i == f["raw"] == row["raw"] and f["timestamp_us"] == row["timestamp_us"],
                      "Misaligned raw timestamp")
        off = np.array(f["map_offset"])
        pose = np.array(f["ego"])
        axis = pose[:2, 0] / np.linalg.norm(pose[:2, 0])
        rear = pose[:2, 3] + off[:2]
        centre = rear + pose[:2, :3] @ [1.458, 0., .9]
        ego = np.array([*centre, np.arctan2(*axis[::-1]), 5.224, 2.05])
        a9 = obs[speed.A9]
        lead = np.array([*(a9["xyz"]+off)[:2], a9["yaw"], *a9["dimensions"][:2]])
        for j, tid in enumerate(others):
            if tid in obs:
                b = obs[tid]
                passive[i, j] = [*(b["xyz"]+off)[:2], b["yaw"], *dims[tid]]
        samples.append(Sample(i, row["time_s"], ego, axis, rear, lead, np.array(row["a9_delta_map_m"]),
                              row["a9_longitudinal_delta_m"], row["a9_speed_mps"], row["a9_speed_delta_mps"]))
    speed.require(np.flatnonzero(np.isfinite(passive[:, 0, 0])).tolist() == list(range(50, 199)),
                  "Unexpected rear coverage")
    return samples, passive


def idm(v, gap, lead_speed, *, clearance, desired=10., headway=1.55, amax=1.8, comfort=2.6):
    """Scalar longitudinal law from streetworld_iteration_20261212/wosac/idm.py.

    Use a deterministic parameter setting for this approach and StreetWorld's
    ego acceleration envelope. Values were explored on this scene.
    """
    closing = max(0., v-lead_speed)
    target = clearance + headway*v + v*closing/(2*np.sqrt(amax*comfort))
    a = amax*(1. - (v/desired)**4 - (target/max(.25, gap))**2)
    return min(2.5, max(-4.5, a))


def run(samples, *, policy="idm", brake=True, delay=3, clearance=None):
    """Causal streaming rollout. Command at i advances position at i+1.

    IDM integrates its own speed. Residual mode applies the difference of the
    modified and same-raw logged IDM commands to the measured displacement.
    Only residual mode uses a parallel unperturbed reference after takeover.
    """
    speed.require(policy in ("replay", "idm", "residual") and type(brake) is bool and
                  type(delay) is int and 0 <= delay <= 6 and (policy != "replay" or delay == 0),
                  "Bad policy or reaction delay")
    if clearance is None:
        clearance = RESIDUAL_CLEARANCE if policy == "residual" else IDM_CLEARANCE
    speed.require(np.isfinite(clearance) and clearance > 0., "Bad standstill clearance")
    history = deque(maxlen=3)
    requests = deque(maxlen=delay+1)
    rows = []
    v = command = None
    shift = 0.
    for i, obs in enumerate(samples):
        speed.require(obs.raw == i, "Nonconsecutive observation")
        lead = obs.lead(brake)
        if i:
            prev = history[-1]
            dt = obs.time - prev.time
            speed.require(.099 < dt < .101, "Unexpected sensor period")
            travel = (obs.rear_xy - prev.rear_xy) @ prev.forward
            log_speed = max(0., travel/dt)
            if i <= TAKEOVER or policy == "replay":
                v = log_speed
            elif policy == "idm":
                vn = max(0., v+command*dt)
                moving_time = dt if v+command*dt >= 0 else -v/command
                shift += .5*(v+vn)*moving_time - travel
                v = vn
            else:
                # Apply the command from the previous timestamp, limiting
                # any extra reverse motion when the recording reaches rest.
                dv = v - prev_log_speed
                dv_next = max(-log_speed, dv + command*dt)
                shift += max(-max(0., travel), .5*dt*(dv+dv_next))
                v = log_speed + dv_next
            prev_log_speed = log_speed

        ego = obs.ego.copy()
        ego[:2] += shift*obs.forward
        gap = speed.projections(ego, lead)[0]
        if i and policy != "replay":
            old = history[0]
            def lead_estimate(box, active):
                dx = box[:2] - old.lead(active)[:2]
                return max(0., (dx @ obs.forward)/(obs.time-old.time))
            request = idm(v, gap, lead_estimate(lead, brake), clearance=clearance)
            if policy == "residual":
                request -= idm(log_speed, speed.projections(obs.ego, obs.a9)[0],
                               lead_estimate(obs.a9, False), clearance=clearance)
            requests.append(request)
            if i >= TAKEOVER:
                if i == TAKEOVER:
                    command = (0. if policy == "residual" else
                               (v-rows[i-4]["ego_speed_mps"])/(obs.time-rows[i-4]["time_s"]))
                # Same smoothing as StreetWorld IDM without stochastic noise.
                # Limit the command slew using elapsed time, not future dt.
                command += np.clip(.40*(requests[0]-command), -3.*dt, 3.*dt)
        rows.append(dict(raw=i, time_s=obs.time, ego_longitudinal_delta_m=shift,
                         ego_delta_map_m=[*(shift*obs.forward), 0.],
                         a9_longitudinal_delta_m=obs.distance if brake else 0.,
                         a9_delta_map_m=obs.pulse.tolist() if brake else [0., 0., 0.],
                         ego_speed_mps=v, a9_speed_mps=obs.v_a9 + (obs.dv_a9 if brake else 0.),
                         gap_m=gap, command_mps2=command,
                         observed_raw=None if command is None else i-delay))
        history.append(obs)
    return rows


def assess(samples, passive, rows, base, policy, brake):
    """Post hoc metrics only. Geometry and scores never enter the controller."""
    ego = np.stack([s.ego for s in samples])
    lead = np.stack([s.lead(brake) for s in samples])
    ego[:, :2] += np.array([r["ego_delta_map_m"][:2] for r in rows])
    gap, _ = speed.projections(ego, lead)
    rear_gap, _ = speed.projections(passive[:, 0], ego)
    speed.require(np.allclose(gap, [r["gap_m"] for r in rows], atol=1e-10, rtol=0), "Gap mismatch")
    # Certify each affected unordered pair once. Other actors retain their logs.
    lower_ego, n_ego = speed.swept(ego[:, None], np.concatenate([lead[:, None], passive], axis=1))
    lower_a9, n_a9 = speed.swept(lead[:, None], passive)
    s = np.array([r["ego_longitudinal_delta_m"] for r in rows])
    effect = s - [r["ego_longitudinal_delta_m"] for r in base]
    t = np.array([r["time_s"] for r in rows])
    def commands(records):
        return np.array([r["command_mps2"] or 0. for r in records])
    def first(array, threshold=1.e-9):
        indices = np.flatnonzero(abs(array) > threshold)
        return int(indices[0]) if indices.size else None
    command = commands(rows)
    change = command - commands(base)
    control_raw, pose_raw = first(change), first(effect)
    active = command[TAKEOVER:-1]  # raw198 has no subsequent transition
    jerk = np.diff(active)/np.diff(t[TAKEOVER:-1])
    return dict(min_gap_m=float(gap.min()), min_gap_raw=int(gap.argmin()),
                min_rear_m=float(np.nanmin(rear_gap)), min_rear_raw=int(np.nanargmin(rear_gap)),
                passes_gap_screen=bool(gap.min() >= 2. and np.nanmin(rear_gap) >= 2.),
                min_swept_bound_m=min(lower_ego, lower_a9), swept_pair_intervals=n_ego+n_a9,
                max_abs_offset_m=float(abs(s).max()), max_abs_effect_m=float(abs(effect).max()),
                first_control_response_raw=control_raw, first_position_response_raw=pose_raw,
                response_s=None if control_raw is None else float(t[control_raw]-t[TAKEOVER+1]),
                first_005_mps2_raw=first(change, .05), first_10cm_raw=first(effect, .1),
                max_abs_accel_mps2=float(abs(active).max()) if policy == "idm" else None,
                max_abs_jerk_mps3=float(abs(jerk).max()) if policy == "idm" else None)


def build(samples, passive):
    branches = {}
    for group, policy, delay, name in PAIRS:
        for brake in (False, True):
            rows = run(samples, policy=policy, delay=delay, brake=brake)
            base = branches[group+"_base"]["rows"] if brake else rows
            key = group + ("_brake" if brake else "_base")
            branches[key] = dict(label=name+(" · a9 减速" if brake else " · a9 原轨迹"),
                                 policy=policy, delay_frames=delay, intervention=brake,
                                 summary=assess(samples, passive, rows, base, policy, brake), rows=rows)
    return dict(schema="scene065.ego.causal.v1", scene="waymo-val-065", checkpoint_sha256=speed.CHECKPOINT,
                tracks_sha256=speed.TRACK_SHA, speed_sha256=SPEED_SHA, branches=branches,
                metadata=dict(
                    handover_raw=TAKEOVER, first_lead_change_raw=TAKEOVER+1, intervention_window=[10, 50],
                    idm_clearance_m=IDM_CLEARANCE, residual_clearance_m=RESIDUAL_CLEARANCE,
                    rear_observed_raw=[50, 198], gap_screen_m=2.,
                    geometry="原时刻水平前向平移，保留高度、朝向与周车轨迹",
                    observation="按物理状态计算车距，取最多三帧向后差分估算前车速度",
                    intervention="a9 沿朝向累计少走 1.6 米，峰值速度变化约 −0.75 米每秒",
                    speed="自车回放取单步后向差分，静止抖动截零，raw000 无前帧。a9 展示标注速度加干预量",
                    policy="IDM 采用本场景测试参数。残差组按当帧双轨迹控制差修正自车回放",
                    command="IDM 为实际加速度指令，残差组为增量。延迟作用于所用的观测，两者另有平滑和变化率限制",
                    comfort="仅 IDM，raw010–197 的加速度指令与相邻指令差分峰值",
                    response="与同策略无干预对照，阈值 1e−9。另列指令差超过 0.05 米每二次方秒和位置差超过 10 厘米的时刻",
                    separation="观测框水平面有向矩形，中心线性插值、朝向按最短弧插值，检验相邻帧均在场的配对"))
