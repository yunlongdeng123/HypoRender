"""Build and verify causal.json on CPU. --check also compares saved evidence."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

import causal as c
from causal import speed


def check(ok, label):
    if not ok:
        raise AssertionError(label)


def geometry(samples, passive, case):
    """Check instantaneous pairs, including tracks visible for just one raw."""
    rows = case["rows"]
    ego = np.stack([s.ego for s in samples])
    xy = np.stack([s.forward for s in samples])
    ds = np.array([r["ego_longitudinal_delta_m"] for r in rows])
    delta = np.array([r["ego_delta_map_m"] for r in rows])
    np.testing.assert_allclose(delta, np.c_[xy*ds[:, None], np.zeros(199)], atol=1.e-12)
    ego[:, :2] += delta[:, :2]
    lead = np.stack([s.lead(case["intervention"]) for s in samples])
    np.testing.assert_allclose(lead[:, :2]-np.stack([s.a9[:2] for s in samples]),
                               [r["a9_delta_map_m"][:2] for r in rows], atol=1.e-10)
    others = np.concatenate([lead[:, None], passive], axis=1)
    # Independently rank observed boxes with forward centres and overlapping
    # lateral spans, using the same 10 cm lateral pad as IDM.lead.
    car = ego[:, None]
    rel = others[..., :2]-car[..., :2]
    long = np.einsum("nki,ni->nk", rel, xy)
    lat = abs(np.einsum("nki,ni->nk", rel, np.stack([-xy[:, 1], xy[:, 0]], axis=1)))
    yaw = others[..., 2]-car[..., 2]
    co, si = abs(np.cos(yaw)), abs(np.sin(yaw))
    side = .5*(car[..., 4]+co*others[..., 4]+si*others[..., 3])
    front = .5*(car[..., 3]+co*others[..., 3]+si*others[..., 4])
    in_lane = (long > .2) & (lat < side+.10)
    gaps = long-front
    check(in_lane[:, 0].all() and (np.where(in_lane, gaps, np.inf).argmin(axis=1) == 0).all(),
          "a9 is not the nearest vehicle along the ego corridor")
    np.testing.assert_allclose(gaps[:, 0], [r["gap_m"] for r in rows], atol=1.e-9, rtol=0)
    margins = np.hstack([speed.margin(car, others), speed.margin(lead[:, None], passive)])
    count = int(np.isfinite(others[..., 0]).sum()+np.isfinite(passive[..., 0]).sum())
    check(np.isfinite(margins).sum() == count and np.nanmin(margins) > 0., "Nonpositive oriented margin")
    return dict(instantaneous_pairs=count, minimum_margin_m=float(np.nanmin(margins)),
                a9_nearest_frames=int(in_lane[:, 0].sum()))


def validate_idm(samples, case, expected):
    # Independent vectorized observations and longitudinal requests.
    first = c.TAKEOVER
    t = np.array([s.time for s in samples])
    dt = np.diff(t)
    last = np.arange(1, len(t))
    start = np.maximum(0, last-3)
    u = np.stack([s.forward for s in samples])
    box = np.stack([s.lead(case["intervention"])[:2] for s in samples])
    lead_v = ((box[last]-box[start])*u[last]).sum(axis=1)/(t[last]-t[start])
    v = np.array([r["ego_speed_mps"] for r in case["rows"][1:]])
    gap = np.array([r["gap_m"] for r in case["rows"][1:]])
    closing = np.maximum(0., v-np.maximum(0., lead_v))
    # The replay request is the unmodified 3.50 m comparison for residual mode.
    clearance = 3.25 if case["policy"] == "idm" else 3.50
    target = clearance+1.55*v+v*closing/np.sqrt(4*1.8*2.6)
    a = np.clip(1.8*(1.-(v/10.)**4 - (target/gap)**2), -4.5, 2.5)
    feed = a if case["policy"] != "residual" else a-expected
    cmd = np.array([r["command_mps2"] for r in case["rows"][first:]])
    if case["policy"] == "replay":
        check(not any(r["command_mps2"] is not None or r["ego_longitudinal_delta_m"] != 0.
                      for r in case["rows"]), "Ego moved in replay")
        return a
    initial = (v[first-1]-v[first-5])/(t[first]-t[first-4]) if case["policy"] == "idm" else 0.
    past = np.r_[initial, cmd[:-1]]
    bound = 3.*dt[first-1:]
    used = np.arange(first, len(t))-case["delay_frames"]
    np.testing.assert_array_equal([r["observed_raw"] for r in case["rows"][first:]], used)
    np.testing.assert_allclose(cmd, past+np.clip(.4*(feed[used-1]-past), -bound, bound),
                               rtol=0., atol=2.e-10)
    check((v >= 0.).all(), "Negative controlled speed")
    if case["policy"] == "idm":
        check((cmd >= -4.5).all() and (cmd <= 2.5).all(), "IDM command limits")
        vt = v[first-1:-1]
        elapsed = dt[first:]
        vn = np.maximum(0., vt+elapsed*cmd[:-1])
        np.testing.assert_allclose(vn, v[first:], atol=1.e-10, rtol=0.)
        # Compare integrated travel, including any partial last step at rest.
        braking_time = np.divide(vt, -cmd[:-1], out=np.full_like(vt, np.inf), where=cmd[:-1]<0.)
        travel = .5*(vt+vn)*np.minimum(elapsed, braking_time)
        recorded = (np.diff([s.rear_xy for s in samples], axis=0)*u[:-1]).sum(axis=1)
        actual = recorded+np.diff([r["ego_longitudinal_delta_m"] for r in case["rows"]])
        np.testing.assert_allclose(travel, actual[first:], atol=2.e-10, rtol=0.)
    return a


def causality(samples, case):
    kwargs = dict(brake=case["intervention"], policy=case["policy"], delay=case["delay_frames"])
    rows = case["rows"]
    cuts = (0, 8, 10, 11, 13, 14, 15, 25, 38, 50, 76, 103, 128, 197)
    for cut in cuts:
        prefix = samples[:cut+1]
        check(c.run(iter(prefix), **kwargs) == rows[:cut+1], "Truncated prefix drift")
        changes = [replace(s, a9=s.a9+[.7, .1, .02, .1, .1],
                           pulse=s.pulse+[.2, .01, 0.], time=s.time+.00002,
                           ego=s.ego+[.2, .01, 0., 0., 0.], rear_xy=s.rear_xy+[.2, .01])
                   for s in samples[cut+1:]]
        live = c.run(iter(prefix+changes), **kwargs)
        check(live[:cut+1] == rows[:cut+1] and live[cut+1]["gap_m"] != rows[cut+1]["gap_m"],
              "Future state altered a prior decision or had no measurable effect")
    modified = c.run((replace(s, v_a9=200., dv_a9=10.) for s in samples), **kwargs)
    for a, b in zip(rows, modified):
        check({**a, "a9_speed_mps": b["a9_speed_mps"]} == b, "Annotation used by controller")
    return dict(truncated_prefixes=len(cuts), changed_futures=len(cuts), annotation_independence=True)


def verify(samples, passive, data):
    result = {}
    pairs = {}
    reference_requests = None
    for key, case in data["branches"].items():
        rows = case["rows"]
        summary = case["summary"]
        check(len(rows) == 199 and summary["min_gap_m"] > 2. and summary["min_swept_bound_m"] > 0.,
              "Invalid playback range or longitudinal clearance")
        check(summary["passes_gap_screen"] == (key != "residual_brake"), "Unexpected 2 m screen")
        check(rows[0]["ego_speed_mps"] is None and all(r["ego_speed_mps"] >= 0. for r in rows[1:]),
              "Observed speed boundary")
        instant = geometry(samples, passive, case)
        requests = validate_idm(samples, case, reference_requests)
        if key == "replay_base":
            reference_requests = requests
        result[key] = dict(**instant, **causality(samples, case))
    for group, policy, delay, _ in c.PAIRS:
        off, on = (data["branches"][group+"_"+suffix] for suffix in ("base", "brake"))
        check(off["rows"][:11] == on["rows"][:11], "Changed intervention prefix")
        check(on["rows"][11]["gap_m"] < off["rows"][11]["gap_m"], "Missing lead intervention")
        if policy == "residual":
            check(all(r["ego_longitudinal_delta_m"] == 0. and r["command_mps2"] in (None, 0.)
                      for r in off["rows"]), "Zero intervention must reconstruct the reference")
        response = None if policy == "replay" else 11+delay
        pose = None if response is None else response+1
        check(on["summary"]["first_control_response_raw"] == response and
              on["summary"]["first_position_response_raw"] == pose, "Incorrect reaction order")
        check(all(x["ego_delta_map_m"] == y["ego_delta_map_m"] and x["ego_speed_mps"] == y["ego_speed_mps"]
                  for x, y in zip(off["rows"][:pose], on["rows"][:pose])), "Premature state change")
        gap_delta = on["summary"]["min_gap_m"] - off["summary"]["min_gap_m"]
        if group == "replay":
            replay_delta = gap_delta
        pairs[group] = dict(min_gap_change_m=gap_delta, difference_vs_replay_m=gap_delta-replay_delta)
    # Preserve the development observation that led to selecting the IDM parameter.
    pilot = {}
    for delay in (0, 3, 6):
        old = c.run(samples, delay=delay, brake=True, clearance=3.5)
        car = np.stack([s.ego for s in samples])
        car[:, :2] += np.array([r["ego_delta_map_m"][:2] for r in old])
        pilot[str(delay)] = float(np.nanmin(speed.projections(passive[:, 0], car)[0]))
    return dict(schema="scene065.ego.causal_check.v1", branches=result, paired_effects=pairs,
                development=dict(pilot_idm_standstill_m=3.5, pilot_brake_min_rear_m_by_delay=pilot,
                                 selected_idm_standstill_m=3.25, residual_standstill_m=3.5,
                                 stress_case="residual_brake", rear_coverage=[50, 198],
                                 reason="原停车净距 3.50 米时，三种延迟的后车间距均小于 2 米。主组调整至 3.25 米，保留残差组作为压力对照。"),
                all_passed=True, controlled_steps_per_branch=198-c.TAKEOVER, gpu_inference=False)


def encode(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=c.CHECKS)
    args = parser.parse_args()
    samples, passive = c.load()
    payload = c.build(samples, passive)
    audit = verify(samples, passive, payload)
    audit["plan_sha256"] = hashlib.sha256(encode(payload)).hexdigest()
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [("causal.json", payload), ("causal_check.json", audit)]:
        target = args.output / name
        if not args.check:
            target.write_bytes(encode(data))
        check(target.read_bytes() == encode(data), name+" differs from live recomputation")
    print(json.dumps(dict(passed=True, plan=audit["plan_sha256"], pairs=audit["paired_effects"])))


if __name__ == "__main__":
    main()
