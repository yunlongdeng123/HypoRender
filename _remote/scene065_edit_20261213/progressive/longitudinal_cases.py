"""CPU plans and geometry checks for the first six single edits in scene 065.

Run this file to build the review data. Run with --check to recompute without
writing. All offsets use the source frame and actor's horizontal forward axis.
The original moving-vehicle pulse in single/speed.py remains unchanged.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ego"))
import geometry as geo
import longitudinal as ego
from geometry import require

OUT = geo.CHECKS.parents[1] / "progressive/checks/longitudinal.json"
START, STOP = 130, 160
EGO_START, EGO_HOLD = 10, 80
SIZES = (("05", .5), ("10", 1.))


def _creep(scene, distance):
    """Move forward from rest and hold the extra distance for the remaining frames."""
    t, a9 = scene["t"], scene["a9"]
    # Check the measured rest state as well as the semantic speed label.
    # The source has sub-millimetre jitter and tiny negative signed speeds.
    anchor = a9[START, :2]
    rest = slice(START - 4, None)
    jitter = np.linalg.norm(a9[rest, :2] - anchor, axis=1).max()
    require(jitter < .001 and abs(scene["a9_v"][rest]).max() < .001,
            "a9 is moving in the requested stationary interval")
    require(np.isfinite(distance) and distance > 0., "Creep must advance")
    ds, dv, da = ego.speed.curve(t, START, STOP, distance)
    axis = geo.unit(a9[:, 2])
    delta = np.c_[ds[:, None] * axis, np.zeros(geo.N)]
    moved = a9.copy()
    moved[:, :2] += delta[:, :2]
    gap = ego.speed.projections(scene["boxes"], moved)[0]
    rear = ego.speed.projections(scene["a0"], scene["boxes"])[0]
    rate = (np.diff(moved[:, :2], axis=0) * axis[:-1]).sum(axis=1) / np.diff(t)
    require(rate[START:STOP].min() > 0 and abs(rate[STOP:]).max() < .001,
            "Creep reversed or failed to settle")
    rows = [dict(raw=i, time_s=t[i], timestamp_us=int(scene["stamp"][i]),
                 ego_longitudinal_delta_m=0., ego_delta_map_m=[0., 0., 0.],
                 a9_longitudinal_delta_m=ds[i], a9_delta_map_m=delta[i].tolist(),
                 a9_speed_mps=scene["a9_v"][i]+dv[i],
                 speed_command_delta_mps=dv[i], accel_command_delta_mps2=da[i],
                 gap_m=gap[i], rear_gap_m=rear[i] if np.isfinite(rear[i]) else None)
            for i in range(geo.N)]
    return dict(label=f"a9 缓起前行 {distance:g} 米后停车",
                control=dict(actor="a9", delta_m=distance, start_raw=START, end_raw=STOP),
                summary=dict(original_a9_rest_jitter_m=jitter,
                             min_moving_interval_speed_mps=rate[START:STOP].min(),
                             max_held_interval_abs_speed_mps=abs(rate[STOP:]).max()),
                rows=rows)


def _parking(scene, distance):
    label = "自车提前停车" if distance < 0 else "自车延后停车"
    case = ego.build(delta_m=distance, start_raw=EGO_START, peak_raw=EGO_HOLD,
                     return_raw=None, scene=scene, label=f"{label} {abs(distance):g} 米")
    case["control"].update(actor="ego", end_raw=EGO_HOLD)
    # The original swept bound concerns ego alone. The common audit checks
    # both ego and a9, so retain the two scopes under distinct names.
    for key in ("swept_pairs", "swept_lower_m"):
        case["summary"]["parking_" + key] = case["summary"].pop(key)
    return case


def _check_control(case):
    control, rows = case["control"], case["rows"]
    actor = control["actor"]
    require(actor in ("ego", "a9"), "Bad actor")
    start, end, d = (control[k] for k in ("start_raw", "end_raw", "delta_m"))
    require((start, end) == ((START, STOP) if actor == "a9" else (EGO_START, EGO_HOLD))
            and abs(d) in (0.5, 1.) and (actor == "ego" or d > 0), "Unscheduled intervention")
    def column(name):
        return np.array([r[name] for r in rows], dtype=float)
    other = "a9" if actor == "ego" else "ego"
    ds = column(actor+"_longitudinal_delta_m")
    times = column("time_s")
    duration = times[end] - times[start]
    require(not column(other+"_delta_map_m").any() and not column(other+"_longitudinal_delta_m").any()
            and not column(actor+"_delta_map_m")[:start+1].any(), "Unexpected intervention")
    # Verify the exported control with the quintic in Bernstein form.
    u = np.clip((times-times[start])/duration, 0., 1.)
    expect = d*(10*u**3*(1-u)**2 + 5*u**4*(1-u) + u**5)
    dv = column("speed_command_delta_mps")
    da = column("accel_command_delta_mps2")
    require(np.allclose(ds, expect, atol=1e-10, rtol=0.)
            and not ds[:start+1].any() and (ds[end:] == d).all()
            and (np.diff(ds[start:end+1])*np.sign(d) > 0).all()
            and not dv[[start, end]].any() and not da[[start, end]].any()
            and np.allclose(dv, 30*d*(u*(1-u))**2/duration, rtol=0., atol=1e-10)
            and np.allclose(da, 60*d*u*(1-u)*(1-2*u)/duration**2, rtol=0., atol=1e-10),
            "Invalid velocity or displacement")
    jerk = 60*abs(d)/duration**3
    require(jerk <= 3., "Control jerk exceeds the existing ego experiment envelope")
    return dict(final_delta_m=d, first_change_raw=start+1, hold_from_raw=end,
                peak_speed_change_mps=abs(dv).max(), peak_speed_raw=int(abs(dv).argmax()),
                max_sampled_abs_command_accel_mps2=abs(da).max(), max_control_jerk_mps3=jerk)


def _audit(case, src, base_px):
    motion = _check_control(case)
    rows = case["rows"]
    checks = geo.audit(src, rows, base_px)
    summary = checks["summary"]
    require(summary["clear"] and summary["two_m_longitudinal"]
            and summary["contact_frames"] == summary["uncertified_intervals"] == 0,
            "Failed clearance or swept check")
    a9 = src["boxes"][:, src["names"].index("a9")].copy()
    a20 = src["boxes"][:, src["names"].index("a20")]
    a9[:, :2] += np.array([r["a9_delta_map_m"] for r in rows])[:, :2]
    gap = geo.axis_test(a9, a20)[0]
    require(np.flatnonzero(~np.isfinite(gap)).tolist() == [0] and np.nanmin(gap) >= 2.,
            "Unexpected a20 coverage or a9 to a20 clearance")
    for i, (row, record) in enumerate(zip(rows, checks["rows"])):
        xyxy = record["a9_xyxy_px"]
        row.update(a9_to_a20_m=None if i == 0 else gap[i], a9_xyxy_px=xyxy,
                   a9_width_px=round(xyxy[2] - xyxy[0], 6),
                   ego_box=record["ego_box"], a9_box=record["a9_box"])
    case["summary"].update(summary)
    case["summary"].update(motion, min_a9_to_a20_m=np.nanmin(gap),
                           min_a9_to_a20_raw=int(np.nanargmin(gap)))


def _match(cases, suffix):
    """Compare only the held tail where both scalar edits have reached their targets."""
    a, b = "creep"+suffix, "stop_back"+suffix
    rows = [cases[name]["rows"][STOP:] for name in (a, b)]
    def difference(key):
        return max(abs(x[key]-y[key]) for x, y in zip(*rows))
    gap, width = difference("gap_m"), difference("a9_width_px")
    require(gap < .001 and width < .01, "Expected approximately matched final relative geometry")
    return dict(branches=[a, b], raw=[STOP, geo.N-1], count=len(rows[0]),
                max_abs_gap_difference_m=gap, max_abs_width_difference_px=width)


def build():
    src, scene = geo.source(), ego.read_scene()
    require(np.array_equal(src["stamps"], scene["stamp"]) and geo.MODEL == ego.speed.CHECKPOINT,
            "Source mismatch")
    base_px, _ = geo.project(src, src["boxes"][:, src["names"].index("a9")], np.zeros((geo.N, 3)))
    cases = {}
    for suffix, amount in SIZES:
        cases["creep"+suffix] = _creep(scene, amount)
        cases["stop_back"+suffix] = _parking(scene, -amount)
        cases["stop_forward"+suffix] = _parking(scene, amount)
    for case in cases.values():
        _audit(case, src, base_px)
    return dict(schema="scene065.progressive.longitudinal.v1", scene="waymo-val-065",
                checkpoint_sha256=geo.MODEL, tracks_sha256=geo.TRACK_SHA,
                views_sha256=geo.VIEWS_SHA, cameras=src["cameras"],
                input_sha256=geo.sha(Path(__file__).read_bytes()),
                axes="Horizontal map translation along the edited actor's same-frame heading",
                gaps="Follower-axis bumper gaps in metres. a0 starts at raw050 and a20 at raw001.",
                sweep=f"ego and a9 against observed boxes, {geo.BINS} subintervals, linear XY, shortest yaw",
                projection="Unclipped front 480x320 projected a9 box, before occlusion",
                reference_raw160=dict(a9_width_px=float(base_px[STOP, 2]-base_px[STOP, 0]),
                                      gap_m=float(geo.axis_test(scene["boxes"], scene["a9"])[0][STOP])),
                matched_pairs=[_match(cases, k) for k, d in SIZES], branches=cases)


def payload(plan):
    return (json.dumps(plan, allow_nan=False, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"))+"\n").encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true", help="Compare to saved receipt without writing")
    args = parser.parse_args()
    plan = build()
    raw = payload(plan)
    if not args.check:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(raw)
    require(raw == args.out.read_bytes(), "Saved audit differs from recomputation")
    print("SHA256", geo.sha(raw), len(raw), "bytes")
    for key, case in plan["branches"].items():
        s, row = case["summary"], case["rows"][STOP]
        print(key, "swept lower", round(s["swept_lower_m"], 4), "m, raw160 gap and width",
              round(row["gap_m"], 4), "m", row["a9_width_px"], "px")
