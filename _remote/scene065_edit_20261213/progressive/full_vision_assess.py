"""Independent post hoc R11 verification. The simulator and SSD never import this file."""
import argparse
import math
import statistics
import sys
from pathlib import Path
import numpy as np

from full_vision_loop import (Plans, CAM, STATE, HERE, sha, digest, read, f, cpu,
                              Follow, TAKEOVER, STAGES, MODEL_SHA)
from full_state_cases import footprints


def stats(x):
    if not x:
        return None
    return {k:round(float(v), 6) for k, v in zip(("min", "median", "p90", "max"),
                np.percentile(x, [0, 50, 90, 100]))}


def overlap(a, b):
    if not a or not b:
        return 0.
    w = max(0., min(a[2], b[2])-max(a[0], b[0]))
    h = max(0., min(a[3], b[3])-max(a[1], b[1]))
    return w*h / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)


def offsets(a, b):
    """Longitudinal face clearance signed along a, and four-axis SAT clearance."""
    dx, dy = b[..., 0]-a[..., 0], b[..., 1]-a[..., 1]
    turn = b[..., 2]-a[..., 2]
    C, S = abs(np.cos(turn)), abs(np.sin(turn))
    margins = []
    for x, y in ((a, b), (b, a)):
        c, s = np.cos(x[..., 2]), np.sin(x[..., 2])
        u, v = dx*c+dy*s, -dx*s+dy*c
        length = .5*(x[..., 3]+C*y[..., 3]+S*y[..., 4])
        width = .5*(x[..., 4]+C*y[..., 4]+S*y[..., 3])
        if not margins:
            longitudinal = u-length
        margins.extend([abs(u)-length, abs(v)-width])
    return longitudinal, np.maximum.reduce(margins)


def contact(history, actor):
    # Same preceding/following interval criterion as the original ego study.
    # Substep radius encloses translation, angular and size change of both boxes.
    names = sorted(set.union(*(set(row) for row in history))-{actor})
    boxes = np.array([[row.get(n, [np.nan]*5) for n in names] for row in history])
    hero = np.asarray([r[actor] for r in history])[:, None]
    _, sat = offsets(hero, boxes)
    hits = {names[j]: int(t) for j in range(len(names))
            if (t := first(sat[:,j] <= 0)) is not None}
    def movement(x):
        dx = np.diff(x, axis=0)
        dx[..., 2] = np.arctan2(np.sin(dx[..., 2]), np.cos(dx[..., 2]))
        r = .5*np.linalg.norm(x[..., 3:], axis=-1)
        return dx, np.maximum(r[:-1], r[1:])*abs(dx[..., 2])+.5*np.linalg.norm(dx[..., 3:], axis=-1)
    da, ra = movement(hero)
    db, rb = movement(boxes)
    valid = np.isfinite(db[...,0])
    bound = (np.linalg.norm(da[..., :2]-db[..., :2], axis=-1)+ra+rb)/20.
    worst = np.full(valid.shape, np.inf)
    for j in range(10):
        t = (j+.5)/10.
        _, d = offsets(hero[:-1]+t*da, boxes[:-1]+t*db)
        worst = np.minimum(worst, d-bound)
        for i,k in np.argwhere(d <= 0):
            name = names[k]
            hits[name] = min(hits.get(name, 1e9), float(i+t))
    assert np.isfinite(worst[valid]).all()
    return dict(affected_actor=actor, substep_contacts=hits, swept_bound_m=float(worst[valid].min()),
                comparable_intervals=int(valid.sum()), unresolved_or_contact_intervals=int((worst[valid]<=0).sum()),
                no_contact_certified=bool((worst[valid]>0).all() and not hits))


def first(mask):
    return next((i for i,v in enumerate(mask) if v), None)


def summarize_geometry(boxes):
    hero = np.array([r["ego"] for r in boxes])
    lead = np.array([r["a9"] for r in boxes])
    rear = np.array([r.get("a0", [np.nan]*5) for r in boxes])
    assert np.flatnonzero(np.isfinite(rear[:,0])).tolist() == list(range(50,len(boxes)))
    gaps = offsets(hero, lead)[0]
    back = offsets(rear, hero)[0]
    def report(series):
        if not np.isfinite(series).any():
            return None
        return dict(min_m=float(np.nanmin(series)), min_raw=int(np.nanargmin(series)), end_m=float(series[-1]))
    metrics = dict(front_a9=report(gaps), rear_a0=report(back),
        actor_checks=[contact(boxes, a) for a in ("ego","a9")])
    metrics["gap_screen_2m"] = bool(len(boxes) == 199 and gaps.min() >= 2 and np.nanmin(back) >= 2)
    return metrics, gaps, back


def replicate(p, branch, d, n, records):
    """Replay RGB associations and the actuator without using stored actions as controls."""
    trace, boxes, speed, command, shifted, gap_est = [], [], [], [], [], []
    controller = Follow()
    timing = p.s.stamps
    v = None
    u = x = 0.
    health = {}
    iou, measurements, unobserved, targets = [], [], [], []
    for i, row in enumerate(records):
        assert row["raw"] == i and row["delay"] == d
        if i:
            dt = (timing[i]-timing[i-1])/1.e6
            old, now = [np.asarray(p.s.base[j]["ego"]) for j in (i-1, i)]
            axis = math.atan2(old[1,0],old[0,0])
            ds = float((now[:2,3]-old[:2,3])@[math.cos(axis), math.sin(axis)])
            if i <= TAKEOVER:
                v = max(0., ds/dt)
            else:
                end = max(0., v+dt*u)
                duration = min(dt, -v/u) if u < 0 else dt
                x += .5*(v+end)*duration-ds
                v = end
            assert abs(v-row["speed_mps"]) < 1.e-10
        else:
            assert row["speed_mps"] is None
        assert abs(x-row["shift_m"]) < 1.e-10
        req = p.request("a9_slow" if branch == "brake" else "log", i)
        if row["shift_m"]:
            req["actors"]["ego"] = f.controlled(f.shifted(p.s.base[i]["ego"], forward=row["shift_m"]))
        tx = p.s.compile(req)
        state = tx.read()
        obs = row["observation"]
        assert tx.sha256 == obs["world"] and obs["raw"] == i and obs["timestamp_us"] == timing[i]
        assert len(obs["rgb"]) == 3 and len(set(obs["rgb"])) == 3
        assert set(obs["calibration"]) == set(CAM)
        for cam in CAM:
            view = obs["calibration"][cam]
            assert set(view) == {"K","T_map_camera","timestamp_s","exposure_offset_ms"}
            assert all(state["views"][cam][k] == val for k,val in view.items())
        boxes.append(footprints(state))
        rec = row["received"]
        assert (rec is None) == (i < d)
        target = None
        if rec is not None:
            j = rec["input_raw"]
            assert j == i-d and rec["rgb"] == records[j]["observation"]["rgb"]
            act = controller.act(rec["detections"])
            assert act == rec["policy"]
            target = act["target_mps"]
            health.setdefault(act["reason"], []).append(i)
            if act["detected_box"]:
                score = overlap(act["detected_box"], records[j]["observation"]["audit_only_a9_front_bbox"])
                iou.append(score)
                measurements.append([j, act["monocular_gap_m"]])
                if score < .18:
                    unobserved.append(j)
        if TAKEOVER <= i < 198:
            desired = float(np.clip(1.8*(target-v),-4.5,2.5))
            u = float(np.clip(desired, u-3.*dt, u+3.*dt))
            assert abs(row["command_mps2"]-u) < 1.e-10
        else:
            assert row["command_mps2"] is None
        speed.append(v)
        targets.append(target)
        command.append(row["command_mps2"])
        shifted.append(x)
        trace.append(digest(row["observation"]["rgb"]))
    metrics, gaps, back = summarize_geometry(boxes)
    err = [abs(gaps[t]-z) for t,z in measurements]
    decel = [None if i < 2 else (speed[i]-speed[i-1])*1.e6/(timing[i]-timing[i-1]) for i in range(n)]
    compressed = lambda values:[round(float(z),6) if z is not None and np.isfinite(z) else None for z in values]
    audit = dict(frames=n, unique_images=len({h for r in records for h in r["observation"]["rgb"]}),
        accepted_inputs=n-d, decisions_executed=min(198,n)-TAKEOVER, warmup_count=d,
        matched_observation_hashes=True, calibrated_times=n*3, inputs_exclusively_rgb=True,
        actuator_replayed=True, first_command_decel_raw=first(z is not None and z < -1.e-9 for z in command),
        first_post_control_decel_raw=first(i > TAKEOVER and z is not None and z < -1.e-9
                                           for i,z in enumerate(decel)),
        first_stop_raw=first(v is not None and v <= 1.e-8 for v in speed),
        detections=len(iou), misses={k:[int(i) for i in ids] for k,ids in health.items() if k!="follow"},
        posterior_a9_iou=stats(iou), posterior_low_iou_raw=unobserved,
        detected_median_filtered_gap_abs_error_m=stats(err), geometry=metrics,
        calibration_sha256=digest([r["observation"]["calibration"] for r in records]),
        exact_state_sha256=digest([r["observation"]["world"] for r in records]),
        trace_sha256=digest([digest(r) for r in records]),
        series=dict(input_raw=[i-d if i>=d else None for i in range(n)], triple_rgb_sha256=trace,
           target_mps=compressed(targets), command_mps2=compressed(command), speed_mps=compressed(speed),
           actual_acceleration_mps2=compressed(decel), displacement_m=compressed(shifted),
           front_gap_m=compressed(gaps), rear_gap_m=compressed(back)))
    return audit, dict(speed=speed, shift=shifted, command=command, target=targets, rgb=trace, decel=decel)


def controls(p):
    """IDM and replay are pre-existing physical controls, no sensor inference credited."""
    path = f.na.CHECKS/"causal.json"
    data = read(path)
    assert sha(path) == "a96039c051b5d9bd9e31442bfd4aa16a5f5dc258bd738836ecfccbbd3dad695c"
    output = {}
    for name in ("replay","instant","idm","delayed"):
        for condition in ("base","brake"):
            key = name+"_"+condition
            archive = data["branches"][key]
            d, rows = archive["delay_frames"], archive["rows"]
            assert rows == p.presets[key] and len(rows) == 199
            if name != "replay":
                assert [r["observed_raw"] for r in rows[10:]] == list(range(10-d,199-d))
                assert archive["summary"]["first_control_response_raw"] == (11+d if condition=="brake" else None)
            assert all(r["a9_delta_map_m"] == p.presets["a9_slow"][i]["a9_delta_map_m"]
                       if condition=="brake" else not any(r["a9_delta_map_m"]) for i,r in enumerate(rows))
            output[key] = dict(policy=archive["policy"], delay=d, summary=archive["summary"],
                               state_trace_sha256=digest(rows))
    return dict(path=str(path), sha256=sha(path), observations="archived physical inputs only",
        replay_delay_equivalence=[0,3,6], replay_has_no_observation=True, arms=output)


def pairs(base, brake, delay):
    def difference(k, threshold):
        return first(a is not None and b is not None and abs(a-b)>threshold
                     for a,b in zip(base[k],brake[k]))
    assert all(base[k][:11] == brake[k][:11] for k in base)
    image_change = first(a!=b for a,b in zip(base["rgb"], brake["rgb"]))
    assert image_change is not None and image_change >= 11
    for q in ("target","command","speed","shift"):
        effect = difference(q,1.e-9)
        assert effect is None or effect >= image_change+delay+int(q in ("speed","shift"))
    return dict(first_image_difference_raw=image_change, first_input_difference_raw=image_change+delay,
        first_target_speed_difference_raw=difference("target",1.e-9),
        first_command_difference_raw=difference("command",1.e-9),
        first_command_difference_over_005_raw=difference("command",.05),
        first_additional_deceleration_over_005_raw=first(a is not None and b < a-.05
            for a,b in zip(base["decel"], brake["decel"])),
        first_actual_acceleration_difference_raw=difference("decel",1.e-9),
        first_speed_difference_raw=difference("speed",1.e-9), first_10cm_raw=difference("shift",.1),
        end_offset_relative_to_unedited_m=brake["shift"][-1]-base["shift"][-1],
        same_prefix=True, no_pre_echo=True)


def evaluate(n, paired):
    p = Plans()
    doc = dict(schema="scene065.r11.cpu.triview.v1", checkpoint=f.MODEL, pin=p.s.pin, steps=n,
        paired=paired, branch_order=["brake","base"] if paired else ["brake"], cameras=CAM,
        remote=str(HERE), protected_input="Separate SSD process receives only past or current three RGB8 arrays",
        policy="SSDLite COCO, central multiscale width, last-three median, target speed and near-side buffer",
        actuation="Longitudinal speed servo on logged orientation and lateral route, takeover raw010",
        limits=dict(accel_mps2=[-4.5,2.5], jerk_mps3=3., max_speed_setpoint_mps=10.),
        contact="Planar OBB, endpoints and 10 substeps; continuous margin certified separately",
        nomenclature="raw indexes 10 Hz starting at 0; measured acceleration appears after command",
        sources={i.name:sha(i) for i in [Path(__file__), HERE/"full_vision_rgb.py", HERE/"full_vision_loop.py"]},
        frozen_controls=controls(p), streams={}, profile={}, paired_effects={}, gpu_calls=0,
        limitations=["Diagnostic controller with scene-specific image crops, no pretrained policy benchmark",
          "Raw camera rendering uses offline 35K assets; only feedback access is delayed",
          "Actual owner boxes and ground-truth distances used only for post hoc scoring",
          "a0 first labeled at raw050, other traffic from logs, no rear camera",
          "No ReCam or independent visual quality acceptance"])
    series = {}
    for branch in doc["branch_order"]:
        root = HERE/branch
        receipt = read(root/"binding.json")
        assert receipt["branch"] == branch and receipt["binding"] == cpu.binding()
        assert receipt["scene"] == p.s.identity and receipt["clock_us"] == p.s.stamps
        assert receipt["policy"]["weights"] == MODEL_SHA and receipt["policy"]["script"] == sha(HERE/"full_vision_rgb.py")
        assert receipt["source"] == sha(HERE/"full_vision_loop.py")
        assert receipt["observation_sha256"] == sha(STATE/"full_state_observation.py")
        assert receipt["cases_sha256"] == sha(STATE/"full_state_cases.py")
        checks = [read(root/f"stage{m:03}.json") for m in STAGES if m<=n]
        doc["profile"][branch] = dict(binding=receipt, stages=checks)
        for d in (0,3,6):
            key = f"{branch}_d{d}"
            records = [read(root/str(d)/f"raw{i:03}.json") for i in range(n)]
            for item in checks:
                assert item["binding"] == sha(root/"binding.json")
                assert item["branches"][str(d)]["trace"] == digest([digest(r) for r in records[:item["steps"]]])
            summary, series[key] = replicate(p, branch, d, n, records)
            doc["streams"][key] = summary
            print(key, summary["detections"], summary["geometry"], flush=True)
            if paired and branch == "base":
                doc["paired_effects"][str(d)] = pairs(series[key], series[f"brake_d{d}"], d)
    doc["verified"] = True
    doc["complete_pair"] = n==199 and paired
    output = HERE/f"assessment_{n:03}_{'paired' if paired else 'brake'}.json"
    cpu.put(output, doc)
    print(sha(output), output.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", choices=(17,199), type=int)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    evaluate(args.frames, args.paired)
