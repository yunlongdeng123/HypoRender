"""Final same-scene R11 development trial. No selection by delay or image.

Run from full_vision01, after the margin35 report is sealed. Use drivingeditor
with CUDA_VISIBLE_DEVICES empty and a two-CPU affinity. The single run command
tests both endpoints first, then issues only the predeclared remaining trials
when both endpoints passed, followed by sensor fault checks.

    python -Bu full_vision_midpoint.py run
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import deque

import full_vision_margin as margin
import full_vision_rgb as rgb


HERE=Path(__file__).resolve().parent
OUT=HERE/"margin355"
BEFORE=HERE/"margin35/tri_full_vision_margin.json"
FIXED=3.55
ENDPOINTS=(("brake",0),("brake",6))
EXTRA=(("brake",3),("base",3),("base",0),("base",6))
ALL=ENDPOINTS+EXTRA
THIS=Path(__file__).resolve()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def identity():
    return dict(allowance_m=FIXED, source=sha(THIS),
                imports={p.name:sha(p) for p in [HERE/"full_vision_margin.py",HERE/"full_vision_margin_check.py",
                HERE/"full_vision_guard.py",HERE/"full_vision_fallback.py",HERE/"full_vision_rgb.py",
                HERE/"full_vision_loop.py",HERE/"full_vision_assess.py",HERE/"full_vision_guard_report.py"]})


def connect(delay):
    import full_vision_loop as loop
    c=loop.Client.__new__(loop.Client)
    c.delay, c.waiting, c.checker = delay, deque(), margin.Policy()
    c.child=subprocess.Popen([str(loop.VIS),"-Bu",str(THIS),"detector"],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=OUT)
    ready=json.loads(c.child.stdout.readline())
    assert ready["config"]==dict(allowance_m=FIXED, source=sha(THIS))
    c.meta=json.loads(c.child.stdout.readline())
    assert c.meta["script"]==sha(HERE/"full_vision_rgb.py") and c.meta["weights"]==rgb.MODEL_SHA
    return c


def configure():
    # Process-local parameters of the already validated rendering and policy
    # helpers. No parameter, trace or source in their original directories is written.
    margin.FIXED=FIXED
    margin.OUT=OUT
    margin.connect=connect


def plan():
    from full_vision_loop import read
    prior=read(BEFORE)
    assert prior["verified"] and prior["fixed_stop_m"]==3.5 and len(prior["streams"])==6
    assert prior["driver"]==sha(HERE/"full_vision_margin.py")
    assert prior["source"]==sha(HERE/"full_vision_margin_check.py")
    return dict(schema="scene065.r11.margin355.plan.v1", **identity(),
                old=margin.SEALED, margin35_sha256=sha(BEFORE),
                endpoints=[list(pair) for pair in ENDPOINTS], remainder=[list(pair) for pair in EXTRA],
                gate="Both brake endpoints require 199 states, continuous no contact and >=2m front and rear",
                fixed_for_all_arms=True, horizon=199, training=0,
                interpretation="Same-scene tuning using the midpoint of previously evaluated stopping allowances")


def guard():
    from full_vision_loop import read
    old=margin.verify_inputs()
    stored=read(OUT/"plan.json")
    assert stored==plan() and margin.FIXED==FIXED==3.55 and margin.OUT==OUT
    return old


def result_path(pair):
    return OUT/f"{pair[0]}_d{pair[1]}"


def gate():
    from full_vision_loop import read
    results={}
    for pair in ENDPOINTS:
        path=result_path(pair)
        score=read(path/"audit.json")
        geom=score["geometry"]
        assert score["frames"]==199 and score["actuator_replayed"] and score["matched_observation_hashes"]
        assert read(path/"binding.json")["fixed_stop_m"]==FIXED
        assert geom["gap_screen_2m"]==(min(geom[k]["min_m"] for k in ("front_a9","rear_a0"))>=2.)
        passed=geom["gap_screen_2m"] and all(r["no_contact_certified"] for r in geom["actor_checks"])
        results[path.name]=dict(passed=passed,geometry=geom,audit=sha(path/"audit.json"))
    return dict(endpoints=results, passed=all(v["passed"] for v in results.values()), plan=sha(OUT/"plan.json"))


def arm(condition,delay):
    from full_vision_loop import Plans, Observation, read, cpu
    pair=(condition,delay)
    prev=guard()
    assert pair in ALL
    if pair not in ENDPOINTS:
        proof=gate()
        assert proof==read(OUT/"gate.json") and proof["passed"]
    scene=Plans()
    root=result_path(pair)
    with Observation(scene.s) as sensor:
        score=margin.branch(scene,sensor,condition,delay,prev)
    cpu.put(root/"receipt.json",dict(identity=identity(), plan=sha(OUT/"plan.json"),
        binding=sha(root/"binding.json"), audit=sha(root/"audit.json"), triplets=score["frames"]))


def side(jobs):
    cpus=sorted(os.sched_getaffinity(0))
    assert len(cpus)==len(jobs)==2
    children=[subprocess.Popen(["taskset","-c",str(k),sys.executable,"-Bu",str(THIS),"arm",name,str(d)])
              for k,(name,d) in zip(cpus,jobs)]
    status=[job.wait() for job in children]
    assert status==[0,0], status


def audit(pair, scene, old, prior):
    from full_vision_loop import read, digest, cpu
    from full_vision_guard_report import tail
    from full_vision_report import safety
    from full_vision_fallback import Monotone
    directory=result_path(pair)
    name,d=pair
    key=directory.name
    bind=read(directory/"binding.json")
    a=read(directory/"audit.json")
    proof=read(directory/"receipt.json")
    assert proof==dict(identity=identity(), plan=sha(OUT/"plan.json"),
        binding=sha(directory/"binding.json"),audit=sha(directory/"audit.json"),triplets=199)
    assert bind["fixed_stop_m"]==FIXED and bind["includes_fallback"]
    assert bind["branch"]==name and bind["delay"]==d and bind["camera"]==cpu.binding()
    assert bind["scene"]==scene.s.identity and bind["signed"]==margin.SEALED
    assert all(sha(HERE/f)==v for f,v in bind["code"].items())
    assert a["binding"]==digest(bind) and a["matched_observation_hashes"] and a["actuator_replayed"]
    assert a["frames"]==199 and a["calibrated_times"]==597 and a["accepted_inputs"]==199-d
    assert a["decisions_executed"]==188 and a["warmup_count"]==d
    rows=[read(directory/f"raw{i:03}.json") for i in range(199)]
    assert a["trace_sha256"]==digest([digest(r) for r in rows])
    for n in (4,17,199):
        stage=read(directory/f"stage{n:03}.json")
        assert stage["binding"]==digest(bind) and stage["trace"]==digest(rows[:n])
    checker, baseline=margin.Policy(),Monotone()
    speeds, targets, commands, shifts, images, accel=[],[],[],[],[],[]
    changed=0
    for i,r in enumerate(rows):
        assert r["raw"]==i and r["delay"]==d
        images.append(digest(r["observation"]["rgb"]))
        packet=r["received"]
        assert (packet is None)==(i<d)
        target=None
        if packet:
            assert packet["input_raw"]==i-d and packet["rgb"]==rows[i-d]["observation"]["rgb"]
            result=checker.act(packet["detections"])
            ref=baseline.act(packet["detections"])
            assert result==packet["policy"]==dict(ref,target_mps=result["target_mps"])
            target=result["target_mps"]
            changed+=int(target!=ref["target_mps"])
        speeds.append(r["speed_mps"])
        targets.append(target)
        commands.append(r["command_mps2"])
        shifts.append(r["shift_m"])
        accel.append(None if i<2 else (speeds[i]-speeds[i-1])*1.e6/(scene.s.stamps[i]-scene.s.stamps[i-1]))
    assert images==a["series"]["triple_rgb_sha256"]
    a.update(safety=safety(a), receipts=dict(identity=proof,binding=bind),
        changed_targets_relative_360_same_detections=changed, same_prefix_through_raw=10,
        last_20_samples=dict(front_a9_m=tail(a["series"]["front_gap_m"]), rear_a0_m=tail(a["series"]["rear_gap_m"]),
                             ego_speed_mps=tail(speeds), position_m_relative_to_log=tail(shifts)))
    a["comparisons"]={}
    for tag, doc in (("350",prior),("360",old)):
        src=doc["streams"][key]
        assert images[:11]==src["series"]["triple_rgb_sha256"][:11]
        a["comparisons"][tag]=dict(
            front_min_delta_m=a["geometry"]["front_a9"]["min_m"]-src["geometry"]["front_a9"]["min_m"],
            rear_min_delta_m=a["geometry"]["rear_a0"]["min_m"]-src["geometry"]["rear_a0"]["min_m"],
            end_offset_delta_m=shifts[-1]-src["series"]["displacement_m"][-1],
            prior_2m_pass=src["geometry"]["gap_screen_2m"])
    return a,dict(speed=speeds,target=targets,command=commands,shift=shifts,rgb=images,decel=accel)


def report():
    from full_vision_loop import Plans, Observation, read, cpu
    from full_vision_assess import pairs
    import full_vision_margin_check as validation
    old=guard()
    prior=read(BEFORE)
    decision=gate()
    assert decision==read(OUT/"gate.json")
    p=Plans()
    streams, traces, effects, faults={},{},{},[]
    required=ALL if decision["passed"] else ENDPOINTS
    for pair in required:
        name=result_path(pair).name
        streams[name],traces[name]=audit(pair,p,old,prior)
    if decision["passed"]:
        for d in (0,3,6):
            effects[str(d)]=pairs(traces[f"base_d{d}"],traces[f"brake_d{d}"],d)
    else:
        assert all(not result_path(pair).exists() for pair in EXTRA)
    validation.OUT=OUT
    with Observation(p.s) as io:
        for d,end in ((0,54),(3,69),(6,84)):
            if ("brake",d) in required:
                faults.append(validation.cold(p,io,"brake",d,end))
    qualified=sum(r["geometry"]["gap_screen_2m"] for r in streams.values())
    no_hits=all(r["safety"]["certified"] for r in streams.values())
    result=dict(schema="scene065.r11.margin355.v1", plan=plan(), remote=str(OUT),
        pin=p.s.pin, checkpoint=old["checkpoint"], cameras=old["cameras"], fixed_stop_m=FIXED,
        fixed_side_extra_m=.40, fixed_time_buffer_s=1., includes_loss_guard=True, gate=decision,
        streams=streams, paired_effects=effects, fault=faults, verified=True,
        gap_pass_count=qualified, all_contact_free_certified=no_hits,
        all_six_pass=qualified==6 and no_hits, same_scene_development=True, independent_scene_evaluation=False,
        limitations=["Midpoint was selected from results on this same scene",
                     "Exposure-calibrated 35K native camera images only, no ReCam",
                     "Fault probes exercise action recovery, not collision outcomes during sensor loss"],
        accounting=dict(rendered_triples=199*len(streams), received_triples=sum(r["accepted_inputs"] for r in streams.values()),
            applied_commands=188*len(streams), extra_cold_triples=6*len(faults), extra_black_triples=3*len(faults)),
        gpu_calls=0, recam=False)
    guard()
    dest=OUT/"tri_full_vision_midpoint.json"
    cpu.put(dest,result)
    print(sha(dest),dest.stat().st_size,len(streams),qualified,no_hits,flush=True)


def run():
    from full_vision_loop import cpu
    margin.verify_inputs()
    spec=plan()
    OUT.mkdir(exist_ok=False)
    cpu.put(OUT/"plan.json",spec)
    side(ENDPOINTS)
    proof=gate()
    cpu.put(OUT/"gate.json",proof)
    print("endpoint check",proof,flush=True)
    if proof["passed"]:
        side(EXTRA[:2])
        side(EXTRA[2:])
    report()


if __name__=="__main__":
    configure()
    if sys.argv[1:]==["detector"]:
        rgb.reply(config=dict(allowance_m=FIXED,source=sha(THIS)))
        rgb.Follow=margin.Policy
        rgb.server()
    elif sys.argv[1:]==["run"]:run()
    elif sys.argv[1:]==["report"]:report()
    elif len(sys.argv)==4 and sys.argv[1]=="arm":arm(sys.argv[2],int(sys.argv[3]))
    else:raise SystemExit("expected run or report")
