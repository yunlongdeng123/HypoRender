"""Review the one-variable R11 3.50 m candidate.

In full_vision01, under drivingeditor with CPU threads=1 and no CUDA:
    python -Bu full_vision_margin.py pilot
    python -Bu full_vision_margin_check.py remaining   # only when pilot passed
    python -Bu full_vision_margin_check.py report
The two-worker path is an alternative to full_vision_margin.py rest.
"""
from pathlib import Path
import os
import json
import sys
import subprocess
import numpy as np

import full_vision_margin as m
from full_vision_loop import Plans, Observation, cpu, digest, read, sha, camera, world
from full_vision_report import safety
from full_vision_guard_report import tail
from full_vision_assess import pairs
from full_vision_guard import TimeBuffer
from full_vision_fallback import Monotone

HERE, OUT = m.HERE, m.OUT


def gate():
    prior=m.verify_inputs()
    proof=read(OUT/"pilot.json")
    assert proof["source"]==sha(m.__file__) and proof["fixed_stop_m"]==m.FIXED
    assert proof["audit"]==sha(OUT/"brake_d0/audit.json")
    geometry=read(OUT/"brake_d0/audit.json")["geometry"]
    assert proof["geometry"]==geometry
    assert proof["passed"]==(geometry["gap_screen_2m"] and all(c["no_contact_certified"] for c in geometry["actor_checks"]))
    return prior, proof["passed"]


def extra(delay):
    old,passed=gate()
    assert passed and delay in (0,3,6)
    p=Plans()
    with Observation(p.s) as io:
        for condition in (("base",) if delay==0 else ("brake","base")):
            m.branch(p,io,condition,delay,old)


def remaining():
    assert gate()[1]
    cpus=sorted(os.sched_getaffinity(0))
    assert len(cpus)==2
    jobs=[]
    for d,k in zip((3,6),cpus):
        jobs.append(subprocess.Popen(["taskset","-c",str(k),sys.executable,"-Bu",
                                      str(Path(__file__).resolve()),"extra",str(d)]))
    codes=[job.wait() for job in jobs]
    assert codes==[0,0]
    extra(0)


def check_records(p, condition, d, prior):
    name=f"{condition}_d{d}"
    root=OUT/name
    bind=read(root/"binding.json")
    assert bind["branch"]==condition and bind["delay"]==d and bind["fixed_stop_m"]==3.5
    assert bind["scene"]==p.s.identity and bind["camera"]==cpu.binding() and bind["signed"]==m.SEALED
    assert all(sha(HERE/q)==h for q,h in bind["code"].items())
    old=prior["streams"][name]
    rows=[read(root/f"raw{i:03}.json") for i in range(199)]
    for n in (4,17,199):
        st=read(root/f"stage{n:03}.json")
        assert st["binding"]==digest(bind) and digest(rows[:n])==st["trace"]
        assert st["rendered_triples"]==n and st["delivered"]==max(0,n-d)
    result=read(root/"audit.json")
    assert result["binding"]==digest(bind) and result["trace_sha256"]==digest(list(map(digest,rows)))
    assert result["accepted_inputs"]==199-d and result["decisions_executed"]==188
    assert result["matched_observation_hashes"] and result["actuator_replayed"] and result["calibrated_times"]==597
    check, baseline = m.Policy(), Monotone()
    v,targets,x,commands,rgb,accel = [],[],[],[],[],[]
    nominal_changes=0
    for i,row in enumerate(rows):
        assert row["raw"]==i and row["delay"]==d
        h=digest(row["observation"]["rgb"])
        rgb.append(h)
        if i<=10:
            assert old["series"]["triple_rgb_sha256"][i]==h
        frame=row["received"]
        assert (frame is None)==(i<d)
        target=None
        if frame:
            assert frame["input_raw"]==i-d and frame["rgb"]==rows[i-d]["observation"]["rgb"]
            a=check.act(frame["detections"])
            b=baseline.act(frame["detections"])
            assert a==frame["policy"] and a==dict(b,target_mps=a["target_mps"])
            nominal_changes += int(a["target_mps"]!=b["target_mps"])
            target=a["target_mps"]
        v.append(row["speed_mps"])
        x.append(row["shift_m"])
        commands.append(row["command_mps2"])
        targets.append(target)
        accel.append(None if i<2 else (v[i]-v[i-1])*1.e6/(p.s.stamps[i]-p.s.stamps[i-1]))
    assert result["series"]["triple_rgb_sha256"]==rgb
    result["initial_images_unchanged_through_raw"]=10
    result["receipts"]=dict(binding=bind, score_sha256=sha(root/"audit.json"))
    result["safety"]=safety(result)
    result["last_20_samples"]=dict(front_a9_m=tail(result["series"]["front_gap_m"]),
        rear_a0_m=tail(result["series"]["rear_gap_m"]), ego_speed_mps=tail(v), position_m_relative_to_log=tail(x))
    result["changed_targets_on_same_detections"]=nominal_changes
    result["difference_from_360"]=dict(
        front_min_m=result["geometry"]["front_a9"]["min_m"]-old["geometry"]["front_a9"]["min_m"],
        rear_min_m=result["geometry"]["rear_a0"]["min_m"]-old["geometry"]["rear_a0"]["min_m"],
        final_offset_m=x[-1]-old["series"]["displacement_m"][-1],
        old_2m_pass=old["geometry"]["gap_screen_2m"])
    return result,dict(speed=v,target=targets,shift=x,command=commands,rgb=rgb,decel=accel)


def cold(p,io,condition,d,end):
    """Cold replay three real frames, three black triples, three clean successor frames."""
    folder=OUT/f"{condition}_d{d}"
    client=m.connect(0)
    state=m.Policy()
    def send(j):
        row=read(folder/f"raw{j:03}.json")
        tx=world(p,condition,j,row["shift_m"])
        body,obs=camera(io,tx)
        assert obs==row["observation"]
        orig=read(folder/f"raw{j+d:03}.json")["received"]
        out=client.push(j,body,obs["rgb"])
        assert out["rgb"]==orig["rgb"] and out["detections"]==orig["detections"]
        policy=out["policy"]
        assert policy==state.act(out["detections"])
        if j>=end:
            assert policy==orig["policy"] and policy["reason"]=="follow"
        return policy["target_mps"]
    try:
        before=[send(j) for j in range(end-2,end+1)]
        lost=[]
        blank=bytes(320*480*3)
        for k in range(3):
            out=client.push(k,blank*3,[digest(blank)]*3)
            a=out["policy"]
            assert not out["detections"] and state.lost()==a
            assert a["reason"]==("short_memory" if k<2 else "degraded_stop")
            lost.append(a["target_mps"])
        assert before[-1]>=lost[0]>=lost[1]>=lost[2]==0.
        after=[send(j) for j in range(end+1,end+4)]
        return dict(condition=condition,delay=d,last_valid_raw=end, before_mps=before, lost_mps=lost,
                    after_mps=after, image_and_detection_hashes_exact=True, restored_actions_exact=3,
                    timeout_equal=True, physical_state_advanced_during_loss=False)
    finally:
        client.close()


def report():
    old,passed=gate()
    p=Plans()
    data=dict(schema="scene065.vision.margin35.v1", fixed_stop_m=m.FIXED, fixed_side_extra_m=.4,
              fixed_time_buffer_s=1., includes_loss_guard=True, only_speed_law_parameter_delta_m=-.10,
              pin=p.s.pin, checkpoint=old["checkpoint"], cameras=old["cameras"],
              branch_pilot_pass=passed, prior_sha256=m.SEALED, remote=str(OUT), gpu_calls=0, recam=False,
              pilot_sha256=sha(OUT/"pilot.json"), source=sha(__file__), driver=sha(m.__file__),
              streams={}, paired_effects={}, fault=[],
              limitations=["Development-only CPU policy with scene-specific image crops",
                           "No change to old published trajectories or the 2 m screening rule",
                           "Dropped-frame readback tests setpoints, not physical safety under loss"])
    curves={}
    for condition,d in (m.ARMS if passed else m.ARMS[:1]):
        name=f"{condition}_d{d}"
        row,curves[name]=check_records(p,condition,d,old)
        data["streams"][name]=row
    if passed:
        for d in (0,3,6):
            data["paired_effects"][str(d)]=pairs(curves[f"base_d{d}"],curves[f"brake_d{d}"],d)
    with Observation(p.s) as io:
        for d,end in ((0,54),(3,69),(6,84)):
            if passed or d==0:
                data["fault"].append(cold(p,io,"brake",d,end))
    data["all_contact_free_certified"]=all(t["safety"]["certified"] for t in data["streams"].values())
    data["gap_pass_count"]=sum(t["geometry"]["gap_screen_2m"] for t in data["streams"].values())
    data["all_six_pass"]=passed and data["gap_pass_count"]==6 and data["all_contact_free_certified"]
    data["accounting"]=dict(rendered_triples=len(curves)*199,
        received_triples=sum(r["accepted_inputs"] for r in data["streams"].values()),
        applied_commands=sum(r["decisions_executed"] for r in data["streams"].values()),
        extra_cold_triples=6*len(data["fault"]), extra_black_triples=3*len(data["fault"]))
    data["verified"]=True
    m.verify_inputs()
    path=OUT/"tri_full_vision_margin.json"
    cpu.put(path,data)
    print(sha(path),path.stat().st_size,data["accounting"],data["gap_pass_count"],flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["remaining"]:remaining()
    elif sys.argv[1:]==["report"]:report()
    elif len(sys.argv)==3 and sys.argv[1]=="extra":extra(int(sys.argv[2]))
    else:raise SystemExit("expected remaining or report")
