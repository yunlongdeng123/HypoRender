"""Bounded scene-065 campaign. No network requests or power actions.

The active a9 donor and the interrupted front stream retain their original
manual review contract. All workers use the existing exclusive device lease.
"""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
from tri_run import HERE, CAM, q, require, read, sha, save, MODEL, runtime, code
from tri_batch import existing, ORDER

LOG=HERE/"logs"
PARK="stop_back10"
DONOR="creep05"
DELETE="delete_a3"
FIRST=LOG/"diag_stop_back10_first_02.json"
REVIEW=LOG/"tri_stop_back10_first02_review.json"
POST=LOG/"diag_stop_back10_finish_02.json"
SCENES=("stop_back05","stop_forward05",PARK,"stop_forward10",DELETE,"right025","right05","left05")


def folder(case):
    require(case in ORDER,"Unknown scene")
    return HERE/"gpu_runs"/(case+("_full02" if case==PARK else "_full01"))


def wait_for(path,pidfile,seconds):
    deadline=time.monotonic()+seconds
    pid=int(pidfile.read_text())
    while not path.is_file():
        require(time.monotonic()<deadline and Path("/proc",str(pid)).exists(),"Missing upstream "+str(path))
        time.sleep(8)
    require(path.stat().st_size>0,"Empty upstream receipt")


def command(log,python,*args,cpu=False,result=None):
    env=q.env(python)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"]=""
    print("start",time.strftime("%F %T"),log.name,flush=True)
    with log.open("xb") as f:
        p=subprocess.run([python,"-Bu",*args],env=env,cwd=HERE,stdin=subprocess.DEVNULL,stderr=f,
                         stdout=f if result is None else subprocess.PIPE)
    require(p.returncode==0,"Failed stage "+str(log)+" "+log.read_text(errors="replace")[-700:])
    if result is not None:
        doc=json.loads(p.stdout)
        require(doc["count"]==199 and doc["offline_only"] and doc["audit_pass"]
                and doc["case"] in ORDER and doc["audit_sha256"]==sha(Path(args[2]))
                and result.name=="tri_observation_"+doc["case"]+".json","Readout failed")
        if result.exists():
            require(read(result)==doc,"Readout changed")
        else:
            save(result,doc)
    print("done",time.strftime("%F %T"),log.name,flush=True)


def finish(case,logs,use_existing=False):
    root=folder(case)
    target=root/"tri/audit.json"
    require(all(existing(root,case,c) for c in CAM),"Incomplete "+case)
    if not target.exists():
        require(not use_existing,"Await original audit")
        command(logs/(case+"_audit.log"),q.S1,"tri_audit.py",root,"--out",target,cpu=True)
    a=read(target)
    require(a["verified"] and a["accepted"] and a["sync_pass"] and a["cross_view_pass"]
        and a["case"]==case and a["checkpoint"]==MODEL and a["frames"]==199
        and a["streams"]=={c:sha(root/"tri"/c/"stream.json") for c in CAM},"Flagged audit "+case)
    out=LOG/("tri_observation_"+case+".json")
    command(logs/(case+"_read.log"),q.S1,"tri_observation.py",root,target,cpu=True,result=out)
    return dict(audit_sha256=sha(target),observations_sha256=sha(out))


def reuse(case,cam,logs):
    root=folder(case)
    if not existing(root,case,cam):
        command(logs/(case+"_"+cam+".log"),q.RECAM,"tri_reuse.py",root,cam,cpu=True)
    require(existing(root,case,cam) and read(root/"tri"/cam/"stream.json")["reuse"]["case"]==DONOR,
            "Invalid reuse")


def side(logs):
    pid=LOG/"tri_a9a_01.pid"
    donor=folder(DONOR)/"tri"
    for cam in ("front_left","front_right"):
        wait_for(donor/cam/"video.json",pid,8000)
        if cam=="front_left":
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                jobs=[pool.submit(reuse,c,cam,logs) for c in ("creep10",DELETE)]
                for j in jobs:
                    j.result()
        else:
            reuse("creep10",cam,logs)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        job=pool.submit(finish,"creep10",logs)
        wait_for(donor/"audit.json",pid,800)
        result={DONOR:finish(DONOR,logs,True),"creep10":job.result()}
    save(logs/"complete.json",result)


def approval():
    root=folder(PARK)
    data=read(FIRST)
    require(data["case"]==PARK and data["phase"]=="first" and data["camera"]=="front"
            and data["checkpoint"]==MODEL and data["root"]==str(root)
            and data["sheet"]["sha256"]==sha(FIRST.with_suffix(".jpg")),"Bad first window")
    return dict(reviewed=True,first=sha(root/"recam_first.json"),diagnostic=sha(FIRST),sheet=data["sheet"]["sha256"])


def park(logs):
    root=folder(PARK)
    require(read(REVIEW)==approval(),"Inspect the first formal parking window before finishing")
    if not (root/"recam_complete.json").exists():
        command(logs/"park10_finish.log",q.S1,"recam_stage.py","finish",root,"--reviewed")
    if not POST.exists():
        command(logs/"park10_diag.log",q.RECAM,"recam_diagnostics.py","finish",root,
                "--json",POST,"--sheet",POST.with_suffix(".jpg"),cpu=True)
    if not existing(root,PARK,"front"):
        command(logs/"park10_prior.log",q.RECAM,"tri_run.py","prior",root,"front",cpu=True)
    require(existing(root,PARK,"front"),"Parking front")


def qwen(logs):
    root=folder(DELETE)
    work=root/"tri_a3_01"
    for stage in ("prepare","smoke","verify-smoke","infer","compose","verify"):
        command(logs/("a3_"+stage+".log"),q.S1,"tri_a3.py",stage,root)
        if stage=="verify-smoke":
            gate=read(work/"gate.json")
            require(gate["verified"] and gate["seconds"]>=600 and gate["cold_matches"]==2
                    and gate["sampling_steps"]==240 and gate["checkpoint"]==MODEL,"Qwen gate")
    s=read(work/"summary.json")
    require(s["verified"] and s["paired_frames"]==199 and s["paired_sha256"]==sha(work/"paired.json")
        and all(s["streams"][cam]["predictions"]==n and
                s["streams"][cam]["complete_sha256"]==sha(root/"outputs"/DELETE/"qwen"/cam/"complete.json")
                for cam,n in (("front",116),("front_right",135))),"Incomplete Qwen")
    return sha(work/"summary.json")


def campaign(logs,scenes,after):
    dev=dict(hardware=q.device(),container=Path("/proc/1/stat").read_text().split()[21])
    impl=code()
    state=dict(pid=os.getpid(),identity=dev,cases=scenes,started=time.time(),keep_on=True,
               sampler=impl,completed_streams=[],accepted={},issues={},driver=sha(__file__))
    def update(status,**detail):
        state.update(state=status,current=detail,updated=time.time())
        save(logs/"status.json",state)
        print(status,detail,flush=True)
    if after:
        update("waiting_first")
        wait_for(FIRST,LOG/"park10_first02.pid",18000)
    checks={}
    def collect(wait=False):
        for case,future in list(checks.items()):
            if wait or future.done():
                try:
                    state["accepted"][case]=future.result()
                except Exception as e:
                    state["issues"][case]=str(e)
                del checks[case]
                update("audit_returned",case=case)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for case in scenes:
            collect()
            root=folder(case)
            require(read(root/"complete.json")["checkpoint"]==MODEL and dev==runtime() and impl==code(),
                    "Runtime or checkpoint changed")
            try:
                if case==PARK and not existing(root,case,"front"):
                    update("finish_park",case=case)
                    park(logs)
                if case==DELETE:
                    update("repair",case=case)
                    state["qwen"]=qwen(logs)
                for cam in ("front_left","front_right","front"):
                    if existing(root,case,cam):
                        state["completed_streams"].append([case,cam,"existing"])
                        continue
                    require(dev==runtime() and impl==code(),"Device changed")
                    require(not(case==DELETE and cam=="front_left"),"Missing equivalent left camera")
                    script="tri_run.py" if case==DELETE and cam=="front_right" else "tri_fast.py"
                    update("sampling",case=case,camera=cam,script=script)
                    command(logs/(case+"_"+cam+".log"),q.RECAM,script,"run",root,cam)
                    require(existing(root,case,cam),"Incomplete stream")
                    state["completed_streams"].append([case,cam,script])
                    update("stream_verified",case=case,camera=cam)
                checks[case]=pool.submit(finish,case,logs)
            except Exception as e:
                state["issues"][case]=str(e)
                update("case_failed",case=case,error=str(e)[-480:])
        collect(True)
    update("incomplete" if state["issues"] else "verified")
    require(not state["issues"],"Review status.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=("side","run","review","check"))
    p.add_argument("name")
    p.add_argument("cases",nargs="*")
    p.add_argument("--after-first",action="store_true")
    a=p.parse_args()
    if a.job=="review":
        record=approval()
        require(a.name==record["diagnostic"] and not REVIEW.exists(),"Expected the reviewed first-window digest")
        save(REVIEW,record)
        print(REVIEW,sha(REVIEW))
    else:
        require(re.fullmatch(r"[a-zA-Z0-9_]+",a.name) and all(c in ORDER for c in a.cases),"Invalid campaign")
        with (LOG/("tri_"+a.job+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            logs=LOG/a.name
            logs.mkdir(exist_ok=False)
            if a.job=="side":
                side(logs)
            elif a.job=="check":
                for k in a.cases:
                    print(k,finish(k,logs))
            else:
                require(set(a.cases)<=set(SCENES) and len(set(a.cases))==len(a.cases),"Unsupported scene")
                campaign(logs,a.cases or list(SCENES),a.after_first)
