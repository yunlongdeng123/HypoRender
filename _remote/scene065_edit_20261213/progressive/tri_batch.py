"""Bounded offline queue for scene-065. Final review is separate from inference."""
import argparse
import fcntl
import os
import re
import subprocess
import time
from pathlib import Path
from tri_run import HERE, q, CAM, MODEL, CASES, require, sha, read, save, code, runtime, method

ORDER=("creep05","creep10","stop_back05","stop_forward05","stop_back10","stop_forward10",
       "right025","right05","left05","delete_a3")


def existing(root,case,cam):
    path=root/"tri"/cam
    if not (path/"video.json").is_file():
        return False
    s,v=[read(path/f) for f in ("stream.json","video.json")]
    require(s["case"]==case==v["case"] and s["camera"]==cam==v["camera"] and s["verified"] and
            s["checkpoint"]==MODEL and s["method"]==method(case,cam) and
            s["frames"]==v["frames"]==199 and s["capture_sha256"]==sha(root/"complete.json") and
            s["joined_sha256"]==sha(root/"outputs"/case/(cam+".json")) and
            v["file"]==f"{case}_{cam}_recam.mp4" and v["stream_sha256"]==sha(path/"stream.json")
            and sha(path/"media"/v["file"])==v["sha256"],"Invalid published stream")
    return True


def execute(name,cases):
    require(set(ORDER)==set(CASES) and len(set(cases))==len(cases) and re.fullmatch("[A-Za-z0-9_]+",name),"Queue")
    logs=HERE/"logs"/name
    logs.mkdir(exist_ok=False)
    status=logs/"status.json"
    pin=runtime()
    record=dict(identity=pin,code=code(),script=sha(__file__),cases=cases,started=time.time(),pid=os.getpid(),
                keep_on=True,completed_streams=[],failed=[],cpu_audits={},all_cameras=list(CAM))
    env=q.env(q.RECAM)
    pending=[]
    def update(state,**details):
        record.update(state=state,updated=time.time(),current=details)
        save(status,record)
        print(state,details,flush=True)
    try:
        for case in cases:
            root=HERE/"gpu_runs"/(case+("_full02" if case=="stop_back10" else "_full01"))
            require(root.is_dir() and read(root/"complete.json")["checkpoint"]==MODEL,"Missing capture")
            for cam in ("front_left","front_right","front"):
                if existing(root,case,cam):
                    record["completed_streams"].append([case,cam,"existing"])
                    continue
                require(pin==runtime() and record["code"]==code(),"Hardware, availability or code changed")
                out=root/"tri"/cam
                if method(case,cam)=="qwen":
                    require(all((root/"outputs"/case/"qwen"/c/"complete.json").is_file()
                            for c in ("front","front_right")),"Both Qwen cameras must be verified")
                if cam=="front" and case!="delete_a3" and (root/"recam_binding.json").exists():
                    require((root/"recam_complete.json").is_file(),"Finish the original gated front stream first")
                    action="prior"
                else:
                    action="run"
                log=logs/(case+"_"+cam+".log")
                args=[q.RECAM,"-Bu",HERE/"tri_run.py",action,root,cam]
                with log.open("xb") as stream:
                    proc=subprocess.Popen(args,cwd=HERE,env=env,stdin=subprocess.DEVNULL,
                                          stdout=stream,stderr=subprocess.STDOUT)
                    update("sampling",case=case,camera=cam,action=action,pid=proc.pid,log=str(log))
                    rc=proc.wait()
                if rc:
                    record["failed"].append([case,cam,str(log),rc])
                    raise RuntimeError(log.read_text(errors="replace")[-1500:])
                require(existing(root,case,cam),"Missing review")
                record["completed_streams"].append([case,cam,action])
                update("stream_verified",case=case,camera=cam)
            target=root/"tri/audit.json"
            auditor=HERE/"tri_audit.py"
            if auditor.is_file() and not target.exists():
                with (logs/(case+"_audit.log")).open("xb") as file:
                    p=subprocess.Popen([q.S1,"-Bu",auditor,root,"--out",target],
                            cwd=HERE,env=dict(q.env(q.S1),CUDA_VISIBLE_DEVICES=""),stdin=subprocess.DEVNULL,
                            stdout=file,stderr=subprocess.STDOUT)
                record["cpu_audits"][case]=dict(pid=p.pid,script=sha(auditor))
                pending.append((case,target,p))
        for case,target,p in pending:
            rc=p.wait()
            row=record["cpu_audits"][case]
            row.update(exit_code=rc)
            if rc==0 and target.is_file():
                audit=read(target)
                row.update(sha256=sha(target),sync_pass=audit["sync_pass"],cross_view_pass=audit["cross_view_pass"])
        update("inference_finished")
    except BaseException as ex:
        update("halted",error=str(ex)[-1200:])
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("cases",nargs="+",choices=ORDER)
    a=parser.parse_args()
    with (HERE/"logs/tri_batch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(a.name,a.cases)
