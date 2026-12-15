"""Complete the second right-camera run behind the live three-camera matrix."""
from pathlib import Path
import argparse
import os
import time

from tri_series import folder, LOG, command, q, read, save, sha, require
from tri_release import release_root, check
from tri_follow import post
from tri_batch import existing
from tri_run import HERE, CAM, MODEL

CASE="delete_a3"


def execute(name,watch):
    logs=LOG/name
    logs.mkdir(exist_ok=False)
    root=release_root(CASE)
    marker=root/"tri_a3_02/summary.json"
    binding=sha(marker)
    require(read(marker)["verified"] and read(marker)["checkpoint"]==MODEL and
            all(existing(root,CASE,c) for c in ("front","front_left")),"Missing paired inputs")
    def state(stage,**extra):
        save(logs/"status.json",dict(pid=os.getpid(),stage=stage,case=CASE,
             summary_sha256=binding,root=str(root),time=time.time(),keep_on=True,**extra))
        print(time.strftime("%F %T"),stage,flush=True)
    try:
        if watch:
            matrix=LOG/watch/"status.json"
            pid=read(matrix)["pid"]
            state("waiting",controller=pid)
            while Path("/proc",str(pid)).exists():
                snap=read(matrix)
                require(snap["pid"]==pid,"Changed controller")
                if existing(folder("left05"),"left05","front"):
                    break
                if "finished" in snap:
                    break
                time.sleep(20)
        require(sha(marker)==binding,"Revised source")
        if not existing(root,CASE,"front_right"):
            state("sampling")
            command(logs/"sampler.log",q.RECAM,"tri_fast.py","run",root,"front_right")
        require(all(existing(root,CASE,c) for c in CAM),"Missing ReCam stream")
        state("audit")
        target=root/"tri/audit.json"
        if not target.exists():
            try:
                command(logs/"audit.log",q.S1,"tri_audit.py",root,"--out",target,cpu=True)
            except Exception:
                if not target.is_file() or not read(target)["verified"] or read(target)["accepted"]:
                    raise
        if read(target)["accepted"]:
            command(logs/"read.log",q.S1,"tri_observation.py",root,target,cpu=True,
                    result=LOG/("tri_observation_"+CASE+".json"))
        else:
            state("post")
            post(CASE,logs,root=root)
        state("verified",result=check(CASE))
    except Exception as exc:
        state("failed",error=str(exc)[-800:])
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--watch")
    a=p.parse_args()
    require(all(not s or s.isidentifier() for s in (a.name,a.watch)),"Job name")
    execute(a.name,a.watch)
