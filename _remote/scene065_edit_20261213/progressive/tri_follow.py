"""Run the independent CPU overlap correction and verify actual downstream reads.

Only process complete, synchronized ReCam sequences. Never change their receipts.
"""
import argparse
import fcntl
import os
import re
import time

from tri_series import LOG, folder, ORDER, command, require, read, save, sha, q
from tri_run import HERE
from tri_register import profile


def post(case,logs,*,root=None):
    root=folder(case) if root is None else root
    tri=root/"tri"
    first=tri/"audit.json"
    raw=read(first)
    require(raw["case"]==case and (raw["sync_pass"] or profile(raw)) and raw["verified"],"Invalid timestamps")
    if raw["accepted"]:
        # Raw readout is owned by the original controller.
        return dict(version="raw",audit_sha256=sha(first))
    base=tri/"align04"
    path=base/"audit.json"
    if not path.exists():
        command(logs/(case+"_correct.log"),q.S1,"tri_post.py",root,cpu=True)
    result=read(path)
    require(result["raw_audit_sha256"]==sha(first) and result["verified"] and result["accepted"]
            and result["case"]==case and result["limits"]==raw["limits"] and result["sync_pass"]
            and result["cross_view_pass"],"Failed correction")
    check=base/"readout.json"
    temp=logs/("tri_observation_"+case+".json")
    command(logs/(case+"_read.log"),q.S1,"tri_aligned_observation.py",root,path,cpu=True,result=temp)
    if check.exists():
        require(read(check)==read(temp),"Readout mismatch")
    else:
        save(check,read(temp))
    return dict(version="align04",audit_sha256=sha(path),raw_audit_sha256=sha(first),
                observation_sha256=sha(check))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("cases",nargs="+",choices=ORDER)
    p.add_argument("--watch")
    args=p.parse_args()
    require(all(not k or re.fullmatch(r"[a-zA-Z0-9_]+",k) for k in [args.name,args.watch]),"Bad job")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    with (LOG/"tri_follow.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logs=LOG/args.name
        logs.mkdir(exist_ok=False)
        status=dict(pid=os.getpid(),pending=args.cases,done={},issues={},gpu=False,started=time.time(),
                    controller=sha(__file__),driver=sha(HERE/"tri_post.py"),algorithm=sha(HERE/"tri_align.py"))
        def update():
            save(logs/"status.json",status)
        update()
        while status["pending"]:
            waiting=[]
            active=False
            if args.watch:
                state=read(LOG/args.watch/"status.json")
                active=os.path.exists("/proc/"+str(state["pid"])) and state["state"] not in ("verified","incomplete")
            for case in status["pending"]:
                if not (folder(case)/"tri/audit.json").is_file():
                    waiting.append(case)
                    continue
                try:
                    status["done"][case]=post(case,logs)
                except Exception as e:
                    status["issues"][case]=str(e)
                    print(case,str(e)[-500:],flush=True)
                update()
            status["pending"]=waiting
            update()
            if not waiting or not active:
                break
            time.sleep(30)
        status["finished"]=time.time()
        update()
        require(not (status["pending"] or status["issues"]),"Review pending or flagged cases")
