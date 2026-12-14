"""Serialize an optional GPU engine test between a3's original smoke and formal stage.

Only the specified waiting Python coordinator is paused. Its sampler is left
alone. The coordinator revalidates the predictions and finishes the same queue.
"""
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import time
from a3_reference import gpu_queue as q,save
from tri_a3_audit import require,read,sha
from tri_speed_plan import HERE,selection


def process(pid):
    root=Path("/proc",str(pid))
    return (root/"stat").read_text().split(),(root/"cmdline").read_bytes().split(b"\0")


def handoff(name, pid, work):
    log=HERE/"logs"/name
    note=read(log/"status.json")
    stat,args=process(pid)
    require(note["pid"]==pid and note["state"]=="repair" and note["current"]=={"case":"delete_a3"}
            and note["identity"]["container"]==process(1)[0][21] and note["identity"]["hardware"]==q.device()
            and [b"tri_series.py",b"run",name.encode()]==args[2:5]
            and stat[2]!="T" and Path("/proc",str(pid),"cwd").resolve()==HERE,"Wrong queue")
    path=work/"text_benchmark"
    path.mkdir(exist_ok=False)
    entry=HERE/"tri_text_gate.py"
    require(selection(work),"Missing test configuration")
    start=time.time()
    save(path/"request.json",dict(pid=pid,controller_start=stat[21],queue=name,
                                  created=start,source=sha(__file__)))
    def live():
        fields,cmd=process(pid)
        require(fields[21]==stat[21] and cmd==args and not (log/"a3_infer.log").exists(),"Missed handoff")
        return fields
    for _ in range(1800):
        live()
        if (log/"a3_verify-smoke.log").exists():
            children=Path("/proc",str(pid),"task",str(pid),"children").read_text().split()
            target=[int(c) for c in children if b"verify-smoke" in process(int(c))[1]
                    and b"tri_a3.py" in process(int(c))[1] and os.fsencode(work.parent) in process(int(c))[1]]
            if len(target)==1:
                child=target[0]
                break
        time.sleep(1)
    else:
        raise TimeoutError("Original queue kept running")
    print("At verification boundary",child,flush=True)
    rc=None
    try:
        live()
        os.kill(pid,signal.SIGSTOP)
        time.sleep(.5)
        require(live()[2]=="T","Coordinator not paused")
        for _ in range(600):
            fields,_=process(child)
            require(fields[3]==str(pid),"Verification parent changed")
            if fields[2]=="Z":
                require(fields[51]=="0","Original smoke verification failed")
                break
            time.sleep(1)
        else:
            raise TimeoutError("Verification timed out")
        gate=read(work/"gate.json")
        require(gate["verified"] and gate["cold_matches"]==2 and gate["seconds"]>=600,"Missing validated baseline")
        for _ in range(360):
            if (path/"approved.json").exists():
                break
            time.sleep(1)
        require(sha(entry)==read(path/"approved.json")["entry"],"Missing engineering gate")
        print("Launching independent engineering gate",time.strftime("%F %T"),flush=True)
        rc=subprocess.call([q.S1,"-Bu",entry,work],env=q.env(q.S1),cwd=HERE,
                           stdin=subprocess.DEVNULL)
    finally:
        fields,cmd=process(pid)
        if fields[21]==stat[21] and cmd==args:
            os.kill(pid,signal.SIGCONT)
        save(path/"returned.json",dict(rc=rc,elapsed=time.time()-start,coordinator=pid))
        print("Coordinator resumed",pid,rc,time.strftime("%F %T"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("pid",type=int)
    args=parser.parse_args()
    handoff("tri_matrix01",args.pid,HERE/"gpu_runs/delete_a3_full01/tri_a3_01")
