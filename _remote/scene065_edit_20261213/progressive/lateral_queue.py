"""Priority queue for real-camera appearance conditioning, leaving existing captures intact."""
import argparse
import os
import signal
import time
import subprocess
import sys
from pathlib import Path
from contextlib import contextmanager
import lateral_sample as worker
from tri_run import (q, HERE, CAM, read, sha, MODEL, LEASE, require, immutable, save, runtime)
from tri_series import folder, LOG
from tri_batch import existing


def info(pid):
    p=Path("/proc",str(pid))
    try:
        return ((p/"stat").read_text().split()[21],(p/"cmdline").read_bytes())
    except (FileNotFoundError,ProcessLookupError):
        return None


def audit_prior(case,logs):
    root=folder(case)
    target=root/"tri/audit.json"
    require(all(existing(root,case,c) for c in CAM),"Incomplete prior case")
    if not target.is_file():
        env=q.env(q.S1)
        env["CUDA_VISIBLE_DEVICES"]=""
        with (logs/"prior_audit.log").open("xb") as f:
            return subprocess.Popen([q.S1,"-Bu","tri_audit.py",root,"--out",target],cwd=HERE,env=env,
                        stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    return None


@contextmanager
def priority(args,logs):
    if not args.after:
        yield
        return
    case=args.after
    state=LOG/"tri_matrix01/status.json"
    controller=read(state)
    pid=controller["pid"]
    identity=info(pid)
    parent=Path("/proc",str(pid))
    tgt=folder(case)/"tri/front"
    def check():
        now=read(state)
        require(identity and b"tri_series.py" in identity[1] and b"tri_matrix01" in identity[1] and
            info(pid)==identity and now["state"]=="sampling" and now["pid"]==pid and
            now["current"]["case"]==case and now["current"]["camera"]=="front",
            "Unexpected queue boundary")
    check()
    children=(parent/"task"/str(pid)/"children").read_text().split()
    child,=[int(i) for i in children if info(i) and b"tri_fast.py" in info(i)[1] and
            str(folder(case)).encode() in info(i)[1]]
    child_id=info(child)
    check()
    prior=None
    lease_log=logs/"resume.json"
    save(lease_log,dict(pid=pid,identity=identity[0],worker=child,previous=case,resumed=False))
    try:
        # Stop only the waiting scheduler. The entire current stream finishes normally.
        os.kill(pid,signal.SIGSTOP)
        deadline=time.monotonic()+3800
        while not (tgt/"video.json").is_file():
            require(info(child)==child_id and time.monotonic()<deadline,"Prior sampler exited or timed out")
            time.sleep(3)
        check()
        prior=audit_prior(case,logs)
        yield
    finally:
        try:
            if prior is not None and prior.poll() is None:
                prior.wait(timeout=520)
        finally:
            if info(pid)==identity:
                os.kill(pid,signal.SIGCONT)
                save(lease_log,dict(pid=pid,identity=identity[0],worker=child,previous=case,
                        audit_exit=None if prior is None else prior.returncode,resumed=True,time=time.time()))


def execute(args):
    logs=LOG/args.name
    logs.mkdir(exist_ok=False)
    top=HERE/args.root
    def state(stage,**kw):
        obj=dict(pid=os.getpid(),stage=stage,created=time.strftime("%F %T"),root=str(top),keep_on=True,**kw)
        print(obj,flush=True)
        save(logs/"status.json",obj)
    def stop(*_):
        raise RuntimeError("Controller interrupted")
    signal.signal(signal.SIGTERM,stop)
    try:
        state("ready")
        checks=top/"right025/front_left"
        for st in [0,78]:
            p=checks/str(st)/"pair.json"
            worker.validate_files(p,read(p))
        state("waiting_for_prior")
        with priority(args,logs),LEASE.open("rb") as lock:
            q.lock(lock)
            device=runtime()
            immutable(top/"plan.json",dict(model=MODEL,device=device,code=worker.code(),
                base="right025/front_left",condition="35K shifted",source="original exposure",offset=0,
                seed=0,steps=50,windows=[0,78],training=0))
            def call(case,cam,st,job):
                require(runtime()==device,"Device drift")
                run=top/case/cam
                dst=run/str(st)/job
                pair=run/str(st)/"pair.json"
                if not pair.exists():
                    worker.prepare(case,cam,run,st)
                state("sampling",case=case,camera=cam,start=st,job=job)
                if not (dst/"complete.json").is_file():
                    path=logs/f"{case}_{cam}_{st}_{job}.log"
                    fd=lock.fileno()
                    with path.open("xb") as out:
                        p=subprocess.run([q.RECAM,"-Bu","lateral_sample.py",job,run,case,cam,str(st),str(fd)],
                            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,),
                            env=q.env(q.RECAM),cwd=HERE)
                    require(p.returncode==0,"Worker error "+path.read_text(errors="replace")[-900:])
                d=worker.verify(dst)
                phase,n=worker.tr.old.policy(job)
                h=d["identity"]
                e=d["performance"]
                cached=job!="smoke"
                require(h["steps"]==n==d["finite_model_outputs"] and d["phase"]==phase and
                    h["pair_sha256"]==sha(pair) and d["hardware"]==device["hardware"] and
                    d["peak_reserved_bytes"]<29*2**30 and e["enabled"]==cached and
                    e["hits"]==(30*(n-1) if cached else 0) and e["misses"]==(30 if cached else 0) and
                    e["vae_calls"]==(0 if job=="restore" else 2) and e["vae_hits"]==0
                    and read(d["scores"]["path"])["source_is_condition"] is False,"Stepping proof")
                return dict(receipt_sha256=sha(dst/"complete.json"),pair_sha256=sha(pair),steps=n,
                     formal=phase=="formal",job=job,start=st,cuda_s=d["real_cuda_sampling_seconds"],
                     peak_bytes=d["peak_reserved_bytes"],performance=e)
            if not (top/"gate.json").is_file():
                record=[call("right025","front_left",st,j) for st,j in ((0,"smoke"),(0,"restore"),(78,"entry"))]
                import torch
                a,b=[read(checks/"0"/j/"complete.json") for j in ("smoke","restore")]
                x,y=[torch.load(v["encoded_latents"]["path"],map_location="cpu",weights_only=True) for v in (a,b)]
                require(all(worker.memory.identical(torch,x[k],y[k]) for k in ("source","condition"))
                        and not worker.memory.identical(torch,x["source"],x["condition"])
                        and b["cold_restore_all_frame_hashes_equal"] and
                        [i["rgb_sha256"] for i in a["frames"]]==[i["rgb_sha256"] for i in b["frames"]],
                        "Two-input cold replay failed")
                secs=sum(r["cuda_s"] for r in record)
                require(secs>=600,"Insufficient smoke")
                immutable(top/"gate.json",dict(device=device,verified=True,real_cuda_s=secs,records=record,
                    code=worker.code(),matched_rgb=121,latent_pairs_exact=True,paired_vae=True,training=0))
            gate=read(top/"gate.json")
            require(gate["code"]==worker.code() and gate["device"]==device and gate["verified"]
                and all(sha(checks/str(r["start"])/r["job"]/"complete.json")==r["receipt_sha256"]
                    for r in gate["records"]),"Stale verification")
            todo=list(args.targets)
            done=[]
            while todo:
                case,cam=todo.pop(0).split("/")
                require(case in worker.CASES and cam in CAM,"Unsupported stream")
                out=top/case/cam
                records=[call(case,cam,st,"formal") for st in (0,78)]
                immutable(out/"stream.json",dict(verified=True,case=case,camera=cam,windows=records,
                    source="actual",condition="lateral_35k",checkpoint=MODEL,gate=sha(top/"gate.json"),
                    first_of_second=99,frames=199,driver=sha(__file__),training=0))
                done.append(case+"/"+cam)
                state("sampled",completed=done)
                extra=logs/"continue.json"
                if not todo and extra.exists():
                    todo=[k for k in read(extra)["targets"] if k not in done]
        state("finished",completed=done)
    except Exception as exc:
        state("failed",error=str(exc)[-980:])
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("root")
    p.add_argument("targets",nargs="+")
    p.add_argument("--after",choices=worker.CASES)
    args=p.parse_args()
    require(args.name.isidentifier() and args.root.isidentifier(),"Unsafe run name")
    execute(args)
