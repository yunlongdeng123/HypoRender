"""Run repaired vs original 35K conditions with the same real exposure source.

Run with the ReCam interpreter. The original two-input sampler is immutable.
Use a private copy of its module namespace for the different input validator.
"""
import argparse
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from tri_run import q, HERE, read, sha, MODEL, LEASE, require, immutable, save, runtime
from tri_series import LOG, folder
import lateral_pairs as inputs
import lateral_sample as original
from lateral_queue import info

TOP=HERE/"lateral_surface02"
BASE=TOP/"right025/front_left"
PLAN="scene065_lateral_surface_v2"


def implementation():
    return dict(sampler=original.code(),controller=sha(__file__),pairs=sha(inputs.__file__),
                surface=sha(HERE/"lateral_surface.py"))


def pair(st,files=False):
    d=inputs.surface_pair(BASE,st,files=files)
    require(d["route"]==PLAN and d["code"]==original.code(),"Unexpected source")
    return dict(d,code=implementation())


def validate(p,files=False):
    require(p==pair(p["raw_start"],files),"Surface evidence drift")


def engine():
    spec=importlib.util.spec_from_file_location("surface_sampler",original.__file__)
    sampler=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    sampler.ROUTE=PLAN
    sampler.code=implementation
    sampler.validate_protocol=validate
    sampler.validate_files=lambda path,p:validate(p,True)
    return sampler


def prepare():
    covered={}
    for st in (0,78):
        p=pair(st,True)
        immutable(BASE/str(st)/"pair.json",p)
        for r in p["rows"]:
            key=tuple(r[k]["rgb_sha256"] for k in ("source","condition"))
            require(covered.setdefault(r["raw"],key)==key,"Overlap changed")
    require(len(covered)==199,"Incomplete timeline")
    print("Verified",len(covered),"timestamps",flush=True)


@contextmanager
def boundary(logs):
    """Yield after the in-flight left-shift control, before the other cameras."""
    s=LOG/"tri_matrix01/status.json"
    parent=read(s)["pid"]
    original_id=info(parent)
    require(original_id and b"tri_series.py" in original_id[1] and b"tri_matrix01" in original_id[1],"No parent")
    deadline=time.monotonic()+20000
    def active():
        require(info(parent)==original_id and time.monotonic()<deadline,"Controller expired")
        d=read(s)
        return d["state"]=="sampling" and d["current"].get("case")=="left05" and d["current"].get("camera")=="front_left"
    target=folder("left05")/"tri/front_left/video.json"
    while not active():
        require(not target.exists(),"Missed stream")
        time.sleep(5)
    pidpath=Path("/proc",str(parent),"task",str(parent),"children")
    while True:
        require(active() and not target.exists(),"Wrong scenario")
        jobs=[int(i) for i in pidpath.read_text().split() if (info(i) or (None,b""))[1].find(b"tri_fast.py")>=0]
        if jobs:break
        time.sleep(1)
    child,=jobs
    job=info(child)
    require(job and str(folder("left05")).encode() in job[1] and b"front_left" in job[1],"Wrong worker")
    note=dict(parent=parent,identity=original_id[0],worker=child)
    save(logs/"resume.json",dict(note,resumed=False))
    try:
        os.kill(parent,signal.SIGSTOP)
        print("Waiting for left05 front_left",child,flush=True)
        while not target.is_file():
            require(active() and info(child)==job,"Control failed")
            time.sleep(5)
        while info(child)==job:
            require(active(),"Queue changed")
            time.sleep(1)
        require(active() and read(target)["frames"]==199,"Incomplete control")
        yield
    finally:
        if info(parent)==original_id:
            os.kill(parent,signal.SIGCONT)
            save(logs/"resume.json",dict(note,resumed=True,time=time.time()))


def gate(device):
    check=TOP/"gate.json"
    g=read(check)
    require(g["device"]==device and g["verified"] and g["code"]==implementation() and
            g["matched_rgb"]==121 and g["real_cuda_s"]>=600 and
            all(sha(BASE/str(r["start"])/r["job"]/"complete.json")==r["receipt_sha256"]
            for r in g["records"]),"Unverified surface sampler")
    return sha(check)


def child(job,st,fd):
    require(os.path.samestat(os.fstat(fd),LEASE.stat()) and st in (0,78),"Wrong GPU lease")
    device=runtime()
    require(read(TOP/"plan.json")["device"]==device,"Changed device")
    if job=="formal":gate(device)
    root=BASE/str(st)
    phase,steps=original.tr.old.policy(job)
    result=engine().run(root/"pair.json",root/job,phase,steps,root/"smoke" if job=="restore" else None)
    print(job,st,result["real_cuda_sampling_seconds"],result["performance"],flush=True)


def sample(logs,lock):
    worker=engine()
    device=runtime()
    immutable(TOP/"plan.json",dict(device=device,code=implementation(),checkpoint=MODEL,
              source="actual",condition="surface_35k",steps=50,seed=0,training=0))
    def call(st,job):
        require(runtime()==device,"Hardware drift")
        root=BASE/str(st)
        dst=root/job
        print(time.strftime("%F %T"),"sample",st,job,flush=True)
        if not (dst/"complete.json").exists():
            fd=lock.fileno()
            with (logs/f"{st}_{job}.log").open("xb") as out:
                subprocess.run([q.RECAM,"-Bu",__file__,"child",job,str(st),str(fd)],cwd=HERE,
                    env=q.env(q.RECAM),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                    pass_fds=(fd,),check=True)
        d=worker.verify(dst)
        h=d["identity"]
        e=d["performance"]
        phase,n=original.tr.old.policy(job)
        use=job!="smoke"
        require(h["steps"]==d["finite_model_outputs"]==n and d["phase"]==phase and
            h["pair_sha256"]==sha(root/"pair.json") and d["hardware"]==device["hardware"] and
            d["peak_reserved_bytes"]<29*2**30 and e["enabled"]==use and
            e["hits"]==(30*(n-1) if use else 0) and e["misses"]==(30 if use else 0) and
            e["vae_calls"]==(0 if job=="restore" else 2) and not e["vae_hits"] and
            read(d["scores"]["path"])["source_is_condition"] is False,"Proof failed")
        return dict(receipt_sha256=sha(dst/"complete.json"),pair_sha256=h["pair_sha256"],
            job=job,start=st,cuda_s=d["real_cuda_sampling_seconds"],steps=n,
            peak_bytes=d["peak_reserved_bytes"],performance=e)
    if not (TOP/"gate.json").exists():
        records=[call(i,j) for i,j in [(0,"smoke"),(0,"restore"),(78,"entry")]]
        import torch
        a,b=[read(BASE/"0"/j/"complete.json") for j in ("smoke","restore")]
        x,y=[torch.load(t["encoded_latents"]["path"],map_location="cpu",weights_only=True) for t in (a,b)]
        require(b["cold_restore_all_frame_hashes_equal"] and
            [r["rgb_sha256"] for r in a["frames"]]==[r["rgb_sha256"] for r in b["frames"]]
            and all(original.memory.identical(torch,x[k],y[k]) for k in ("source","condition"))
            and not original.memory.identical(torch,x["source"],x["condition"]),"Cold restore")
        seconds=sum(r["cuda_s"] for r in records)
        require(seconds>=600,"Smoke too short")
        immutable(TOP/"gate.json",dict(device=device,code=implementation(),verified=True,real_cuda_s=seconds,
            matched_rgb=121,latent_pairs_exact=True,records=records,training=0))
    receipt=gate(device)
    windows=[call(i,"formal") for i in (0,78)]
    immutable(BASE/"stream.json",dict(verified=True,case="right025",camera="front_left",windows=windows,
        source="actual",condition="surface_35k",checkpoint=MODEL,gate=receipt,first_of_second=99,
        frames=199,driver=sha(__file__),training=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["after_left","run","prepare","child"])
    p.add_argument("arguments",nargs="*")
    args=p.parse_args()
    if args.action=="child":
        job,st,fd=args.arguments
        return child(job,int(st),int(fd))
    prepare()
    if args.action=="prepare":return
    key,=args.arguments
    require(key.isidentifier(),"Bad log name")
    logs=LOG/key
    logs.mkdir(exist_ok=False)
    def stop(*args):
        raise RuntimeError("Controller terminated")
    signal.signal(signal.SIGTERM,stop)
    from contextlib import nullcontext
    with boundary(logs) if args.action=="after_left" else nullcontext(), LEASE.open("rb") as lock:
        q.lock(lock)
        sample(logs,lock)
    print(time.strftime("%F %T"),"done",flush=True)


if __name__=="__main__":main()
