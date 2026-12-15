"""Test same-time, visibility-checked sensor colour in the target view.

The trained sampler and vendor code are unchanged. Reuse the validated
two-input runner with a separate pair validator, evidence root and gate.
"""
import argparse
from contextlib import contextmanager,nullcontext
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import importlib.util
import lateral_warp_pair as pairs
import lateral_surface_queue as control
import lateral_sample as original
from lateral_queue import info
from tri_run import HERE,LEASE,require,MODEL,immutable,sha,read,q,runtime,save
from tri_series import LOG,folder

TOP=HERE/"lateral_warp02"
BASE=TOP/"right025/front_left"
ROUTE="scene065_lateral_warp_v1"


def code():
    return dict(source=sha(pairs.__file__),runner=sha(__file__),base=control.implementation(),
                metrics=sha(HERE/"lateral_warp_eval.py"))


def pair(st,files=False):
    p=pairs.warp_pair(st,files)
    require(p["case"]=="right025" and p["camera"]=="front_left" and p["route"]==ROUTE and
        p["method"]=="warp_to_surface_35k" and p["warp_sha256"]==sha(BASE/"complete.json"),
        "Invalid prepared source")
    return dict(p,code=code())


def validate(d,files=False):
    require(d==pair(d["raw_start"],files),"Warp provenance")


def driver():
    spec=importlib.util.spec_from_file_location("warp_driver",control.__file__)
    ctl=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    ctl.TOP=TOP
    ctl.BASE=BASE
    ctl.PLAN=ROUTE
    ctl.implementation=code
    ctl.validate=validate
    ctl.pair=pair
    return ctl


@contextmanager
def after_pose(logs):
    """Do not suspend a renderer. Hold only the idle parent between streams."""
    p=LOG/"lat_dit01"
    upstream=read(p/"status.json")
    hand=read(p/"resume.json")
    pid=hand["scheduler"]
    ident=info(pid)
    require(ident and ident[0]==hand["identity"] and b"tri_series.py" in ident[1] and
            b"tri_matrix01" in ident[1] and not hand["resumed"],"Queue already moved on")
    deadline=time.monotonic()+18000
    print(time.strftime("%F %T"),"await pose check",flush=True)
    while not read(p/"resume.json")["resumed"]:
        require(info(pid)==ident and time.monotonic()<deadline and
                Path("/proc",str(upstream["pid"])).exists(),"Pose controller gone")
        time.sleep(.10)
    parent=Path("/proc",str(pid))
    state=read(LOG/"tri_matrix01/status.json")
    require(info(pid)==ident and state["pid"]==pid and state["current"]["case"] in ("right05","left05")
        and not (folder("left05")/"tri/front/video.json").exists(),"Scheduler moved")
    note=dict(scheduler=pid,identity=ident[0],keep_on=True)
    save(logs/"resume.json",dict(note,resumed=False))
    try:
        os.kill(pid,signal.SIGSTOP)
        for i in range(120):
            if (parent/"stat").read_text().split()[2]=="T":break
            time.sleep(.025)
        require(info(pid)==ident and (parent/"stat").read_text().split()[2]=="T","Stop not acknowledged")
        children=set()
        for task in (parent/"task").iterdir():
            children.update((task/"children").read_text().split())
        for child in children:
            worker=info(child)
            if not worker or b"tri_fast.py" not in worker[1]:continue
            require(str(folder("left05")).encode() in worker[1] and
                any(x in worker[1] for x in (b"front_left",b"front_right")),"Unexpected ongoing work")
            while info(child)==worker:
                require(time.monotonic()<deadline,"Left control expired")
                time.sleep(3)
        yield
    finally:
        if info(pid)==ident:
            os.kill(pid,signal.SIGCONT)
            save(logs/"resume.json",dict(note,resumed=True,ts=time.time()))


def execute(logs,lease):
    ctl=driver()
    worker=ctl.engine()
    device=runtime()
    immutable(TOP/"plan.json",dict(device=device,code=code(),checkpoint=MODEL,
        source="visibility_checked_warp",condition="surface_35k",steps=50,seed=0,training=0,
        windows=[0,78],minimum_supported=6,motion_interval=[.55,1.45]))
    def call(st,job):
        root=BASE/str(st)
        dst=root/job
        require(runtime()==device,"Device drift")
        print(time.strftime("%F %T"),"source reprojection",st,job,flush=True)
        save(logs/"status.json",dict(pid=os.getpid(),stage="sampling",job=job,start=st,keep_on=True))
        if not (dst/"complete.json").exists():
            fd=lease.fileno()
            with (logs/f"{st}_{job}.log").open("xb") as out:
                subprocess.run([q.RECAM,"-Bu",__file__,"child",job,str(st),str(fd)],cwd=HERE,
                    env=q.env(q.RECAM),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                    pass_fds=(fd,),check=True)
        d=worker.verify(dst)
        phase,n=original.tr.old.policy(job)
        e=d["performance"]
        cached=job!="smoke"
        require(d["identity"]["pair_sha256"]==sha(root/"pair.json") and d["hardware"]==device["hardware"]
            and d["phase"]==phase and d["finite_model_outputs"]==n==d["identity"]["steps"]
            and d["peak_reserved_bytes"]<29*2**30 and e["enabled"]==cached and not e["vae_hits"]
            and e["hits"]==(30*(n-1) if cached else 0) and e["misses"]==(30 if cached else 0)
            and e["vae_calls"]==(0 if job=="restore" else 2) and
            not read(d["scores"]["path"])["source_is_condition"],"Incomplete proof")
        return dict(receipt_sha256=sha(dst/"complete.json"),pair_sha256=sha(root/"pair.json"),steps=n,
            job=job,start=st,cuda_s=d["real_cuda_sampling_seconds"],peak_bytes=d["peak_reserved_bytes"],performance=e)
    if not (TOP/"gate.json").exists():
        records=[call(i,j) for i,j in ((0,"smoke"),(0,"restore"),(78,"entry"))]
        import torch
        a,b=[read(BASE/"0"/k/"complete.json") for k in ("smoke","restore")]
        x,y=[torch.load(t["encoded_latents"]["path"],map_location="cpu",weights_only=True) for t in (a,b)]
        require(b["cold_restore_all_frame_hashes_equal"] and
            [r["rgb_sha256"] for r in a["frames"]]==[r["rgb_sha256"] for r in b["frames"]]
            and all(original.memory.identical(torch,x[k],y[k]) for k in ("source","condition"))
            and not original.memory.identical(torch,x["source"],x["condition"]),"Cold replay failure")
        seconds=sum(r["cuda_s"] for r in records)
        require(seconds>=600,"Insufficient smoke")
        immutable(TOP/"gate.json",dict(verified=True,device=device,code=code(),real_cuda_s=seconds,
            matched_rgb=121,records=records,latent_pairs_exact=True,training=0))
    ticket=ctl.gate(device)
    def assess(mode):
        env=q.env(q.S1)
        env["CUDA_VISIBLE_DEVICES"]=""
        with (logs/f"eval_{mode}.log").open("xb") as out:
            subprocess.run([q.S1,"-Bu","lateral_warp_eval.py",mode],cwd=HERE,env=env,
                stdout=out,stderr=subprocess.STDOUT,check=True)
        return read(BASE/"evaluation"/f"warp_{mode}.json")["stats"]
    first=call(0,"formal")
    stats=assess("first")
    print("First-window movement",stats,flush=True)
    proceed=(stats["supported"]>=6 and stats["displacement_ratio"] is not None and
             .55<=stats["displacement_ratio"]<=1.45)
    immutable(TOP/"decision.json",dict(first=first,stats=stats,min_supported=6,displacement_band=[.55,1.45],
       advance=proceed,visual_acceptance=False))
    if proceed:
        second=call(78,"formal")
        immutable(BASE/"stream.json",dict(verified=True,case="right025",camera="front_left",
            source="visibility_checked_warp",condition="surface_35k",checkpoint=MODEL,gate=ticket,
            first_of_second=99,windows=[first,second],frames=199,driver=sha(__file__),training=0))
        assess("full")
    save(logs/"status.json",dict(pid=os.getpid(),stage="sampled" if proceed else "motion_hold",keep_on=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=["after","run","prepare","child"])
    p.add_argument("args",nargs="*")
    args=p.parse_args()
    if args.job=="child":
        job,st,fd=args.args
        return driver().child(job,int(st),int(fd))
    driver().prepare()
    if args.job=="prepare":return
    name,=args.args
    require(name.isidentifier(),"Invalid run name")
    logs=LOG/name
    logs.mkdir(exist_ok=False)
    def stop(*_):
        raise RuntimeError("Controller interrupted")
    signal.signal(signal.SIGTERM,stop)
    save(logs/"status.json",dict(pid=os.getpid(),stage="waiting",keep_on=True))
    try:
        with after_pose(logs) if args.job=="after" else nullcontext(),LEASE.open("rb") as lease:
            q.lock(lease)
            execute(logs,lease)
    except Exception as exc:
        save(logs/"status.json",dict(pid=os.getpid(),stage="failed",error=str(exc)[-500:],keep_on=True))
        raise


if __name__=="__main__":main()
