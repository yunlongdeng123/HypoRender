"""Experimental pose-conditioned replay using the two-input ReCam engine.
The camera signal is the only change from lateral_actual01. Keep the original
checkpoint, validated paths and scalar API intact. Override the camera **at
the DiT input** with calibrated optical translations sampled at the 31 latent
times. Log the effective tensor on every forward. No vendor files are changed.
"""
from pathlib import Path
import argparse
import os
import signal
import sys
import time
import json
import hashlib
import subprocess
import importlib.util
from contextlib import contextmanager, nullcontext

import lateral_camera as calibration
import lateral_sample as prior
from lateral_queue import info
from tri_series import LOG,folder
from tri_run import HERE,sha,read,immutable,save,require,runtime,LEASE,q,MODEL

TOP=HERE/"lateral_dit01"
CASE,CAM="right025","front_left"
BASE=TOP/CASE/CAM
REFERENCE=HERE/"lateral_actual01"/CASE/CAM
ROUTE="scene065_lateral_actual_dynamic_pose_v1"


def code():
    return dict(parent=prior.code(),protocol=sha(__file__),calibration=sha(calibration.__file__))


def material(st,check=False):
    old=REFERENCE/str(st)/"pair.json"
    reference=prior.material(CASE,CAM,st,check)
    require(read(old)==reference,"Original exposure or condition changed")
    camera=calibration.poses(reference["rows"])
    return dict(reference,route=ROUTE,method="actual_to_lateral_dynamic_pose",code=code(),
                control_pair_sha256=sha(old),dit_pose=camera.tolist(),
                camera_protocol="calibrated optical displacement [x,y,z] per latent, 31 targets + 31 sources",
                scalar_replaced_at_model_input=True)


def validate(doc,check=False):
    require(doc==material(doc["raw_start"],check),"Revalidate calibration")


def engine():
    spec=importlib.util.spec_from_file_location("trajectory_sampler",prior.__file__)
    worker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.ROUTE=ROUTE
    worker.code=code
    worker.validate_protocol=validate
    worker.validate_files=lambda path,p:validate(p,True)
    return worker


def prepare():
    for st in (0,78):
        d=material(st,True)
        immutable(BASE/str(st)/"pair.json",d)
        print("verified",st,sha(BASE/str(st)/"pair.json"),flush=True)


def digest(x):
    import torch
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def hook(model,tensor,records):
    import torch
    from recamdriving.camera import build_lateral_camera_condition
    zero=build_lateral_camera_condition(0.,dtype=tensor.dtype).unsqueeze(0).to(tensor.device)
    require(tensor.shape==(1,62,12) and torch.isfinite(tensor).all() and
            torch.equal(tensor[:,31:],zero[:,31:]) and not torch.equal(tensor,zero),
            "Invalid dynamic conditioning")
    key=digest(tensor)
    def inject(_module,args):
        require(len(args)==4 and torch.equal(args[2],zero),"Expected the unchanged scalar-zero input")
        return args[0],args[1],tensor,args[3]
    def check(_module,args):
        require(digest(args[2])==key and args[2].dtype==zero.dtype,"DiT received a different pose")
        records.append(key)
    return [model.register_forward_pre_hook(f) for f in (inject,check)]


@contextmanager
def conditioning(pair,records):
    import torch
    from recamdriving.pipeline import ReCamDrivingPipeline
    original=ReCamDrivingPipeline.generate_from_latents
    def generate(pipeline,*args,**kwargs):
        pose=torch.tensor(pair["dit_pose"],dtype=pipeline.dtype,device=pipeline.device).unsqueeze(0)
        handles=hook(pipeline.model,pose,records)
        try:
            return original(pipeline,*args,**kwargs)
        finally:
            for h in handles:h.remove()
    ReCamDrivingPipeline.generate_from_latents=generate
    try:
        yield
    finally:
        ReCamDrivingPipeline.generate_from_latents=original


def expected(pair):
    import torch
    value=torch.tensor(pair["dit_pose"],dtype=torch.bfloat16)
    study=read(HERE/"lateral_camera01/diagnostic.json")
    row,=[v for v in study["rows"][CASE][CAM]["windows"] if v["start"]==pair["raw_start"]]
    require(study["code"]==sha(calibration.__file__) and study["verified"] and
            row["bf16_sha256"]==digest(value),"Offline projection differs")
    return digest(value)


def test():
    import torch
    from recamdriving.camera import build_lateral_camera_condition
    class Recorder(torch.nn.Module):
        def forward(self,x,t,p,v):return digest(p)
    for st in (0,78):
        d=material(st)
        sample=Recorder()
        pose=torch.tensor(d["dit_pose"],dtype=torch.bfloat16).unsqueeze(0)
        key=expected(d)
        z=build_lateral_camera_condition(0.).unsqueeze(0)
        history=[]
        handles=hook(sample,pose,history)
        require(sample(None,None,z,None)==key and history==[key],"Unseen tensor")
        try:
            sample(None,None,pose,None)
        except (ValueError,AssertionError,RuntimeError):pass
        else:raise RuntimeError("Double dispatch")
        for h in handles:h.remove()
        require(sample(None,None,z,None)==digest(z) and len(history)==1,"Leaked hook")
        print("verified CPU hook",st,key,flush=True)


def gate(device):
    f=TOP/"gate.json"
    g=read(f)
    require(g["verified"] and g["real_cuda_s"]>=600 and g["code"]==code() and g["device"]==device
        and all(sha(BASE/str(r["start"])/r["job"]/"complete.json")==r["sha256"] and
                sha(BASE/str(r["start"])/r["job"]/"pose.json")==r["pose_sha256"] for r in g["records"]),
        "Missing validation")
    return sha(f)


def run_child(st,job,fd):
    require(st in (0,78) and os.path.samestat(os.fstat(fd),LEASE.stat()),"Lease")
    device=runtime()
    if job=="formal":gate(device)
    root=BASE/str(st)
    phase,n=prior.tr.old.policy(job)
    pair=read(root/"pair.json")
    validate(pair)
    key=expected(pair)
    require(not (root/job/"complete.json").exists(),"Use immutable results")
    records=[]
    with conditioning(pair,records):
        d=engine().run(root/"pair.json",root/job,phase,n,root/"smoke" if job=="restore" else None)
    require(records==[key]*n and len(d["calls"])==n,"Not all camera poses reached DiT")
    immutable(root/job/"pose.json",dict(verified=True,code=code(),sha256=sha(root/job/"complete.json"),
        key=key,effective_poses=records,shape=[1,62,12],checkpoint=MODEL,control=pair["control_pair_sha256"]))
    print("Pose input verified",job,st,key,n,flush=True)


@contextmanager
def handoff(log):
    """After the previous sampler releases the lease, hold only its scheduler.
    If the next camera is already launched, let it finish without interruption.
    """
    file=LOG/"lat_probe01/resume.json"
    old=read(file)
    parent=old["pid"]
    start=info(parent)
    require(start and start[0]==old["identity"] and b"tri_series.py" in start[1] and
            b"tri_matrix01" in start[1],"Scheduler identity")
    deadline=time.monotonic()+16000
    while not read(file).get("resumed"):
        require(info(parent)==start and time.monotonic()<deadline and
                Path("/proc",str(read(LOG/"lat_probe01/status.json")["pid"])).exists(),"Lost prior sampler")
        time.sleep(.1)
    require((REFERENCE/"stream.json").exists() and info(parent)==start,"Control not verified")
    state=read(LOG/"tri_matrix01/status.json")
    require(state["pid"]==parent and not (folder("left05")/"tri/front_left/video.json").exists()
        and not old.get("resumed"),"Missed queue boundary")
    note=dict(scheduler=parent,identity=start[0],keep_on=True)
    save(log/"resume.json",dict(note,resumed=False))
    try:
        os.kill(parent,signal.SIGSTOP)
        p=Path("/proc",str(parent))
        for i in range(120):
            if (p/"stat").read_text().split()[2]=="T":break
            time.sleep(.025)
        require(info(parent)==start and (p/"stat").read_text().split()[2]=="T","Parent not paused")
        children=set()
        for task in (p/"task").iterdir():
            children.update((task/"children").read_text().split())
        for pid in children:
            cmd=info(pid)
            if not cmd or b"tri_fast.py" not in cmd[1]:continue
            require(str(folder("left05")).encode() in cmd[1] and b"front_left" in cmd[1],"Unrelated GPU job")
            print("Finish launched left control",pid,flush=True)
            while info(pid)==cmd:
                require(time.monotonic()<deadline,"Controller expired")
                time.sleep(3)
            require((folder("left05")/"tri/front_left/video.json").exists(),"Control failed")
        yield
    finally:
        if info(parent)==start:
            os.kill(parent,signal.SIGCONT)
            save(log/"resume.json",dict(note,resumed=True,ts=time.time()))


def sample(log,lease):
    device=runtime()
    immutable(TOP/"plan.json",dict(device=device,code=code(),checkpoint=MODEL,
        reference="lateral_actual01",camera=CAM,case=CASE,changed="model camera conditioning only",
        training=0,windows=[0,78],steps=50,seed=0))
    def call(st,job):
        require(runtime()==device,"Device drift")
        root=BASE/str(st)
        dst=root/job
        print(time.strftime("%F %T"),"dynamic camera",st,job,flush=True)
        save(log/"status.json",dict(pid=os.getpid(),stage="sampling",start=st,job=job,keep_on=True))
        if not (dst/"complete.json").exists():
            fd=lease.fileno()
            with (log/f"{st}_{job}.log").open("xb") as out:
                subprocess.run([q.RECAM,"-Bu",__file__,"child",str(st),job,str(fd)],cwd=HERE,
                    env=q.env(q.RECAM),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                    pass_fds=(fd,),check=True)
        d=engine().verify(dst)
        pose=read(dst/"pose.json")
        phase,n=prior.tr.old.policy(job)
        key=expected(read(root/"pair.json"))
        e=d["performance"]
        cached=job!="smoke"
        require(d["phase"]==phase and d["finite_model_outputs"]==n==d["identity"]["steps"]
            and d["hardware"]==device["hardware"] and d["identity"]["pair_sha256"]==sha(root/"pair.json")
            and d["peak_reserved_bytes"]<29*2**30 and e["enabled"]==cached and e["vae_hits"]==0
            and e["hits"]==(30*(n-1) if cached else 0) and e["misses"]==(30 if cached else 0)
            and pose["sha256"]==sha(dst/"complete.json") and pose["effective_poses"]==[key]*n
            and pose["code"]==code() and pose["verified"] and pose["key"]==key,"Evidence check")
        import torch
        def latents(proof):
            return torch.load(proof["encoded_latents"]["path"],map_location="cpu",weights_only=True)
        a,b=latents(d),latents(read(REFERENCE/str(st)/job/"complete.json"))
        require(all(prior.memory.identical(torch,a[k],b[k]) for k in ("condition","source")),
                "Latents differ from actual-source control")
        return dict(start=st,job=job,steps=n,cuda_s=d["real_cuda_sampling_seconds"],sha256=pose["sha256"],
            pose_sha256=sha(dst/"pose.json"),effective_tensor_sha256=key,
            peak_bytes=d["peak_reserved_bytes"],control_latents_identical=True)
    if not (TOP/"gate.json").exists():
        records=[call(i,j) for i,j in [(0,"smoke"),(0,"restore"),(78,"entry")]]
        a,b=[read(BASE/"0"/j/"complete.json") for j in ("smoke","restore")]
        require(b["cold_restore_all_frame_hashes_equal"] and
            [r["rgb_sha256"] for r in a["frames"]]==[r["rgb_sha256"] for r in b["frames"]],
            "Cold replay")
        total=sum(r["cuda_s"] for r in records)
        require(total>=600,"Smoke too short")
        immutable(TOP/"gate.json",dict(verified=True,code=code(),device=device,matched_rgb=121,
            records=records,real_cuda_s=total,training=0))
    ticket=gate(device)
    first=call(0,"formal")
    def evaluate(mode):
        with (log/("assessment_"+mode+".log")).open("xb") as out:
            env=q.env(q.S1)
            env["CUDA_VISIBLE_DEVICES"]=""
            subprocess.run([q.S1,"-Bu","lateral_eval.py",TOP,CASE,CAM,"dynamic",mode],cwd=HERE,
                env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,check=True)
        return read(BASE/"evaluation"/("dynamic_"+mode+".json"))
    stats=evaluate("first")["stats"]
    print("First-window movement",stats,flush=True)
    # A photo-faithful result without measurable viewpoint change cannot be promoted.
    proceed=(stats["supported"]>=6 and stats["displacement_ratio"] is not None and
             .55<=stats["displacement_ratio"]<=1.45)
    immutable(TOP/"decision.json",dict(stats=stats,advance=proceed,min_supported=6,
         displacement_band=[.55,1.45],visual_acceptance=False,first=first))
    if proceed:
        second=call(78,"formal")
        immutable(BASE/"stream.json",dict(verified=True,case=CASE,camera=CAM,frames=199,gate=ticket,
            windows=[first,second],first_of_second=99,checkpoint=MODEL,training=0,driver=sha(__file__)))
        evaluate("full")
    save(log/"status.json",dict(pid=os.getpid(),stage="sampled" if proceed else "motion_hold",keep_on=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=["after","run","child","test"])
    p.add_argument("args",nargs="*")
    args=p.parse_args()
    if args.job=="child":
        st,job,fd=args.args
        return run_child(int(st),job,int(fd))
    prepare()
    test()
    if args.job=="test":return
    name,=args.args
    require(name.isidentifier(),"Unsafe log name")
    log=LOG/name
    log.mkdir(exist_ok=False)
    def stop(*_):
        raise RuntimeError("Terminated")
    signal.signal(signal.SIGTERM,stop)
    save(log/"status.json",dict(pid=os.getpid(),stage="waiting",keep_on=True))
    try:
        with handoff(log) if args.job=="after" else nullcontext(),LEASE.open("rb") as lock:
            q.lock(lock)
            sample(log,lock)
    except Exception as exc:
        save(log/"status.json",dict(pid=os.getpid(),stage="failed",error=str(exc)[-520:],keep_on=True))
        raise


if __name__=="__main__":main()
