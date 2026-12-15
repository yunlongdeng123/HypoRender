"""Right10 appearance ablation. Both ReCam windows are sampled independently.

Shared inputs/left/centre outputs are read-only. This job has its own lease,
device binding, smoke, cold replay, evaluation and standalone audit.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import full_recam as rc
from tri_run import HERE, MODEL, CAM, LEASE, q, read, require, sha, immutable, save, runtime, combine, CLIPS

CASE="right10"
RIGHT=CAM[2]
PARENT=rc.directory(CASE)
ROOT=HERE/"full_guard01"
STREAM=ROOT/"tri"/RIGHT
SOURCE=PARENT/"geometry04"/RIGHT/"full.json"
PIN="75d7339e8779009f8ce3191f975b91634e533a6d9a2b5d28d3c8c18fcdcc7e63"
ROUTE="scene065_right10_geometry04_independent_199"
METHOD="geometry04"


def code():
    return dict(parent=rc.code(),wrapper=sha(__file__),selection=sha(HERE/"full_geom_color.py"),
                transfer=sha(HERE/"full_geom_donor.py"),screen=sha(HERE/"full_geom_soft.py"))


def material(st,check=False):
    require(st in (0,78),"Window start")
    old=rc.material(CASE,RIGHT,st,check)
    guard=read(SOURCE)
    require(sha(SOURCE)==PIN and guard["case"]==CASE and guard["camera"]==RIGHT and
        guard["checkpoint"]==MODEL and guard["verified"] and not guard["remaining"] and guard["stage"]=="full"
        and guard["code"]==code()["selection"] and guard["source"]==old["source_sha256"] and
        guard["geometry"]==sha(PARENT/"geometry03"/RIGHT/"full.json") and
        guard["matched"]==75 and guard["min_scale"]>.99 and guard["max_scale"]<1.01 and
        guard["protected_changed"]==0 and guard["repaired"]==list(range(21,56)), "Unbound geometry")
    old.update(route=ROUTE,method=METHOD,code=code(),root=str(ROOT),geometry_sha256=sha(SOURCE),
               prior_root=str(PARENT),prior_method=rc.METHOD)
    for r in old["rows"]:
        i=r["raw"]
        if not 21<=i<=95:continue
        donor=guard["rows"][str(i)]
        require(donor["decision"]==(i in guard["repaired"]) and donor["registration"]["reliable"], "No association")
        if donor["decision"]:
            r["source"]={k:donor[k] for k in ("width","height","path","sha256","rgb_sha256")}
            r["appearance"]="geometry04"
            r["photo_weight"]=donor["photo_weight"]
            require(r["source"]["rgb_sha256"]!=r["condition"]["rgb_sha256"],"Degenerate blend")
            if check:rc.check_rgb(r["source"])
        else:require(r["source"]["rgb_sha256"]==donor["rgb_sha256"],"Unmarked pixels changed")
    return old


def engine():
    spec=importlib.util.spec_from_file_location("r04_geometry_engine",rc.lib.__file__)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROUTE=ROUTE
    mod.code=code
    mod.validate_protocol=lambda p:require(p==material(p["raw_start"]),"Pair binding")
    mod.validate_files=lambda path,p:require(path==STREAM/str(p["raw_start"])/"pair.json" and
                                           p==material(p["raw_start"],True),"Pair input mismatch")
    return mod


def status(stage,**kw):
    save(ROOT/"status.json",dict(pid=os.getpid(),stage=stage,keep_on=True,updated=time.time(),**kw))
    print(time.strftime("%F %T"),stage,kw,flush=True)


def pin():
    return dict(code=code(),case=CASE,camera=RIGHT,checkpoint=MODEL,geometry=sha(SOURCE),training=0,steps=50,seed=0,
                pairs={str(st):sha(STREAM/str(st)/"pair.json") for st in (0,78)},offset=0.,
                device=dict(hardware=q.device(),container=Path("/proc/1/stat").read_text().split()[21]))


def prepare():
    frames={}
    for st in (0,78):
        pair=material(st,True)
        for r in pair["rows"]:
            x=dict(r,step=0)
            require(frames.setdefault(r["raw"],x)==x,"Unequal overlap")
        f=STREAM/str(st)/"pair.json"
        immutable(f,pair)
        engine().validate_protocol(read(f))
    require(sorted(frames)==list(range(199)) and
            [i for i,x in frames.items() if x["appearance"]==METHOD]==list(range(21,56)), "Missing coverage")
    immutable(ROOT/"recam_plan.json",pin())
    status("prepared",frames=199,modified=35)


def gate(device):
    f=ROOT/"recam_gate.json"
    g=read(f)
    require(g["verified"] and g["checkpoint"]==MODEL and g["device"]==device and g["code"]==code()
            and g["geometry"]==sha(SOURCE) and g["plan"]==sha(ROOT/"recam_plan.json") and
            g["cold_frames"]==121 and g["cuda_seconds"]==sum(r["cuda_s"] for r in g["calls"])>=600 and
            all(sha(r["path"])==r["receipt_sha256"] and sha(r["pair"])==r["pair_sha256"] for r in g["calls"]),
            "Unverified smoke")
    return f


def child(st,mode,fd):
    require(os.path.samestat(os.fstat(fd),LEASE.stat()),"Lease")
    params=pin()
    require(read(ROOT/"recam_plan.json")==params and runtime()==params["device"],"Device changed")
    if mode=="formal":gate(params["device"])
    phase,steps=rc.tr.old.policy(mode)
    folder=STREAM/str(st)
    engine().run(folder/"pair.json",folder/mode,phase,steps,folder/"smoke" if mode=="restore" else None)


def invoke(device,fd,st,mode):
    phase,steps=rc.tr.old.policy(mode)
    require(runtime()==device,"Hardware changed")
    if mode=="formal":gate(device)
    folder=STREAM/str(st)
    pair=folder/"pair.json"
    proof=folder/mode/"complete.json"
    status("sampling",mode=mode,start=st,steps=steps)
    if not proof.exists():
        log=folder/f"{mode}_{time.time_ns()}.log"
        with log.open("xb") as output:
            subprocess.run([q.RECAM,"-Bu",__file__,"child",str(st),mode,str(fd)],cwd=HERE,
                stdout=output,stderr=subprocess.STDOUT,env=q.env(q.RECAM),pass_fds=(fd,),check=True)
    doc=engine().verify(proof.parent)
    d=doc["identity"]
    require(d["steps"]==steps==doc["finite_model_outputs"] and doc["phase"]==phase and d["seed"]==0 and
        doc["hardware"]==device["hardware"] and doc["peak_reserved_bytes"]<29*2**30 and
        d["pair_sha256"]==sha(pair) and d["dependencies"]==rc.lib.c.dependency_identity() and
        doc["optimizer_updates"]==0 and not doc["changed_neural_layers"], "Invalid sampler")
    return dict(start=st,camera=RIGHT,job=mode,steps=steps,pair=str(pair),pair_sha256=sha(pair),path=str(proof),
        receipt_sha256=sha(proof),cuda_s=doc["real_cuda_sampling_seconds"],peak=doc["peak_reserved_bytes"])


def sample(fd,device):
    import torch
    if not (ROOT/"recam_gate.json").is_file():
        tests=[invoke(device,fd,st,m) for st,m in ((0,"smoke"),(0,"restore"),(78,"entry"))]
        first,replay=[read(r["path"]) for r in tests[:2]]
        x,y=[torch.load(r["encoded_latents"]["path"],weights_only=True,map_location="cpu") for r in (first,replay)]
        require(first["identity"]==replay["identity"] and replay["cold_restore_all_frame_hashes_equal"]
            and all(rc.lib.memory.identical(torch,x[k],y[k]) for k in ("source","condition")) and
            [r["rgb_sha256"] for r in first["frames"]]==[r["rgb_sha256"] for r in replay["frames"]],"Cold replay")
        for mode in ("smoke","restore"):
            if sum(t["cuda_s"] for t in tests)>=600:break
            tests.append(invoke(device,fd,78,mode))
        seconds=sum(t["cuda_s"] for t in tests)
        require(seconds>=600,"Short smoke")
        immutable(ROOT/"recam_gate.json",dict(verified=True,checkpoint=MODEL,case=CASE,device=device,
            code=code(),geometry=sha(SOURCE),plan=sha(ROOT/"recam_plan.json"),cold_frames=121,cuda_seconds=seconds,calls=tests))
    gate(device)
    return [invoke(device,fd,st,"formal") for st in (0,78)]


def link_reused():
    for cam in CAM[:2]:
        # These two entire streams are unchanged. No individual frames are replaced.
        for relative in [Path("tri")/cam/k for k in ("stream.json","video.json")]+[Path("outputs")/CASE/(cam+".json")]:
            original=PARENT/relative
            new=ROOT/relative
            new.parent.mkdir(parents=True,exist_ok=True)
            if not new.exists():
                with new.open("xb") as f:f.write(original.read_bytes())
            require(sha(new)==sha(original),"Parent receipt changed")


def package(device,windows):
    gate_path=gate(device)
    joined=combine(dict(case=CASE,camera=RIGHT),[read(r["path"])["frames"] for r in windows],gate_path)
    dest=ROOT/"outputs"/CASE/(RIGHT+".json")
    immutable(dest,joined)
    immutable(STREAM/"stream.json",dict(case=CASE,camera=RIGHT,verified=True,training=0,frames=199,windows=windows,
        checkpoint=MODEL,gate_sha256=sha(gate_path),native_sha256=sha(rc.native(CASE,RIGHT)/"complete.json"),
        formal_steps=100,method=METHOD,joined_sha256=sha(dest),first_of_second=99,offline_only=True))
    media=STREAM/"media"
    media.mkdir(exist_ok=True)
    if not (STREAM/"video.json").exists():
        codec=CLIPS["recam"]
        label=CASE+"_"+RIGHT+"_recam"
        files=[(Path(r["path"]),r["sha256"]) for r in joined["rows"]]
        video=codec.encode(codec.ffmpeg_path(),media,label,[label],{label:files})
        video.update(case=CASE,camera=RIGHT,method=METHOD,source="ReCam",stream_sha256=sha(STREAM/"stream.json"))
        immutable(STREAM/"video.json",video)
    link_reused()


def run():
    params=pin()
    require(params==read(ROOT/"recam_plan.json"),"Changed preparation")
    status("waiting_for_r16")
    while True:
        dep=read(HERE/"full_a7_windows01/status.json")
        if dep["stage"] in ("finished","review_only"):break
        require(dep["stage"]!="incomplete" and (Path("/proc")/str(dep["pid"])).exists(),"Earlier queue failed")
        time.sleep(45)
    link_reused()
    require(shutil.disk_usage(ROOT).free>6*2**30,"Disk reserve")
    with LEASE.open("rb") as lease:
        while True:
            try:
                q.lock(lease)
                device=runtime()
                break
            except (ValueError,RuntimeError):
                status("awaiting_gpu")
                time.sleep(45)
        require(device==params["device"],"Hardware changed")
        windows=sample(lease.fileno(),device)
    status("review")
    package(device,windows)
    subprocess.run([q.S1,"-Bu","full_guard_audit.py"],env=dict(q.env(q.S1),CUDA_VISIBLE_DEVICES=""),cwd=HERE,check=True)
    outcome=read(ROOT/"tri/readback.json")
    require(outcome["case"]==CASE and outcome["version"] in ("raw","align04") and outcome["frames"]==199,
            "Missing readback")
    status("review_only" if outcome["review_only"] else "finished",stream=sha(STREAM/"stream.json"),
        video=sha(STREAM/"video.json"),gate=sha(ROOT/"recam_gate.json"),readback=sha(ROOT/"tri/readback.json"),
        raw=sha(ROOT/"tri/audit.json"),aligned=sha(ROOT/"tri/align04/audit.json") if
        (ROOT/"tri/align04/audit.json").exists() else None)


if __name__=="__main__":
    action,*args=sys.argv[1:]
    if action=="prepare":prepare()
    elif action=="child":child(int(args[0]),args[1],int(args[2]))
    elif action=="run":
        try:run()
        except Exception:
            status("incomplete")
            raise
    else:raise ValueError(action)
