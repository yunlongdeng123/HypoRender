"""R16 right camera. The single-variable driver owns preprocessing and generation."""
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import tri_run as tr
from tri_run import HERE, MODEL, LEASE, require, read, immutable, save, sha, q, sampler

CASE, CAMERA = "a7_delete", "front_right"
SOURCE = HERE.parent / "single/r2"
ROOT = HERE / "full_a7_01"
WORK = HERE / "full_a7_windows01"
DEST = ROOT / "tri" / CAMERA
MANIFEST = ROOT / "manifest.json"
GATE = ROOT / "recam_gate.json"
PAIR = {s:WORK/str(s)/"inputs/pair.json" for s in (0,78)}
PIN = "dce3934fd9d4a00dd461b654121ff9517a82cf25093d2dfdde42920f601e8265"


def driver():
    return dict(engine=sampler.code(), controller=sha(__file__), package=tr.code())


def prepare():
    require(__debug__ and sampler.ROUTE=="scene065_single_variable" and
            sha(SOURCE/"outputs"/CASE/"candidate"/CAMERA/"complete.json")==PIN, "Candidate binding")
    overlap={}
    for st,path in PAIR.items():
        require(sampler.prepare(SOURCE,CASE,CAMERA,"candidate",st,path.parent)==path, "Input path")
        pair=read(path)
        require(pair["checkpoint_sha256"]==MODEL and pair["input_sha"]==PIN and pair["lateral_offset_m"]==0.,
                "Unexpected condition")
        for row in pair["rows"]:
            x=row["raw"]
            k=row["source"]["rgb_sha256"]
            require(k==row["condition"]["rgb_sha256"]==overlap.setdefault(x,k), "Seam drift")
    require(sorted(overlap)==list(range(199)), "Missing frame")
    print("PREPARED",len(overlap),flush=True)


def inputs():
    packet=read(MANIFEST)
    require(packet["verified"] and packet["case"]==CASE and packet["checkpoint"]==MODEL and
            packet["frames"]==199 and packet["fps"]==10, "Input manifest")
    for st,path in PAIR.items():
        pair=read(path)
        require(pair["input_sha"]==PIN and pair["raw_start"]==st and pair["method"]=="candidate" and
                pair["root"]==str(SOURCE) and pair["case"]==CASE and pair["camera"]==CAMERA, "Pair")
        sampler.validate_files(path,pair)
        for r in pair["rows"]:
            i=r["raw"]
            item=packet["rows"][i]
            view=item["views"][CAMERA]
            require(item["raw"]==i and item["key"]==r["key"] and
                    view["camera"]==CAMERA and view["source"]["rgb_sha256"]==r["source"]["rgb_sha256"]==
                    view["condition"]["rgb_sha256"]==r["condition"]["rgb_sha256"],"Release differs from inference")
    return packet


def binding():
    return dict(case=CASE, camera=CAMERA, checkpoint=MODEL, pairs={str(s):sha(t) for s,t in PAIR.items()},
                manifest_sha256=sha(MANIFEST), code=driver(), device=dict(hardware=q.device(),
                container=Path("/proc/1/stat").read_text().split()[21]), candidate=PIN)


def check_gate(pin):
    g=read(GATE)
    require(g["verified"] and g["binding"]==pin and g["cold_frames"]==121 and
            g["cuda_seconds"]==sum(r["cuda_s"] for r in g["calls"])>=600 and
            [r["job"] for r in g["calls"][:3]]==["smoke","restore","entry"] and
            all(sha(r["path"])==r["receipt_sha256"] and sha(r["pair"])==r["pair_sha256"] for r in g["calls"]),
            "Smoke or replay binding")


def child(st,job,fd):
    require(os.path.samestat(os.fstat(fd),LEASE.stat()), "Missing lease")
    pin=binding()
    require(read(WORK/"binding.json")==pin and tr.runtime()==pin["device"],"Runtime changed")
    if job=="formal":check_gate(pin)
    phase,steps=tr.old.policy(job)
    folder=WORK/str(st)
    sampler.run(PAIR[st],folder/job,phase,steps,folder/"smoke" if job=="restore" else None)


def state(stage,**data):
    print(time.strftime("%F %T"),stage,data,flush=True)
    save(WORK/"status.json", dict(stage=stage,pid=os.getpid(),updated=time.time(),keep_on=True,**data))


def invoke(pin,lease,st,job):
    phase,steps=tr.old.policy(job)
    folder=WORK/str(st)
    path=folder/job/"complete.json"
    require(tr.runtime()==pin["device"],"GPU identity")
    if job=="formal":check_gate(pin)
    state("sampling",start=st,mode=job,steps=steps)
    if not path.exists():
        fd=lease.fileno()
        with (folder/(job+"_"+str(time.time_ns())+".log")).open("xb") as log:
            subprocess.run([q.RECAM,"-Bu",__file__,"child",str(st),job,str(fd)],env=q.env(q.RECAM),
                stdout=log,stderr=subprocess.STDOUT,cwd=HERE,pass_fds=(fd,),check=True)
    report=sampler.verify(path.parent)
    ident=report["identity"]
    require(report["phase"]==phase and report["finite_model_outputs"]==ident["steps"]==steps and
            report["hardware"]==pin["device"]["hardware"] and report["optimizer_updates"]==0 and
            not report["changed_neural_layers"] and ident["offset_m"]==0. and ident["seed"]==0 and
            ident["case"]==CASE and ident["camera"]==CAMERA and ident["method"]=="candidate" and
            ident["dependencies"]==sampler.c.dependency_identity() and sha(PAIR[st])==ident["pair_sha256"] and
            report["peak_reserved_bytes"]<30*2**30 and binding()==pin,"Window receipt")
    return dict(camera=CAMERA,start=st,steps=steps,job=job,path=str(path),receipt_sha256=sha(path),
                pair=str(PAIR[st]),pair_sha256=sha(PAIR[st]),cuda_s=report["real_cuda_sampling_seconds"],
                peak=report["peak_reserved_bytes"])


def sample(pin,lease):
    import torch
    import tri_gpu_cache as memory
    if not GATE.exists():
        runs=[invoke(pin,lease,st,job) for st,job in [(0,"smoke"),(0,"restore"),(78,"entry")]]
        first,cold=[read(r["path"]) for r in runs[:2]]
        blobs=[torch.load(q["encoded_latents"]["path"],weights_only=True,map_location="cpu") for q in (first,cold)]
        require(first["identity"]==cold["identity"] and cold["cold_restore_all_frame_hashes_equal"] and
            [x["rgb_sha256"] for x in first["frames"]]==[x["rgb_sha256"] for x in cold["frames"]] and
            all(memory.identical(torch,blobs[0][key],blobs[1][key]) for key in ("source","condition")),
            "Cold replay")
        for job in ("smoke","restore"):
            if sum(r["cuda_s"] for r in runs)>=600:break
            runs.append(invoke(pin,lease,78,job))
        seconds=sum(r["cuda_s"] for r in runs)
        require(seconds>=600,"Under 600 s")
        immutable(GATE,dict(verified=True,binding=pin,calls=runs,cold_frames=121,cuda_seconds=seconds))
    check_gate(pin)
    return [invoke(pin,lease,s,"formal") for s in PAIR]


def package(pin,windows):
    packet=inputs()
    check_gate(pin)
    frames=[read(w["path"])["frames"] for w in windows]
    data=tr.combine(pin,frames,GATE)
    out=ROOT/"outputs"/CASE/(CAMERA+".json")
    immutable(out,data)
    record=DEST/"stream.json"
    immutable(record,dict(verified=True,case=CASE,camera=CAMERA,checkpoint=MODEL,frames=199,training=0,
        native_sha256=read(PAIR[0])["raw_capture_sha"],manifest_sha256=pin["manifest_sha256"],method="candidate",
        joined_sha256=sha(out),formal_steps=100,gate_sha256=sha(GATE),windows=windows,first_of_second=99,
        offline_only=True))
    codec=tr.CLIPS["recam"]
    for c in tr.CAM:
        dest=ROOT/"tri"/c
        rows=data["rows"] if c==CAMERA else [r["views"][c]["recam"] for r in packet["rows"]]
        files=[(Path(r["path"]),r["sha256"]) for r in rows]
        label="r16_a7_delete_"+c+"_recam"
        media=dest/"media"
        media.mkdir(exist_ok=True,parents=True)
        if not (dest/"video.json").exists():
            video=codec.encode(codec.ffmpeg_path(),media,label,[label],{label:files})
            video.update(case=CASE,camera=c,method="candidate" if c==CAMERA else "existing",
                         source="ReCam",manifest_sha256=sha(MANIFEST),
                         stream_sha256=sha(record) if c==CAMERA else None)
            immutable(dest/"video.json",video)
        video=read(dest/"video.json")
        require(video["frames"]==199 and video["fps"]==10 and video["manifest_sha256"]==sha(MANIFEST)
                and sha(media/video["file"])==video["sha256"],"Video proof")


def verify_cpu(preflight):
    cmd=[q.S1,"-Bu","full_a7_audit.py"]+(["--preflight"] if preflight else [])
    subprocess.run(cmd,env=dict(q.env(q.S1),CUDA_VISIBLE_DEVICES=""),cwd=HERE,check=True)


def run(prior):
    require(prior.isidentifier(),"Invalid dependency")
    log=HERE/"logs"/prior
    pin=read(WORK/"binding.json")
    require(binding()==pin and read(log/"protocol.json")["device"]==pin["device"], "Binding changed")
    state("waiting_for_r04",job=prior)
    while True:
        earlier=read(log/"status.json")
        if earlier["status"] in ("finished","review_only"):break
        require(earlier["status"]!="incomplete" and (Path("/proc")/str(earlier["controller"])).is_dir(),
                "R04 requires recovery")
        time.sleep(45)
    require(not earlier["errors"] and set(earlier["reviews"])=={"right10","right025"},"R04 incomplete")
    require(shutil.disk_usage(WORK).free>3*2**30,"Low disk space")
    inputs()
    with LEASE.open("rb") as lease:
        while True:
            try:
                q.lock(lease)
                device=tr.runtime()
                break
            except (RuntimeError,ValueError):
                state("awaiting_gpu")
                time.sleep(60)
        require(device==pin["device"],"Hardware changed")
        windows=sample(pin,lease)
    state("review")
    package(pin,windows)
    verify_cpu(False)
    report=ROOT/"tri/audit.json"
    result=read(report)
    require(result["verified"] and result["frames"]==199 and result["images"]==597 and
            result["manifest_sha256"]==sha(MANIFEST) and result["stream_sha256"]==sha(DEST/"stream.json") and
            result["accepted"]==(result["sync_pass"] and result["cross_view_pass"]),"Review mismatch")
    state("finished" if result["accepted"] else "review_only",audit=sha(report),stream=sha(DEST/"stream.json"),
          gate=sha(GATE),videos={c:sha(ROOT/"tri"/c/"video.json") for c in tr.CAM})


if __name__=="__main__":
    cmd,*args=sys.argv[1:]
    if cmd=="prepare":prepare()
    elif cmd=="bind":
        inputs()
        verify_cpu(True)
        immutable(WORK/"binding.json",binding())
        print("BOUND",sha(WORK/"binding.json"),flush=True)
    elif cmd=="child":child(int(args[0]),args[1],int(args[2]))
    elif cmd=="run":
        try:run(args[0])
        except Exception:
            state("incomplete")
            traceback.print_exc()
            raise SystemExit(1)
    else:raise ValueError(cmd)
