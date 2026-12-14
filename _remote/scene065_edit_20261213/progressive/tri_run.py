"""199-frame ReCam streams pinned separately from immutable native captures.
Run in the frozen ReCam environment. No power or network actions.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from schedule import HERE, CHECKS, CAM, MODEL, GROUPS, require, load, edit
import recam_stage as old
from recam_stage import q, sampler, sha, read, save, immutable
from gpu_review import header, CLIPS

ROUTE="scene065_triple_35k_v1"
CASES=tuple(k for group,_ in GROUPS.values() for k in group)
LEASE=old.parent.LEASE


def code():
    return dict(base=old.code(), tri=sha(__file__))


def configure(legacy):
    old.configure()
    if not legacy:
        sampler.ROUTE,sampler.CASES,sampler.code=ROUTE,CASES,code


def method(case,cam):
    return "qwen" if case=="delete_a3" and cam!="front_left" else "native"


def native_check(root,cam):
    done,indices,_=header(root)
    case=done["case"]
    require(case in CASES and cam in CAM and not done["probe"] and indices==list(range(199))
            and root.name.startswith(case+"_full") and root.parent==HERE/"gpu_runs","Invalid root")
    path=root/"native"/case/cam/"complete.json"
    native=read(path)
    require(sha(path)==done["receipts"][cam] and native["pins"]==done["binding"]
            and native["camera"]==cam and native["case"]==case and native["checkpoint"]==MODEL
            and len(native["rows"])==199 and native["training"]==0,"Native camera binding")
    plans=load()
    for i,row in enumerate(native["rows"]):
        op=edit(plans,case,i)
        action=dict(actor="a3",remove=True) if op["delete"] else op
        require(row["edit"]==action and row["raw"]==i and row["gold_error"]==0
                and sha(path.parent/f"raw{i:03d}"/"native.png")==row["files"]["native.png"],"Native state")
    kind=method(case,cam)
    proof=path
    if kind=="qwen":
        proof=root/"outputs"/case/kind/cam/"complete.json"
        source=read(proof)
        require(source["verified"] and source["native_sha256"]==sha(path) and source["case"]==case
                and source["camera"]==cam and source["method"]==kind and source["checkpoint"]==MODEL
                and [r["raw"] for r in source["rows"]]==list(range(199)),"Qwen coverage")
        for r in source["rows"]:
            img=Path(r["path"]).resolve(strict=True)
            require(root in img.parents and img.suffix==".png" and sha(img)==r["sha256"],"Qwen file")
    return dict(case=case,camera=cam,method=kind,checkpoint=MODEL,root=str(root),
                capture_sha256=sha(root/"complete.json"),native_sha256=sha(path),source_sha256=sha(proof))


def runtime():
    return dict(container=Path("/proc/1/stat").read_text().split()[21],hardware=q.device(idle=True))


def folder(root,cam):
    return root/"tri"/cam


def validated(pin,start,job,base,verify=True):
    phase,steps=old.policy(job)
    dest=base/str(start)/job
    path=dest/"complete.json"
    result=sampler.verify(dest) if verify else read(path)
    ident=result["identity"]
    pair=base/str(start)/"inputs/pair.json"
    inp=read(pair)
    sampler.validate_protocol(inp)
    require(inp["root"]==pin["root"] and inp["input_sha"]==pin["source_sha256"]
        and inp["raw_capture_sha"]==pin["native_sha256"] and inp["frame_count"]==121
        and inp["lateral_offset_m"]==0 and inp["camera"]==pin["camera"]
        and all(row["camera"]==pin["camera"] for row in inp["rows"])
        and inp["method"]==pin["method"] and inp["case"]==pin["case"] and inp["raw_start"]==start
        and ident["raw_start"]==start and ident["method"]==pin["method"] and ident["seed"]==0
        and ident["steps"]==steps==result["finite_model_outputs"]==len(result["calls"])
        and ident["dependencies"]==pin["dependencies"] and ident["code"]==pin["code"]
        and ident["pair_sha256"]==sha(pair) and ident["checkpoint_sha256"]==MODEL
        and result["status"]=="DYNAMIC_RECAM_WINDOW_COMPLETE" and result["hardware"]==pin["hardware"]
        and result["phase"]==phase and result["pair_path"]==str(pair)
        and result["optimizer_updates"]==0 and not result["changed_neural_layers"]
        and result["peak_reserved_bytes"]>0 and len(result["frames"])==121
        and read(Path(result["attempt"])/"complete.json")==result,"ReCam proof changed")
    if verify:
        sampler.validate_files(pair,inp)
    check=read(result["checkpoint"]["path"])
    require(check["identity"]==ident and check["encoded_latents_sha256"]==result["encoded_latents"]["sha256"],
            "Encoded VAE mismatch")
    for i,(x,y) in enumerate(zip(result["frames"],inp["rows"])):
        require(x["key"]==y["key"]==f"raw{start+i:03d}" and x["timestamp_s"]==y["timestamp_s"]
                and x["rgb_sha256"]!=y["source"]["rgb_sha256"],"Mistimed or copied frame")
    elapsed=result["real_cuda_sampling_seconds"]
    require(math.isfinite(elapsed) and elapsed>0 and all(call["cuda_seconds"]>0 for call in result["calls"]),
            "Bad timing")
    return result,dict(start=start,receipt=str(path),pair=str(pair),receipt_sha256=sha(path),pair_sha256=sha(pair),
                       mode=job,steps=steps,cuda_s=elapsed,peak_bytes=result["peak_reserved_bytes"])


def child(root,cam,base,start,job,fd):
    require(os.path.samestat(os.fstat(fd),LEASE.stat()),"Missing GPU lease")
    pin=read(base/"binding.json")
    configure(False)
    require(pin==dict(**native_check(root,cam),**runtime(),dependencies=read(old.PREP)["dependencies"],
                      code=code()),"Controller inputs changed")
    where=base/str(start)
    if job=="formal":
        require(read(base/"gate.json")==gate(pin,base,False),"No current smoke")
    phase,steps=old.policy(job)
    pair=sampler.prepare(root,pin["case"],cam,pin["method"],start,where/"inputs")
    sampler.run(pair,where/job,phase,steps,where/"smoke" if job=="restore" else None)


def gate(pin,base,verify):
    a,first=validated(pin,0,"smoke",base,verify)
    b,repeat=validated(pin,0,"restore",base,verify)
    _,entry=validated(pin,78,"entry",base,verify)
    require(b["cold_restore_receipt_sha256"]==first["receipt_sha256"]
            and b["cold_restore_all_frame_hashes_equal"] and a["identity"]==b["identity"]
            and [x["rgb_sha256"] for x in a["frames"]]==[x["rgb_sha256"] for x in b["frames"]]
            and first["cuda_s"]+repeat["cuda_s"]>=600,"Incomplete GPU smoke")
    return dict(binding=sha(base/"binding.json"),verified=True,checks=[first,repeat,entry],
                cuda_seconds=first["cuda_s"]+repeat["cuda_s"],replayed_frames=121,training=0)


def combine(pin,frames,gate_file):
    a,b=frames
    full=a[:99]+b[21:]
    require([x["key"] for x in full]==[f"raw{i:03d}" for i in range(199)],"Incomplete seam")
    def delta(x,y):
        with Image.open(x["path"]) as m, Image.open(y["path"]) as n:
            return float(np.abs(np.asarray(m,dtype=np.int16)-np.asarray(n)).mean())
    return dict(checkpoint=MODEL,case=pin["case"],camera=pin["camera"],fps=10,first_of_second=99,
        overlap_mae=[delta(a[i],b[i-78]) for i in range(78,121)],gate=sha(gate_file),
        before_mae=delta(full[97],full[98]),cut_mae=delta(full[98],full[99]),after_mae=delta(full[99],full[100]),
        rows=[dict(raw=i,path=x["path"],sha256=x["sha256"]) for i,x in enumerate(full)])


def package(root,cam,base,legacy=False):
    configure(legacy)
    pin=native_check(root,cam)
    case=pin["case"]
    dest=folder(root,cam)
    dest.mkdir(parents=True,exist_ok=True)
    if legacy:
        require(cam=="front" and pin["method"]=="native","Not a front legacy receipt")
        key=old.binding(root)
        require(key==read(root/"recam_binding.json"),"Original binding changed")
        old.gate_check(root,key,"finish")
        require(read(root/"recam_review_finish.json")==dict(previous=sha(root/"recam_first.json"),
                reviewed=True),"No review of legacy formal window")
        base=root/"recam"/case/cam/"native"
        gate_file=root/"gate.json"
        pin.update({k:key[k] for k in ("hardware","container","dependencies","code")})
        for row in read(gate_file)["pairs"]:
            require(row["repeat"]==0,"Extra historical smoke needs explicit replay audit")
            for j in ("smoke","restore"):
                validated(pin,row["start"],j,base)
        validated(pin,read(gate_file)["other_start"],"entry",base)
        result=read(root/"recam_complete.json")
    else:
        require(base.parent==dest and base.resolve()==base,"Unexpected job directory")
        key=read(base/"binding.json")
        require(all(key[k]==v for k,v in pin.items()) and key["code"]==code(),"Changed native or sampler")
        pin=key
        gate_file=base/"gate.json"
        require(read(gate_file)==gate(pin,base,True),"Smoke not verified")
    proofs=[validated(pin,start,"formal",base) for start in (0,78)]
    windows=[w for proof,w in proofs]
    out=root/"outputs"/case/(cam+".json")
    data=combine(pin,[proof["frames"] for proof,w in proofs],gate_file)
    if legacy:
        require(result["verified"] and result["formal"]=={str(w["start"]):w["receipt_sha256"] for w in windows}
                and result["joined"]==sha(out) and result["gate"]==sha(gate_file)
                and result["case"]==case and result["front_frames"]==199,"Wrong prior completion")
        for k,v in data.items():
            if k.endswith("_mae"):
                require(np.allclose(v,read(out)[k],rtol=0,atol=1e-9),"Seam differs")
            else:
                require(v==read(out)[k],"Join drift "+k)
    else:
        immutable(out,data)
    summary=dict(**pin,verified=True,windows=windows,gate=str(gate_file),gate_sha256=sha(gate_file),
                 smoke_seconds=read(gate_file)["cuda_seconds"],legacy=legacy,frames=199,formal_steps=100,
                 joined_sha256=sha(out),joined=str(out),training=0,first_of_second=99,
                 cut_mae=data["cut_mae"],overlap_mean=float(np.mean(data["overlap_mae"])))
    immutable(dest/"stream.json",summary)
    codec=CLIPS["recam"]
    name=case+"_"+cam+"_recam"
    media=dest/"media"
    media.mkdir(exist_ok=True)
    files=[(Path(r["path"]),r["sha256"]) for r in data["rows"]]
    video=codec.encode(codec.ffmpeg_path(),media,name,[name],{name:files})
    video.update(case=case,camera=cam,method=pin["method"],source="ReCam",stream_sha256=sha(dest/"stream.json"))
    immutable(dest/"video.json",video)
    print("VERIFIED",case,cam,video["frames"],sha(dest/"stream.json"),flush=True)


def run(root,cam):
    configure(False)
    pin=native_check(root,cam)
    dest=folder(root,cam)
    require(not (dest/"stream.json").exists() and not (root/"outputs"/pin["case"]/(cam+".json")).exists(),
            "Stream already published")
    require(shutil.disk_usage(root).free>10<<30 and root.resolve()==root,"Storage")
    with LEASE.open("rb") as lease:
        q.lock(lease)
        pin.update(**runtime(),code=code(),dependencies=read(old.PREP)["dependencies"])
        base=dest/("boot_"+pin["container"])
        immutable(base/"binding.json",pin)
        for start,job in [(0,"smoke"),(0,"restore"),(78,"entry"),(0,"formal"),(78,"formal")]:
            require(all(pin[k]==v for k,v in runtime().items()),"Device changed")
            if job=="formal":
                immutable(base/"gate.json",gate(pin,base,start==0))
            log=base/f"{job}_{start}_{time.time_ns()}.log"
            fd=lease.fileno()
            with log.open("xb") as f:
                proc=subprocess.Popen([q.RECAM,"-Bu",__file__,"child",root,cam,str(base),str(start),job,str(fd)],
                    cwd=HERE,env=q.env(q.RECAM),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                    pass_fds=(fd,))
                save(dest/"state.json",dict(pid=proc.pid,log=str(log),job=job,start=start,phase="running"))
                if proc.wait():
                    raise RuntimeError(log.read_text(errors="replace")[-1200:])
            _,receipt=validated(pin,start,job,base,False)
            print(cam,job,start,receipt["cuda_s"],flush=True)
    package(root,cam,base)
    save(dest/"state.json",dict(phase="verified",video=sha(dest/"video.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","child","prior","check","package"))
    parser.add_argument("root",type=Path)
    parser.add_argument("camera",choices=CAM)
    parser.add_argument("extra",nargs="*")
    args=parser.parse_args()
    root=args.root.resolve(strict=True)
    if args.action=="child":
        base,start,job,fd=args.extra
        child(root,args.camera,Path(base),int(start),job,int(fd))
    elif args.action=="prior":
        package(root,args.camera,None,True)
    elif args.action=="package":
        package(root,args.camera,Path(args.extra[0]).resolve(strict=True))
    elif args.action=="run":
        run(root,args.camera)
    else:
        configure(False)
        print(native_check(root,args.camera))
