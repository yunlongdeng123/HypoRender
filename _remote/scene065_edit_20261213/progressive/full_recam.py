"""R04 paired source/condition runner. Six original 121-frame windows; never share a tail."""
from pathlib import Path
import argparse,os,sys,time,json,subprocess,importlib.util,hashlib
import numpy as np
from PIL import Image
import lateral_sample as lib
import tri_run as tr
from tri_run import HERE,MODEL,CAM,LEASE,sha,read,save,require,immutable,q,runtime

STARTS=(0,78)
CASES={"right10":1.0,"right025":.25}
ROUTE="scene065_r04_turbo8_35k_pose_locked_v1"
METHOD="qwen8_target_or_matched_camera_to_native"
def directory(case):
    require(case in CASES,"Unknown R04 case")
    return HERE/f"full_{case}_01"

def code():
    return dict(sampler=lib.code(),runner=sha(__file__),turbo=sha(HERE/"full_turbo.py"))
def native(case,cam):
    return directory(case)/"native"/case/cam
def base(case,cam):
    return directory(case)/"tri"/cam
def original(cam,st):
    keep=lib.KEEP
    ref="CAM_"+cam.upper()
    control=read(keep/"keep_contract.json")
    old,=[p for p in control["pairs"] if p["start"]==st and p["camera"]==ref]
    p=Path(old["path"])
    require(sha(p)==old["sha256"],"Keep manifest changed")
    data=read(p)
    require(data["checkpoint_sha256"]==MODEL and data["camera"]==ref and data["raw_start"]==st
            and data["source_condition_pose_equal"] and len(data["rows"])==121,"Keep identity")
    return data,old["sha256"]

def check_rgb(item):
    path=Path(item["path"])
    require(item["width"]==832 and item["height"]==480 and sha(path)==item["sha256"],"Media changed")
    with Image.open(path) as im:
        require(im.size==(832,480) and im.mode=="RGB" and lib.window.rgb_sha(im)==item["rgb_sha256"],"RGB changed")
def condition(case,cam,i,row,write):
    raw=f"raw{i:03d}"
    folder=native(case,cam)/raw
    dst=base(case,cam)/"conditions"/(raw+".png")
    if write:
        require(read(folder/"receipt.json")==row and sha(folder/"native.png")==row["files"]["native.png"],"Native frame")
        with Image.open(folder/"native.png") as im:
            require(im.mode=="RGB" and im.size==(480,320) and row["rgb"]==lib.window.rgb_sha(im),"35K source")
            rendered=lib.prep.processed(im)
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            temp=dst.with_suffix(f".{os.getpid()}.part")
            rendered.save(temp,"PNG",compress_level=2)
            temp.replace(dst)
        rec=dict(path=str(dst),height=480,width=832,sha256=sha(dst),rgb_sha256=lib.window.rgb_sha(rendered))
        check_rgb(rec)
        return rec
    raise ValueError("Condition not prepared")

def prepare(case,cam):
    root=directory(case)
    done=read(root/"complete.json")
    require(done["verified"] and done["images"]==597 and done["checkpoint"]==MODEL and
            done["case"]==case and done["receipts"][cam]==sha(native(case,cam)/"complete.json"),"Native coverage")
    plan=read(root/"plan.json")
    rows=read(native(case,cam)/"complete.json")["rows"]
    require(len(rows)==len(plan["rows"])==199 and plan["case"]==case and plan["checkpoint"]==MODEL,"World plan")
    items=[]
    for i,r in enumerate(rows):
        item=plan["rows"][i]
        changed=20<i<96
        require(i==r["raw"]==item["raw"] and r["timestamp_us"]==item["timestamp_us"] and
                r["edit"]["ego_delta"]==item["ego_delta_map_m"] and changed==(item["ego_right_m"]>0.) and
                (changed or r["rgb"]==r["base"]),"World/time drift")
        items.append(condition(case,cam,i,r,True))
    require(abs(plan["rows"][58]["ego_right_m"]-CASES[case])<1.e-7,"Peak displacement")
    immutable(base(case,cam)/"conditions.json",dict(case=case,camera=cam,verified=True,checkpoint=MODEL,
        native=sha(native(case,cam)/"complete.json"),plan=sha(root/"plan.json"),frames=items))
    print("CONDITIONS",case,cam,len(items),flush=True)

def material(case,cam,st,check=False):
    require(cam in CAM and st in STARTS,"Camera or time")
    root=directory(case)
    dest=base(case,cam)
    orig,ref=original(cam,st)
    native_path=native(case,cam)/"complete.json"
    inputs=read(native_path)["rows"]
    cond=read(dest/"conditions.json")
    require(cond["native"]==sha(native_path) and cond["plan"]==sha(root/"plan.json") and
            cond["checkpoint"]==MODEL and cond["case"]==case and cond["camera"]==cam,"Input drift")
    turbo_path=root/"source"/case/cam/"complete.json"
    sources=read(turbo_path)["rows"]
    receipt=read(root/"turbo/full.json")
    require(receipt["verified"] and receipt["stage"]=="full" and receipt["case"]==case and
            receipt["checkpoint"]==MODEL and receipt["cameras"][cam]["sha256"]==sha(turbo_path) and
            [x["raw"] for x in sources]==list(range(199)),"Turbo receipt changed")
    rows=[]
    for j,prior in enumerate(orig["rows"]):
        i=st+j
        native_row=inputs[i]
        target=cond["frames"][i]
        source=sources[i]["source"]
        changed=20<i<96
        require(i==prior["raw"]==native_row["raw"] and
            (source["rgb_sha256"]==prior["source"]["rgb_sha256"])== (not changed)
            and source["rgb_sha256"]!=target["rgb_sha256"],"Unexpected appearance source")
        if not changed:
            require(target["rgb_sha256"]==prior["condition"]["rgb_sha256"],"Identity condition changed")
        if check:
            for x in (source,target):check_rgb(x)
        rows.append(dict(raw=i,key=f"raw{i:03d}",step=j,timestamp_s=i/10,camera=cam,source=source,
            condition=target,appearance="turbo8" if changed else "same_pose_photo",timestamp_us=native_row["timestamp_us"],
            exposure_s=native_row["camera_timestamp_s"],ego_delta_m=native_row["edit"]["ego_delta"]))
    return dict(route=ROUTE,case=case,camera=cam,code=code(),root=str(root),method=METHOD,raw_start=st,fps=10,
         frame_count=121,lateral_offset_m=0.,checkpoint_sha256=MODEL,source_is_condition=False,
         source_condition_pose_equal=True,keep_pair_sha256=ref,plan_sha256=cond["plan"],
         native_sha256=cond["native"],source_sha256=sha(turbo_path),turbo_sha256=sha(root/"turbo/full.json"),rows=rows)

def engine(case,cam):
    spec=importlib.util.spec_from_file_location("r04_sampler",lib.__file__)
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    def check(p,files):
        require(p==material(case,cam,p["raw_start"],files),"Pair identity")
    api.ROUTE,api.code=ROUTE,code
    api.validate_protocol=lambda p:check(p,False)
    api.validate_files=lambda path,p:check(p,True)
    return api

def pairs(case,cam):
    overlap={}
    for st in STARTS:
        data=material(case,cam,st,True)
        for r in data["rows"]:
            key=dict(r,step=0)
            require(overlap.setdefault(r["raw"],key)==key,"Overlap drift")
        immutable(base(case,cam)/str(st)/"pair.json",data)
    require(len(overlap)==199 and sum(r["appearance"]=="turbo8" for r in overlap.values())==75,"Timeline")

def gate(case,device):
    root=directory(case)
    f=root/"recam_gate.json"
    g=read(f)
    require(g["device"]==device and g["code"]==code() and g["verified"] and g["case"]==case
            and g["checkpoint"]==MODEL and g["cold_frames"]==121 and g["cuda_seconds"]>=600
            and g["turbo"]==sha(root/"turbo/full.json"),"Smoke binding")
    for r in g["calls"]:
        require(sha(r["path"])==r["receipt_sha256"] and sha(r["pair"])==r["pair_sha256"],"Smoke or input drift")
    return f

def call(case,cam,st,mode,lease,device):
    folder=base(case,cam)/str(st)
    path=folder/"pair.json"
    target=folder/mode
    record=target/"complete.json"
    phase,steps=tr.old.policy(mode)
    require(runtime()==device,"Different hardware")
    if mode=="formal":gate(case,device)
    if not record.exists():
        fd=lease.fileno()
        log=folder/f"{mode}_{time.time_ns()}.log"
        print(time.strftime("%F %T"),case,cam,st,mode,str(log),flush=True)
        with log.open("xb") as f:
            subprocess.run([q.RECAM,"-Bu",__file__,case,"child",cam,str(st),mode,str(fd)],env=q.env(q.RECAM),
                stdout=f,stderr=subprocess.STDOUT,cwd=HERE,pass_fds=(fd,),check=True)
    d=engine(case,cam).verify(target)
    ident=d["identity"]
    perf=d["performance"]
    cached=mode!="smoke"
    require(ident["steps"]==steps==d["finite_model_outputs"] and d["phase"]==phase and d["hardware"]==device["hardware"]
      and ident["pair_sha256"]==sha(path) and ident["dependencies"]==lib.c.dependency_identity()
      and d["peak_reserved_bytes"]<29*2**30 and perf["enabled"]==cached and perf["hits"]==(30*(steps-1) if cached else 0)
      and perf["misses"]==(30 if cached else 0) and perf["vae_calls"]==(0 if mode=="restore" else 2)
      and not perf["vae_hits"],"Window evidence")
    return dict(start=st,camera=cam,job=mode,steps=steps,pair=str(path),pair_sha256=sha(path),path=str(record),
        receipt_sha256=sha(record),cuda_s=d["real_cuda_sampling_seconds"],peak=d["peak_reserved_bytes"])

def sample(case,cam,fd):
    import torch
    root=directory(case)
    require(os.path.samestat(os.fstat(fd),LEASE.stat()),"Lease")
    device=runtime()
    immutable(root/"recam_plan.json",dict(checkpoint=MODEL,case=case,code=code(),device=device,
             source=sha(root/"turbo/full.json"),training=0,steps=50,offset=0,seed=0))
    pairs(case,cam)
    with os.fdopen(fd,"rb",closefd=False) as lease:
        if not (root/"recam_gate.json").exists():
            require(cam=="front_left","Run left control first")
            runs=[call(case,cam,s,j,lease,device) for s,j in ((0,"smoke"),(0,"restore"),(78,"entry"))]
            a,b=[read(r["path"]) for r in runs[:2]]
            x,y=[torch.load(r["encoded_latents"]["path"],weights_only=True,map_location="cpu") for r in (a,b)]
            require([r["rgb_sha256"] for r in a["frames"]]==[r["rgb_sha256"] for r in b["frames"]]
                and b["cold_restore_all_frame_hashes_equal"] and a["identity"]==b["identity"] and
                all(lib.memory.identical(torch,x[k],y[k]) for k in ("source","condition")),"Cold replay")
            seconds=sum(j["cuda_s"] for j in runs)
            require(seconds>=600,"Short gate")
            immutable(root/"recam_gate.json",dict(verified=True,checkpoint=MODEL,device=device,case=case,
                turbo=sha(root/"turbo/full.json"),code=code(),cold_frames=121,cuda_seconds=seconds,calls=runs))
        gate_path=gate(case,device)
        windows=[call(case,cam,s,"formal",lease,device) for s in STARTS]
        data=tr.combine(dict(case=case,camera=cam),[read(w["path"])["frames"] for w in windows],gate_path)
        joined=root/"outputs"/case/(cam+".json")
        immutable(joined,data)
        dest=base(case,cam)
        immutable(dest/"stream.json",dict(case=case,camera=cam,verified=True,training=0,frames=199,windows=windows,
            checkpoint=MODEL,gate_sha256=sha(gate_path),native_sha256=sha(native(case,cam)/"complete.json"),
            formal_steps=100,method=METHOD,joined_sha256=sha(joined),first_of_second=99,offline_only=True))
        codec=tr.CLIPS["recam"]
        name=f"{case}_{cam}_recam"
        media=dest/"media"
        media.mkdir(exist_ok=True,parents=True)
        if not (dest/"video.json").exists():
            files=[(Path(r["path"]),r["sha256"]) for r in data["rows"]]
            video=codec.encode(codec.ffmpeg_path(),media,name,[name],{name:files})
            video.update(case=case,camera=cam,method=METHOD,source="ReCam",stream_sha256=sha(dest/"stream.json"))
            immutable(dest/"video.json",video)
    print("verified",case,cam,199,flush=True)

if __name__=="__main__":
    case,job,cam,*args=sys.argv[1:]
    require(case in CASES and cam in CAM,"Job")
    if job=="prepare":prepare(case,cam)
    elif job=="pairs":pairs(case,cam)
    elif job=="sample":sample(case,cam,int(args[0]))
    elif job=="child":
        st,mode,fd=args
        require(os.path.samestat(os.fstat(int(fd)),LEASE.stat()),"Lease")
        current=runtime()
        root=directory(case)
        require(read(root/"recam_plan.json")["device"]==current,"Hardware drift")
        if mode=="formal":gate(case,current)
        folder=base(case,cam)/st
        phase,steps=tr.old.policy(mode)
        engine(case,cam).run(folder/"pair.json",folder/mode,phase,steps,folder/"smoke" if mode=="restore" else None)
    else:raise ValueError(job)
