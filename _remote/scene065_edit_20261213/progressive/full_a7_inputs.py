"""Build one immutable a7 delete input sequence on CPU (drivingeditor -B).

Left uses creep05's two complete original ReCam windows after exact equality
of both 35K inputs, including the overlap. Front uses the original full-image
candidate ReCam, never the local composite. Right remains unsampled. The
legacy single-camera metadata used the raw070 map offset for every exposure.
Validate that basis and publish all transforms with the per-raw map offset.
"""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
OUT=HERE/"full_a7_01"
ROOT=HERE.parent/"single/r2"
DONOR=HERE/"gpu_runs/creep05_full01"
MODEL="1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAM=("front_left","front","front_right")
CASE="a7_delete"
SCHEMA="scene065.a7_delete.inputs.v1"
NATIVE=dict(zip(CAM,("12b5944fd31d77137f210912b2514c878c80c4b4274e61e54044ebaaacffd153",
 "56406f8a96c96a18bc23d97ebcae0d42370ece8a2586217f4ffa9a54ee554904",
 "29b2de55a6933de62596b9ac8142c5bf68b7b69e84c682ba716d0be17496261f")))
CANDIDATE=dict(front="11dccb483eef44ef9a2a6759be048dd7e36638542dbd531945c1b7375d5cbcc8",
               front_right="dce3934fd9d4a00dd461b654121ff9517a82cf25093d2dfdde42920f601e8265")
JOINED=dict(front_left="4ab063f3f13ca18f109b71df86e6afd877f57ad6ad3132e1e48628dbe913bd20",
            front="7cdfbb1e30945e7ad23da8bfd3c0e655991d536903c006d70348610d729e1690")
PAIR_NATIVE="956b8711992f7931b647aab753a2ddf78e1078581d420005e3be8a67ea32c72e"
LEFT_STREAM="18151247126574d0769d8544d9e603d4bb1e424750de08e155af571cb7866399"
CANVAS=(832,480)
SIZE=(480,320)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(p,h=None):
    b=Path(p).read_bytes()
    require(not h or h==digest(b),"Receipt changed "+str(p))
    return json.loads(b)


def pack(d):
    return json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def pin(p):
    return dict(path=str(p),sha256=sha(p))


def store(p,raw,verify):
    require(p.is_relative_to(OUT) and p.resolve()==p,"Unsafe output")
    if p.exists():
        require(p.read_bytes()==raw,"Existing artifact drift "+str(p))
        return
    require(not verify,"Missing artifact "+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix("."+str(time.time_ns())+".part")
    with tmp.open("xb") as out:
        out.write(raw)
    os.link(tmp,p)
    tmp.unlink()


def load():
    proof=read(OUT/"summary.json")
    require(proof["verified"] and proof["code_sha256"]==sha(__file__) and
            proof["manifest"]["path"]==str(OUT/"manifest.json"),"Wrong A7 input generation")
    data=read(OUT/"manifest.json",proof["manifest"]["sha256"])
    require(data["schema"]==SCHEMA and data["verified"] and data["case"]==CASE and
            data["checkpoint"]==MODEL and [x["raw"] for x in data["rows"]]==list(range(199)),
            "Unexpected A7 input scope")
    return data


def image(file,h,size=CANVAS):
    p=Path(file)
    require(p.is_absolute(),"Absolute PNG reference")
    arr=png(p,h,size=size)
    return dict(path=str(p),sha256=h,rgb_sha256=digest(arr.tobytes()),width=size[0],height=size[1]),arr


def verify_recam(cam,native):
    left=cam=="front_left"
    case,method=("creep05","native") if left else (CASE,"candidate")
    values={}
    stream=None
    if left:
        stream=read(DONOR/"tri/front_left/stream.json",LEFT_STREAM)
        require(stream["verified"] and stream["camera"]==cam and stream["case"]==case
                and stream["formal_steps"]==100 and stream["native_sha256"]==PAIR_NATIVE
                and stream["checkpoint"]==MODEL and stream["smoke_seconds"]>=600,"Left release")
        checked=read(stream["gate"],stream["gate_sha256"])
        require(checked["verified"] and checked["replayed_frames"]==121,"Left replay")
        tag=stream["gate_sha256"]
        records=read(DONOR/"native/creep05/front_left/complete.json",PAIR_NATIVE)
        for i,(n,r) in enumerate(zip(native,records["rows"])):
            require(n["raw"]==r["raw"]==i and n["rgb"]==r["rgb"]==n["base"]==r["base"] and
                n["exposure"]==r["exposure"] and n["K"]==r["K"] and
                n["files"]["native.png"]==r["files"]["native.png"] and
                sha(DONOR/f"native/creep05/front_left/raw{i:03d}/native.png")==r["files"]["native.png"],
                "Unequal left 35K raw "+str(i))
        receipt=DONOR/"outputs/creep05/front_left.json"
        obj=read(receipt,JOINED[cam])
        require(obj["first_of_second"]==stream["first_of_second"]==99 and stream["joined_sha256"]==sha(receipt)
                and len(records["rows"])==199,"Left splice")
        windows=stream["windows"]
        cut=99
    else:
        receipt=ROOT/"outputs/a7_delete/recam/front/complete.json"
        obj=read(receipt,JOINED[cam])
        tag=obj["gate_sha256"]
        gate=read(ROOT/"gate.json",tag)
        require(gate["identical_frames"]==121 and gate["paired_seconds"]>=600 and obj["method"]=="recam"
            and obj["input_method"]==method and obj["join"]["first_of_second"]==100,"Front splice")
        windows=obj["windows"]
        cut=100
    require(obj["case"]==case and obj["camera"]==cam and obj["checkpoint"]==MODEL and len(windows)==2
        and [r["raw"] for r in obj["rows"]]==list(range(199)),"Joined camera binding")
    provenance=[]
    overlap={}
    for k,start in enumerate((0,78)):
        w=windows[k]
        folder=(DONOR/"tri/front_left/boot_1321318585" if left else ROOT/"recam/a7_delete/front/candidate")/str(start)
        rp=folder/"formal/complete.json"
        pp=folder/"inputs/pair.json"
        report=read(rp,w["receipt_sha256" if left else "complete"])
        ticket=read(pp,w["pair_sha256" if left else "pair_sha"])
        ident=report["identity"]
        require(report["phase"]=="formal" and report["status"]=="DYNAMIC_RECAM_WINDOW_COMPLETE"
            and report["pair_path"]==str(pp) and ident["pair_sha256"]==sha(pp)
            and ident["steps"]==len(report["calls"])==report["finite_model_outputs"]==50
            and report["real_cuda_sampling_seconds"]>0 and not report["changed_neural_layers"]
            and report["optimizer_updates"]==0 and ident["offset_m"]==ticket["lateral_offset_m"]==0
            and ident["seed"]==0 and ident["camera"]==ticket["camera"]==cam
            and ident["case"]==ticket["case"]==case and ident["raw_start"]==ticket["raw_start"]==start
            and ident["method"]==ticket["method"]==method and ticket["fps"]==10
            and ident["checkpoint_sha256"]==ticket["checkpoint_sha256"]==MODEL
            and len(report["frames"])==len(ticket["rows"])==121
            and ticket["raw_capture_sha"]==(PAIR_NATIVE if left else NATIVE[cam])
            and ticket["input_sha"]==(PAIR_NATIVE if left else CANDIDATE[cam]),"Formal window mismatch")
        attempt=Path(report["attempt"])
        require(attempt.parent==folder/"formal/attempts" and read(attempt/"complete.json")==report,
                "Stale window")
        ck=read(report["checkpoint"]["path"],report["checkpoint"]["sha256"])
        require(ck["identity"]==ident and ck["encoded_latents_sha256"]==report["encoded_latents"]["sha256"],
                "Different sampler state")
        for j,(r,item) in enumerate(zip(ticket["rows"],report["frames"])):
            i=j+start
            key=f"raw{i:03d}"
            require(item["index"]==item["step"]==r["step"]==j and item["key"]==r["key"]==key
                and r["camera"]==cam and r["raw"]==i and item["timestamp_s"]==r["timestamp_s"]==i/10
                and r["source"]==r["condition"] and r["source"]["path"]==str(pp.parent/"frames"/(key+".png"))
                and item["path"]==str(attempt/"frames"/(key+".png")),"Model clock or pairing drift")
            inp,_=image(r["source"]["path"],r["source"]["sha256"])
            out,_=image(item["path"],item["sha256"])
            require(inp==r["source"] and out["rgb_sha256"]==item["rgb_sha256"]!=inp["rgb_sha256"],
                    "Frame mismatch")
            if 78<=i<=120:
                pair=(inp["rgb_sha256"],r["input_sha256"])
                if k==0:
                    overlap[i]=pair
                else:
                    require(overlap.pop(i)==pair,"Changed overlap")
            if (i<cut)==(k==0):
                old=obj["rows"][i]
                require(i not in values and old["path"]==item["path"] and old["sha256"]==item["sha256"],
                        "Splice changed")
                values[i]=(r["input_sha256"],inp,out,start,j)
        provenance.append(dict(start=start,formal=pin(rp),pair=pin(pp),steps=50,seed=0,
            cuda_s=report["real_cuda_sampling_seconds"],dependencies=ident["dependencies"]))
    require(not overlap and sorted(values)==list(range(199)),"Incomplete camera")
    return dict(case=case,method=method,gate_sha256=tag,first_of_second=cut,windows=provenance,
                joined=pin(receipt),verified_windows=2,verified_model_frames=242,frames=199),values


def camera(s,cam,rows,verify):
    root=ROOT/"native"/CASE/cam
    receipt=root/"complete.json"
    data=read(receipt,NATIVE[cam])
    require(data["camera"]==cam and data["case"]==CASE and data["checkpoint"]==MODEL and not data["probe"]
        and data["training"]==0 and [r["raw"] for r in data["rows"]]==list(range(199)),"Camera binding")
    left=cam=="front_left"
    right=cam=="front_right"
    info=dict(native=pin(receipt),camera=cam,method="native" if left else "candidate",frames=199,
              input_width=480,input_height=320,width=832,height=480,source_is_condition=True,lateral_offset_m=0.)
    if not left:
        p=ROOT/"outputs"/CASE/"candidate"/cam/"complete.json"
        d=read(p,CANDIDATE[cam])
        require(d["camera"]==cam and d["case"]==CASE and d["checkpoint"]==MODEL and d["method"]=="candidate"
            and d["native_sha256"]==NATIVE[cam] and [r["raw"] for r in d["rows"]]==list(range(199)),
            "Appearance binding")
        info["candidate"]=pin(p)
        if right:
            q=read(ROOT/"q_right/complete.json","7b3a78b44efc717dc1b69a7fae67029e64b73e247be98e36759179960185e3f4")
            require(q["seed"]==42 and q["num_inference_steps"]==40 and q["camera"]==d["donor_camera"]==cam
                and d["anchor_raws"]==[98,106,112,126,198] and q["calls"]==5 and q["reference_camera"]=="front"
                and d["summary"]["candidate_changed_frames"]==106 and
                sha(ROOT/"right_candidate/complete.json")==CANDIDATE[cam],"Right fixed-reference path")
            info.update(anchor_raws=d["anchor_raws"],qwen=pin(ROOT/"q_right/complete.json"),
                        appearance_summary=d["summary"],reference_camera="front")
    info["recam"],archive=(None,None) if right else verify_recam(cam,data["rows"])
    bytes_written=0
    for i,r in enumerate(data["rows"]):
        key=f"raw{i:03d}"
        folder=root/key
        v=s.camera[i][cam]
        T=np.array(r["camera"],dtype=float)
        T[:3,3]+=s.offsets[i]-s.offsets[70]
        require(r==read(folder/"receipt.json") and r["edit"]==dict(actor="a7",remove=True)
            and r["gold_error"]==0 and r["target"]["8"]["n"]==0
            and abs(v["model_time"]-r["exposure"])<1e-7 and np.allclose(v["K"],r["K"],atol=1e-8,rtol=0)
            and np.allclose(T,v["T_map_camera"],atol=1e-8,rtol=0),"Calibration or exposure "+key)
        owner=png(folder/"owner.png",r["files"]["owner.png"],True,SIZE)
        native,a=image(folder/"native.png",r["files"]["native.png"],SIZE)
        require(not (owner==8).any() and native["rgb_sha256"]==r["rgb"],"A7 native changed")
        if left:
            require(r["changed"]==0 and r["rgb"]==r["base"],"Left camera affected")
            selected,b=native,a
        else:
            item=d["rows"][i]
            selected,b=image(item["path"],item["sha256"],SIZE)
            if right:
                mask=png(item["support"],item["support_sha256"],True,SIZE)
                delta=(a!=b).any(axis=2)
                require(item["path"]==str(ROOT/"right_candidate/frames"/(key+".png"))
                    and item["native_changed"]==r["changed"] and selected["rgb_sha256"]==item["rgb_sha256"]
                    and delta.sum()==item["changed_pixels"] and not delta[(mask==0)|(owner!=0)].any()
                    and (i>=93)==bool(delta.any()),"Right support "+key)
        target=processed(b)
        if right:
            file=OUT/"front_right/frames"/(key+".png")
            buf=BytesIO()
            Image.fromarray(target).save(buf,"PNG",compress_level=3)
            payload=buf.getvalue()
            bytes_written+=len(payload)
            require(bytes_written<240000000,"Right preparation too large")
            store(file,payload,verify)
            inp,_=image(file,digest(payload))
            out=None
            start=step=None
        else:
            orig,inp,out,start,step=archive[i]
            require(orig==selected["sha256"],"Wrong original image "+key)
        require(digest(target.tobytes())==inp["rgb_sha256"],"ReCam preprocessor mismatch "+key)
        rows[i]["views"][cam]=dict(raw=i,key=key,camera=cam,timestamp_s=i/10,camera_timestamp_s=v["timestamp_s"],
            exposure_offset_ms=v["exposure_offset_ms"],model_time=v["model_time"],K=v["K"],
            recam_K=recam_K(np.array(v["K"])).tolist(),T_map_camera=v["T_map_camera"],source=inp,condition=inp,
            recam=out,native=native,input=selected,input_sha256=selected["sha256"],owner=pin(folder/"owner.png"),
            receipt=pin(folder/"receipt.json"),donor_window=start,donor_step=step,lateral_offset_m=0.)
    info.update(prepared_bytes=bytes_written,unchanged=sum(not r["changed"] for r in data["rows"]),
                a7_owner_after=0,approved_input_rgb_sha256=digest(pack([row["views"][cam]["source"]["rgb_sha256"]
                                                                     for row in rows])))
    print(cam,"verified",len(rows),bytes_written,flush=True)
    return info


def build(verify):
    global np,Image,png,processed,recam_K
    import numpy as np
    from PIL import Image
    sys.path.insert(0,str(HERE/"full_state02"))
    import full_state as f
    from tri_observation import png,recam_K
    from tri_audit import processed
    s=f.Scene()
    require(f.MODEL==MODEL and f.NAMES["a7"]==8 and np.array_equal(f.na.gpu.OFFSET,s.offsets[70]),
        "Scene identity")
    rows=[]
    for i in range(199):
        req=s.request(i)
        req["actors"]["a7"]=f.removed()
        state=s.compile(req)
        w=state.read()
        require(w["deleted"]==["a7"] and set(w["actors"])==set(s.base[i])-{"a7"}
            and w["views"]==s.camera[i],"World drift")
        rows.append(dict(raw=i,key=f"raw{i:03d}",timestamp_s=i/10,timestamp_us=s.stamps[i],
                         world_sha256=state.sha256,deleted=["a7"],views={}))
    cameras={cam:camera(s,cam,rows,verify) for cam in CAM}
    deps=[x["dependencies"] for cam in CAM[:2] for x in cameras[cam]["recam"]["windows"]]
    require(all(d==deps[0] for d in deps),"ReCam binary drift")
    doc=dict(schema=SCHEMA,verified=True,case=CASE,checkpoint=MODEL,scene=s.pin,scene_sha256=s.identity,
        code_sha256=sha(__file__),frames=199,fps=10,cameras=cameras,rows=rows,lateral_offset_m=0.,
        controls={"a7":"remove"},output_pending=["front_right"],recam_complete=False,
        old_camera_basis_raw=70,pose_conversion="raw070 anchor -> per-exposure original map offset")
    file=OUT/"manifest.json"
    store(file,pack(doc),verify)
    proof=dict(schema=SCHEMA,case=CASE,checkpoint=MODEL,verified=True,manifest=pin(file),frames=199,fps=10,
          code_sha256=sha(__file__),native_sha256=NATIVE,candidate_sha256=CANDIDATE,joined_sha256=JOINED,
          scene_sha256=s.identity,world_sha256=digest(pack([row["world_sha256"] for row in rows])),
          recam_frames=dict(front_left=199,front=199,front_right=0),right_bytes=cameras["front_right"]["prepared_bytes"],
          gate_scope="inputs_only",recam_complete=False,training=0,new_gpu_calls=0)
    store(OUT/"summary.json",pack(proof),verify)
    require(load()==doc,"Manifest mismatch")
    print(file,sha(file),sha(OUT/"summary.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","verify"))
    build(parser.parse_args().action=="verify")
