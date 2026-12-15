"""Seventeen consecutive captures. Keep the released time grid by seven identical frames per exposure and one extra at each end.

Only the 17 unique centre exposures are evaluated. No splicing into a full-width
video, and no forwarding a failing score to a long run.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
from PIL import Image
import numpy as np
import quick_calibration as cal
import quick_seven as patch
from quick_calibration import q,HERE,sha,read,save,require
from tri_run import LEASE,runtime

IDS=tuple(range(48,65))
REGION=(0,112,512,160)
TOP=HERE/"quick_qwen_clip01"
PLAN=TOP/"composite/complete.json"
keys=("reference","native","actual","warp","qwen")

def cpu(*args):
    env=q.q.env(q.q.S1)
    env["CUDA_VISIBLE_DEVICES"]=""
    subprocess.run([q.q.S1,"-Bu",*args],cwd=HERE,env=env,check=True)

def evidence():
    t=read(HERE/"quick06/complete.json")
    m=read(HERE/"quick06/measurement.json")
    require(t["checkpoint"]==q.MODEL and len(t["rows"])==20 and
            m["test"]==sha(HERE/"quick06/complete.json") and
            all(x["mae_photo"]<17 and x["correlation"]>.78 for x in t["rows"] if x["role"]=="reference") and
            m["actor"]["qwen"]["mae"]<m["actor"]["native"]["mae"] and
            m["shaft"]["qwen"]["axis_error"]<=7 and .55<=m["shaft"]["qwen"]["retained"]<=1.45,
            "Missing earlier four-frame review")
    for i in IDS:
        det=q.bindings(i)
        require(det["actual"]["raw"]==i and not det["actual"]["same_pose"],"Expected shifted time")
    return dict(four=sha(HERE/"quick06/complete.json"),measurement=sha(HERE/"quick06/measurement.json"),
             patch=sha(patch.__file__),quick=sha(q.__file__),calibration=sha(cal.__file__),runner=sha(__file__))

def load_inputs():
    cpu("quick_clip_compose.py")
    dataset=read(PLAN)
    require(dataset["checkpoint"]==q.MODEL and dataset["verified"] and dataset["frames"]==17 and
            dataset["predictions"]==17 and dataset["new_calls"]==16 and dataset["reused"]==[58] and
            dataset["steps"]==40 and dataset["seed"]==42 and [r["raw"] for r in dataset["rows"]]==list(IDS),
            "Qwen receipts")
    rows=[]
    for i,item in zip(IDS,dataset["rows"]):
        row=cal.inputs(i,item["source"])
        require(row["reference"]["source"]==row["actual"]["source"] and
                all(row[k]["condition"]==item["condition"] for k in keys if k!="reference"),"Condition drift")
        rows.append(row)
    return rows

def record(path,img):
    path.parent.mkdir(exist_ok=True,parents=True)
    require(not path.exists(),"Keep earlier attempt")
    require(img.mode=="RGB" and img.size==REGION[2:],"Crop grid")
    img.save(path,compress_level=2)
    return dict(bytes=path.stat().st_size,sha256=sha(path),rgb_sha256=q.sample.window.rgb_sha(img))

def run(name):
    import torch
    from recamdriving.pipeline import ReCamDrivingPipeline
    metadata=evidence()
    root=HERE/name
    root.mkdir(exist_ok=False)
    rows=load_inputs()
    active=dict(verified=False,region=REGION,driver=metadata,composition=sha(PLAN),checkpoint=q.MODEL,
                indices=IDS,camera="front_left",case="right025",steps=12,seed=0,endpoint_padding=[1,1],cadence=7,readout=list(range(4,117,7)),
                temporal_grid=121,padding_mode="repeat_seven",source_camera_offset_m=0,official_full_run=False,training=0,calls=[],files=[])
    torch.set_num_threads(3)
    x,y,w,h=REGION
    for i,row in zip(IDS,rows):
        for key in keys:
            src=row[key]["source"]
            require(sha(src["path"])==src["sha256"],"Input bytes")
            with Image.open(src["path"]) as img:
                require(q.sample.window.rgb_sha(img)==src["rgb_sha256"],"Input pixels")
                crop=img.crop((x,y,x+w,y+h))
            file=f"inputs/{key}/raw{i:03d}.png"
            active["files"].append(dict(file=file,raw=i,role=key,stage="inputs",
               source=src["rgb_sha256"],condition=row[key]["condition"]["rgb_sha256"],**record(root/file,crop)))
    save(root/"inputs.json",active)
    with LEASE.open("rb") as lease,torch.inference_mode():
        q.q.lock(lease)
        active["device"]=runtime()
        q.sample.vendor_check()
        deps=q.sample.c.dependency_identity()
        require(deps["vendor_commit"]==q.sample.VENDOR_SHA and deps["vae_sha256"]==q.sample.VAE_SHA,"Model drift")
        pipe=ReCamDrivingPipeline.from_pretrained(deps["model"],vae_path=deps["vae"],device="cuda")
        cache={}
        for key in keys:
            begin=time.monotonic()
            images=patch.patch(pipe,rows,REGION,key,cache)
            require(len(images)==17,"Wrong central interval")
            checks=[]
            for img,i in zip(images,IDS):
                file=f"outputs/{key}/raw{i:03d}.png"
                stamp=record(root/file,img)
                require(stamp["rgb_sha256"]!=next(r["rgb_sha256"] for r in active["files"] if r["raw"]==i and
                    r["role"]==key and r["stage"]=="inputs"),"Copied source")
                active["files"].append(dict(file=file,raw=i,role=key,stage="outputs",**stamp))
                if key=="reference":
                    a=np.asarray(img,dtype=np.float32)
                    b=np.asarray(Image.open(root/f"inputs/reference/raw{i:03d}.png"),dtype=np.float32)
                    corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1])
                    require(np.isfinite(corr),"Degenerate control")
                    checks.append(dict(raw=i,mae=float(abs(a-b).mean()),pearson=corr))
            receipt=dict(role=key,seconds=time.monotonic()-begin,finite_steps=12,peak_reserved=torch.cuda.max_memory_reserved())
            if checks:
                receipt["checks"]=checks
                receipt["control_valid"]=all(r["mae"]<17 and r["pearson"]>.78 for r in checks)
            active["calls"].append(receipt)
            save(root/"progress.json",active)
            print("sequence",key,receipt,flush=True)
            if checks and receipt["control_valid"]:
                # Avoid running variants if the original-view control loses the lamp.
                gate="import quick_seq_score as s,sys,json;from pathlib import Path;from PIL import Image;import numpy as np;r=Path(sys.argv[1]);valid=[s.shape(s.detect(np.pad(np.asarray(Image.open(r/f'outputs/reference/raw{i:03d}.png')),((112,0),(0,0),(0,0))),x))['reliable'] for i,x in s.shaft.ROI.items()];print(json.dumps([bool(v) for v in valid]))"
                env=q.q.env(q.q.S1)
                env["CUDA_VISIBLE_DEVICES"]=""
                visible=json.loads(subprocess.check_output([q.q.S1,"-B","-c",gate,root],cwd=HERE,env=env).splitlines()[-1])
                receipt["reference_lamp"]=visible
                receipt["control_valid"]=bool(sum(visible)>=5 and visible[4])
                print("reference lamp",visible,flush=True)
            if checks and not receipt["control_valid"]:
                save(root/"invalid.json",active)
                return
    for item in active["files"]:
        require(sha(root/item["file"])==item["sha256"],"Changed RGB")
    require(len(active["files"])==170 and sha(PLAN)==active["composition"],"Unexpected coverage")
    active.update(verified=True)
    save(root/"complete.json",active)
    cpu("quick_seq_score.py",name)
    score=read(root/"score.json")
    print(score["stats"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=("check","codec","quick_seq04"))
    name=parser.parse_args().name
    if name=="check":print(evidence())
    elif name=="codec":
        import quick_codec
        quick_codec.run()
    else:run(name)
