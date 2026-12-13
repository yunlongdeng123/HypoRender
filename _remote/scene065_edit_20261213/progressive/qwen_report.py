"""Recompute two fixed-reference checks remotely and fetch only the verified composites."""
import sys, json, hashlib, subprocess, io
from pathlib import Path
import numpy as np
from PIL import Image
from schedule import sha, require, HERE, CHECKS, MODEL

PROBES = {"front": ("q_front",70),"front_right":("q_right",90)}
ROOT = "gpu_runs/delete_a3_probe01"
def describe(a,b,mask):
    n=int(mask.sum())
    if not n:
        return dict(pixels=0)
    x,y=a[mask].astype(float),b[mask].astype(float)
    return dict(pixels=n,mae=float(abs(x-y).mean()),p95=float(np.percentile(abs(x-y),95)),
                dark_native=int((x.mean(axis=1)<50).sum()),dark_qwen=int((y.mean(axis=1)<50).sum()),
                changed=int(np.any(x!=y,axis=1).sum()))

def report(cam):
    import a3_reference as a
    folder,raw=PROBES[cam]
    out=HERE/ROOT/folder
    proof=a.finish(out)
    cold=a.read(out/"replay.json")
    item=proof["rows"][0]
    key=f"raw{raw:03d}"
    require(proof["calls"]==1 and len(proof["rows"])==1 and item["raw"]==raw and item["route"]=="static_c"
            and proof["camera"]==cam and proof["seed"]==42 and proof["num_inference_steps"]==40
            and proof["checkpoint"]==MODEL and proof["case"]=="delete_a3"
            and cold["calls"]==1 and cold["checks"]=={key:dict(primary=True,prediction=True,composite=True)},
            "Unexpected inputs or cold replay")
    source=HERE/ROOT/"native"/"delete_a3"/cam/key
    pred=a.pixels(out/item["file"],"RGB")
    native=a.pixels(source/"native.png","RGB")
    old=a.pixels(source/"base_owner.png","L")
    owner=a.pixels(source/"owner.png","L")
    aliases=a.read(HERE.parent/"registry.json")["aliases"]
    tags={name:aliases[name]["tag"] for name in ("a3","a9","a7","a20")}
    require(all(tags[k]==n for k,n in a.adapter._catalog().items()),"Candidate mismatch")
    mask=old==tags["a3"]
    require(mask.any() and not (owner==tags["a3"]).any(),"No original owner or still present")
    with np.load(source/"layers.npz",allow_pickle=False) as layers:
        opaque=layers["static_visible"]==0
        static=layers["static_visible"]>.5
    stats=dict(former_owner=describe(native,pred,mask),outside_owner=describe(native,pred,~mask),
               static_visible_gt_half=describe(native,pred,static & mask),
               opaque=describe(native,pred,opaque))
    for tag in ["a9","a20","a7"]:
        stats[tag]=describe(native,pred,owner==tags[tag])
    require(not stats["opaque"].get("changed",0),"Opaque pixel changed")
    row=dict(item,file=f"delete_a3_{cam}_{raw:03d}_qwen.png")
    return dict(proof,verified=True,rows=[row],cold_checks=cold["checks"],cold_seconds=cold["seconds"],
                cold_sha256=sha(out/"replay.json"),proof_sha256=sha(out/"complete.json"),
                source_sha256=sha(source/"native.png"),stats=stats,script=sha(__file__))

def fetch(cam):
    from receive_gpu import SSH, BASE, PY, OUT
    prefix="cd "+BASE.split("/gpu_runs/")[0]+" && "
    payload=subprocess.check_output(SSH+[prefix+PY+" -B qwen_report.py verify "+cam])
    require(0<len(payload)<18000,"Unexpected proof size")
    doc=json.loads(payload)
    folder,raw=PROBES[cam]
    row=doc["rows"][0]
    name=f"delete_a3_{cam}_{raw:03d}"
    require(doc["verified"] and doc["checkpoint"]==MODEL and doc["camera"]==cam and doc["script"]==sha(__file__)
            and doc["source_sha256"]==sha(OUT/"media"/(name+".png")) and row["file"]==name+"_qwen.png","Source mismatch")
    data=subprocess.check_output(SSH+[prefix+"cat "+ROOT+"/"+folder+f"/frames/raw{raw:03d}.png"])
    require(len(data)<1000000 and hashlib.sha256(data).hexdigest()==row["sha256"],"Image mismatch")
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        require(im.mode=="RGB" and im.size==(480,320) and im.format=="PNG","Wrong image")
    for p,b in ((OUT/"media"/row["file"],data),(OUT/"checks"/f"qwen_{cam}.json",payload)):
        if p.exists():
            require(p.read_bytes()==b,"Existing evidence conflict")
        else:
            tmp=p.with_suffix(".part")
            tmp.write_bytes(b)
            tmp.replace(p)
    print(cam,doc["seconds"],doc["cold_seconds"],doc["stats"]["former_owner"],flush=True)

if __name__=="__main__":
    action,cam=sys.argv[1:]
    require(action in ("verify","fetch") and cam in PROBES,"Expected verify/fetch and front/front_right")
    if action=="verify":
        print(json.dumps(report(cam),sort_keys=True,allow_nan=False,indent=1))
    else:
        fetch(cam)
