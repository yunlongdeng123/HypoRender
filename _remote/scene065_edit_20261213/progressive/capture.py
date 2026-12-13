"""Explicit one-case native GPU probe or full physical replay, never run at import."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
from PIL import Image

from schedule import CAM, MODEL, GROUPS, HERE, CHECKS, edit, load, require, sha
import native_adapter as adapter
from native_adapter import gpu
import gpu_queue as q
from scene import NAMES, save, read

LEASE = HERE.parents[2]/"S1_front3_recam199_20261211/queue/gpu.lock"
RUNS = HERE/"gpu_runs"
KEYS = {case:list(frames) for group,(cases,frames) in GROUPS.items() for case in cases}
STATIC = ("static_alpha","static_visible","static_rgb","static_contribution","environment",
          "other","rgb_linear","depth","alpha")

def path_for(value):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,62}",value),"Use a simple run name")
    folder=RUNS/value
    require(not RUNS.is_symlink() and not folder.is_symlink(),"Use a dedicated run folder")
    return folder

def identity(case,probe,hardware,previous):
    return dict(case=case,ready=sha(CHECKS/"ready.json"),hardware=hardware,probe=probe,
                container=Path("/proc/1/stat").read_text().split()[21],previous=previous)

def immutable(path,doc):
    if path.exists():
        require(read(path)==doc,"Existing input or output changed: "+str(path))
    else:
        save(path,doc)

def manifest(root,case,probe):
    binding=read(root/"binding.json")
    complete=read(root/"complete.json")
    require(binding["case"]==case and binding["probe"] is probe and complete["verified"]
            and complete["probe"] is probe and complete["binding"]==sha(root/"binding.json")
            and complete["checkpoint"]==MODEL and binding["ready"]==sha(CHECKS/"ready.json"),
            "Unverified native capture")
    for cam in CAM:
        folder=root/"native"/case/cam
        require(complete["receipts"][cam]==sha(folder/"complete.json"),"Changed receipt")
        rows=read(folder/"complete.json")["rows"]
        require([r["raw"] for r in rows]==(KEYS[case] if probe else list(range(199))),"Missing frame")
        for r in rows:
            entry=folder/("raw%03d"%r["raw"])
            require(r==read(entry/"receipt.json") and r["gold_error"]==0 and
                    all(Path(k).name==k and sha(entry/k)==v for k,v in r["files"].items()),"Invalid output")
    return sha(root/"complete.json")

def png(path,arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temp=path.with_suffix(".part")
        Image.fromarray(arr).save(temp,format="PNG",compress_level=2)
        temp.replace(path)
    with Image.open(path) as im:
        require(np.array_equal(np.asarray(im),arr),"PNG mismatch")
    return sha(path)

def owners(view):
    data={}
    for key in ("a3","a9","a20","a7"):
        tag=NAMES[key]
        y,x=np.where((view["owner"]==tag)&(view["alpha"]>.15))
        data[str(tag)]=dict(n=int(len(x)),box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None)
    return data

def frame(engine,case,i,k,op,entry):
    ref=engine.render(i,k)
    remove=op["delete"] is not None
    layers=remove and k!=0 and i in KEYS[case]
    view=engine.render(i,k,layers=layers,**op)
    require(ref["gold_max_error"]==0 and view["checkpoint"]==MODEL,"35K replay")
    require(view["timestamp"]==ref["timestamp"] and np.array_equal(view["K"],ref["K"])
            and np.array_equal(view["T_map_camera"][:3,:3],ref["T_map_camera"][:3,:3])
            and np.allclose(view["T_map_camera"][:3,3]-ref["T_map_camera"][:3,3],
                            op["ego_delta"],atol=1.e-8,rtol=0),"Camera drift")
    require(all(np.isfinite(view[x]).all() for x in ("rgb","depth","alpha","shadow")),"Nonfinite view")
    if not any(op["a9_delta"]) and not remove:
        require(np.array_equal(view["shadow"],ref["shadow"]),"Unexpected world shadow change")
    if remove:
        require(not (view["owner"]==NAMES["a3"]).any(),"Removed owner")
    if i in KEYS[case]:
        restored=engine.render(i,k)
        require(restored["gold_max_error"]==0 and all(np.array_equal(restored[x],ref[x])
                for x in ("rgb","owner","shadow")),"Edit persisted after restore")
    files={key+".png":png(entry/(key+".png"),arr) for key,arr in
           dict(base=ref["rgb"],native=view["rgb"],owner=view["owner"],base_owner=ref["owner"]).items()}
    if layers:
        require(view["closure_error"]<1e-5,"Visible contributions")
        files["static.png"]=png(entry/"static.png",gpu._display(view["static_rgb"]))
        path=entry/"layers.npz"
        if not path.exists():
            temp=entry/"layers.part.npz"
            np.savez_compressed(temp,**{n:view[n] for n in STATIC})
            temp.replace(path)
        with np.load(path,allow_pickle=False) as data:
            require(all(np.isfinite(data[n]).all() and np.array_equal(data[n],view[n])
                        for n in STATIC),"Layer mismatch")
        files[path.name]=sha(path)
    def digest(v):
        return hashlib.sha256(v["rgb"].tobytes()).hexdigest()
    row=dict(raw=i,edit=dict(actor="a3",remove=True) if remove else op,exposure=view["timestamp"],
             gold_error=ref["gold_max_error"],rgb=digest(view),base=digest(ref),
             source=owners(ref),target=owners(view),camera=view["T_map_camera"].tolist(),K=view["K"].tolist(),
             changed=int(np.any(ref["rgb"]!=view["rgb"],axis=-1).sum()),files=files,
             shadow_effect=int(np.count_nonzero(ref["shadow"]!=view["shadow"])),closure=view.get("closure_error"))
    if not remove and not any(op["a9_delta"]+op["ego_delta"]):
        require(row["changed"]==0,"Changed original exposure")
    immutable(entry/"receipt.json",row)
    return row

def capture(engine,root,plans,case,probe):
    pins=sha(root/"binding.json")
    receipts={}
    for k in (1,2,0):
        cam=CAM[k]
        folder=root/"native"/case/cam
        meta=dict(case=case,camera=cam,checkpoint=MODEL,probe=probe,pins=pins)
        immutable(folder/"binding.json",meta)
        rows=[]
        for i in (KEYS[case] if probe else range(199)):
            entry=folder/("raw%03d"%i)
            marker=entry/"receipt.json"
            op=edit(plans,case,i)
            if marker.exists():
                row=read(marker)
                require(row["raw"]==i and row["gold_error"]==0 and
                        row["edit"]==(dict(actor="a3",remove=True) if op["delete"] else op)
                        and all(Path(n).name==n and sha(entry/n)==v for n,v in row["files"].items()),
                        "Invalid recovery point. Use a new run name.")
            else:
                row=frame(engine,case,i,k,op,entry)
            rows.append(row)
            if probe or i%25==0:
                print(case,cam,i,row["changed"],flush=True)
        immutable(folder/"complete.json",dict(meta,rows=rows,training=0))
        receipts[cam]=sha(folder/"complete.json")
    immutable(root/"complete.json",dict(case=case,verified=True,probe=probe,checkpoint=MODEL,
              binding=pins,receipts=receipts,training=0,images=3*(len(KEYS[case]) if probe else 199)))

def run(args):
    require(__debug__ and os.name=="posix","Use the remote Linux runtime without -O")
    root=path_for(args.name)
    case=args.case
    if args.phase=="verify":
        print(manifest(root,case,read(root/"binding.json")["probe"]))
        return
    probe=args.phase=="probe"
    require((probe and not args.reviewed_probe) or (not probe and args.reviewed_probe),
            "Full sequences require a verified, reviewed native probe")
    from ready import verify
    verify()
    plans=load()
    with LEASE.open("rb") as f:
        q.lock(f)
        hardware=q.device(idle=True)
        require(shutil.disk_usage(HERE).free>10<<30,"Insufficient disk space")
        prior=None
        if not probe:
            src=path_for(args.reviewed_probe)
            require(src!=root,"Separate probe and full captures")
            prior=manifest(src,case,True)
        immutable(root/"binding.json",identity(case,probe,hardware,prior))
        save(root/"status.json",dict(state="rendering",pid=os.getpid(),started=time.time()))
        try:
            capture(adapter.Adapter(),root,plans,case,probe)
            h=manifest(root,case,probe)
        except BaseException as exc:
            save(root/"status.json",dict(state="failed",error=type(exc).__name__,reason=str(exc)[-800:]))
            raise
        save(root/"status.json",dict(state="native_verified",receipt=h,finished=time.time()))
        print("verified",h)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("probe","full","verify"))
    p.add_argument("case",choices=tuple(KEYS))
    p.add_argument("name")
    p.add_argument("--reviewed-probe",metavar="NAME")
    run(p.parse_args())
