"""Serial, single-factor S1 collection. No sampling, no boot or power actions."""
from pathlib import Path
import argparse, os, shutil, time
import numpy as np
from PIL import Image
import capture as c
import ready
from schedule import CAM, MODEL, GROUPS, HERE, CHECKS, load, require, sha, name
from scene import NAMES, read, save

def preview(case, root):
    """Engineering check against CPU rerender. Never substitutes for appearance review."""
    sample={r["file"]:r for r in read(CHECKS/"preview.json")["rows"]}
    out=[]
    for k,cam in enumerate(CAM):
        folder=root/"native"/case/cam
        for row in read(folder/"complete.json")["rows"]:
            i=row["raw"]
            if i not in c.KEYS[case]:
                continue
            cpu=sample[name(case,i,k)]
            f=HERE/"media"/cpu["file"]
            path=folder/f"raw{i:03d}"/"native.png"
            require(sha(f)==cpu["sha256"] and sha(path)==row["files"]["native.png"],"Changed render")
            with Image.open(f) as a,Image.open(path) as b:
                err=np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b))
            mae=float(err.mean())
            tail=float(np.percentile(err,99.9))
            require(mae<.12 and tail<=6,(case,cam,i,mae,tail))
            if case=="delete_a3":
                require(row["target"][str(NAMES["a3"])]["n"]==0,"Retained a3")
            if case.startswith("creep") and i>=160 and k==1:
                tag=str(NAMES["a9"])
                require(0<row["target"][tag]["n"]<row["source"][tag]["n"],"a9 size")
            out.append(dict(raw=i,cam=cam,mae=mae,p999=tail,max_error=int(err.max()),changed=row["changed"]))
    require(len(out)==3*len(c.KEYS[case]),"Missing probe")
    return dict(rows=out,receipt=sha(root/"complete.json"),compared=len(out),max_mae=max(x["mae"] for x in out),
                checkpoint=MODEL,case=case,verified=True,code=sha(__file__),human_verdict=None)

def run(keys,phase):
    require(__debug__ and keys and len(set(keys))==len(keys),"Invalid batch")
    plans=load()
    ready.verify()
    engine=None
    with c.LEASE.open("rb") as lease:
        c.q.lock(lease)
        hardware=c.q.device(idle=True)
        for key in keys:
            for mode in (["probe","full"] if phase=="both" else [phase]):
                probe=mode=="probe"
                root=c.path_for(key+"_"+mode+"01")
                prior=None
                if not probe:
                    src=c.path_for(key+"_probe01")
                    prior=c.manifest(src,key,True)
                    evidence=preview(key,src)
                    require(evidence["verified"] and evidence["receipt"]==prior,"Probe mismatch")
                c.immutable(root/"binding.json",c.identity(key,probe,hardware,prior))
                require(shutil.disk_usage(HERE).free>10<<30,"Disk headroom")
                if not (root/"complete.json").is_file():
                    save(root/"status.json",dict(state="rendering",started=time.time(),pid=os.getpid()))
                    try:
                        if engine is None:
                            engine=c.adapter.Adapter()
                        c.capture(engine,root,plans,key,probe)
                    except BaseException as e:
                        save(root/"status.json",dict(state="failed",reason=str(e)[-800:]))
                        raise
                c.manifest(root,key,probe)
                metrics=preview(key,root)
                c.immutable(root/"comparison.json",metrics)
                save(root/"status.json",dict(state="native_verified",receipt=metrics["receipt"],finished=time.time()))
                print("VERIFIED",root.name,metrics["max_mae"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["probe","both","full","check"])
    p.add_argument("cases",nargs="+",choices=tuple(c.KEYS))
    args=p.parse_args()
    if args.phase=="check":
        for case in args.cases:
            for probe in (True,False):
                root=c.path_for(case+("_probe01" if probe else "_full01"))
                if (root/"complete.json").exists():
                    c.manifest(root,case,probe)
                    result=preview(case,root)
                    c.immutable(root/"comparison.json",result)
                    print(root.name,result["max_mae"])
    else:
        run(args.cases,args.phase)
