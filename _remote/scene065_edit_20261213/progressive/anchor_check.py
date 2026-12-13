"""Match current raw070 to prior GPU renders before using archived per-pixel attribution."""
import argparse, sys
import numpy as np
from PIL import Image
from schedule import HERE,CHECKS,MODEL,CAM,require,sha,name
sys.path.insert(0,str(HERE.parent))
from scene import read,save,NAMES

ANCHOR=HERE.parent/"gpu_runs/scene065_02/stages/probe/1797099958646907542/out"

def audit(k):
    cam=CAM[k]
    old=read(ANCHOR/"complete.json")
    require(old["checkpoint"]==MODEL and old["restored"] and old["anchor_raw"]==70 and
            old["owner_codes"]["a3"]==NAMES["a3"],"Unexpected archived probe")
    fresh=read(CHECKS/f"cpu_{k}.json")
    rows={r["file"]:r for r in fresh["rows"]}
    metrics={}
    for key,prior in (("log","base"),("delete_a3","delete_a3")):
        root=ANCHOR/prior
        doc=read(root/"receipt.json")
        require(sha(root/"receipt.json")==old["receipts"][prior] and doc["checkpoint"]==MODEL
                and doc["anchor_raw"]==70 and doc["request"]["ego_pose"] is None
                and doc["request"]["actors"]==({} if key=="log" else {"a3":{"active":False}}),
                "Wrong anchor intervention")
        def item(suffix):
            path=root/(cam+"_"+suffix)
            require(sha(path)==doc["files"][path.name],"Changed prior")
            return path
        png=HERE/"media"/name(key,70,k)
        require(sha(png)==rows[png.name]["sha256"],"Changed preview")
        with Image.open(png) as a,Image.open(item("native.png")) as b:
            image=np.array(b.convert("RGB"))
            err=np.abs(np.array(a,dtype=float)-image)
            metrics[key+"_mae"]=float(err.mean())
            require(err.mean()<.12 and np.percentile(err,99.9)<=6,"Prior not aligned")
        with np.load(item("geometry.npz"),allow_pickle=False) as geom:
            owner=geom["owner"]
            if key=="log":
                mask=owner==NAMES["a3"]
            else:
                require(not (owner==NAMES["a3"]).any(),"Retained owner")
                alpha=geom["alpha"]
    with np.load(item("layers.npz"),allow_pickle=False) as parts:
        require(not parts["a3_visible"].any(),"Deleted visible contribution")
        static=parts["static_visible"]
        require(np.max(static-alpha)<1e-5,"Static weight above total")
        dark=mask & (image.mean(-1)<50)
        for key,region in [("former_a3",mask),("dark_subset",dark)]:
            n=int(region.sum())
            metrics[key]=dict(pixels=n,dominant_static=int((owner[region]==0).sum()),
                             static_fraction=float(static[region].sum()/alpha[region].sum()) if n else None)
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera",choices=CAM)
    args=p.parse_args()
    if args.camera:
        print(audit(CAM.index(args.camera)))
    else:
        doc=dict(checkpoint=MODEL,raw=70,prior_receipt=sha(ANCHOR/"complete.json"),code=sha(__file__),
                 mask="old GPU owner a3 before deletion",dark="mean RGB < 50/255 after deletion",
                 static_fraction="sum of visible static alpha / sum of all alpha in masked pixels after deletion",
                 cameras={c:audit(i) for i,c in enumerate(CAM)})
        save(CHECKS/"anchor.json",doc)
        print(doc)
