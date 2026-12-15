"""Same-pixel crops for lamp displacement and a10 appearance, using 35K as geometry only."""
import numpy as np
from PIL import Image
import lateral_assess as shaft
import lateral_eval as ev
from quick_calibration import inputs,ROLES
from tri_run import HERE,sha,read,save,require,MODEL
def compare(root):
    tests=read(root/"complete.json")
    require(tests["checkpoint"]==MODEL and len(tests["rows"])==20,"Incomplete")
    comp=HERE/"quick_qwen01/composite/complete.json"
    all_rows=read(comp)["rows"]
    out=dict(test=sha(root/"complete.json"),composite=sha(comp),code=sha(__file__),actor={},shaft={})
    for i in (58,145):
        row,=[r for r in all_rows if r["raw"]==i]
        cases=inputs(i,row["source"])
        rec={r["role"]:r for r in tests["rows"] if r["raw"]==i}
        x,y,w,h=rec["reference"]["box"]
        crop=np.s_[y:y+h,x:x+w]
        data={key:ev.rgb(r)[crop] for key,r in dict(photo=cases["reference"]["source"],unshifted35K=cases["reference"]["condition"],
            target35K=cases["native"]["condition"],input_qwen=cases["qwen"]["source"],input_warp=cases["warp"]["source"]).items()}
        for name in ROLES:
            f=root/name/f"raw{i:03d}.png"
            require(sha(f)==rec[name]["sha256"] and rec[name]["box"]==[x,y,w,h] and
                    [cases[name][k]["rgb_sha256"] for k in ("source","condition")]==rec[name]["inputs"],"Mismatched crop")
            data[name]=np.asarray(Image.open(f))
        if i==58:
            previous=shaft.Y
            try:
                shaft.Y=np.arange(4,h-4)
                tracking={key:shaft.tracks(img,155-x) for key,img in data.items()}
                positions={key:track[0] for key,track in tracking.items()}
            finally:shaft.Y=previous
            ref=positions["photo"]
            nominal=positions["target35K"]-positions["unshifted35K"]
            valid=np.isfinite(nominal+ref)&(abs(nominal)>4)
            median=lambda v:shaft.rnd(np.median(v)) if len(v) else None
            out["target_dx_px"]=median(nominal[valid])
            for name,p in positions.items():
                k=valid&np.isfinite(p)
                dx=(p-ref)[k]
                out["shaft"][name]=dict(rows=int(k.sum()),dx=median(dx),retained=median(dx/nominal[k]),
                    axis_error=median(abs(p[k]-positions["target35K"][k])),width=median(tracking[name][1][k]))
        else:
            folder=HERE/"gpu_runs/right025_full01/native/right025/front_left/raw145"
            metadata=read(folder/"receipt.json")
            scene=ev.Scene("right025")
            scene.calibration(i,"front_left",metadata)
            mask=ev.processed(ev.png(folder/"owner.png",metadata["files"]["owner.png"],True,ev.NATIVE),True)[crop]==scene.owner_ids["a10"]
            for name,img in data.items():out["actor"][name]=ev.actor(img,data["photo"],mask)
    save(root/"measurement.json",out)
    print(out["target_dx_px"],out["shaft"])
    print({k:(v["mae"],v["cyan"]) for k,v in out["actor"].items()})
if __name__=="__main__":compare(HERE/"quick06")
