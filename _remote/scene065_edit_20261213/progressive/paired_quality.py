"""Measure image changes on already visible surfaces, separately from a3 identity checks."""
import json
from pathlib import Path
from PIL import Image
import numpy as np
from schedule import sha, CHECKS, require, MODEL
from line_audit import WEIGHTS

def measure(x,y,z):
    # Compare identical neighborhoods before and after native deletion.
    valid=np.all(x==y,axis=2)
    stable=np.lib.stride_tricks.sliding_window_view(np.pad(valid,2,mode="edge"),(5,5)).all(axis=(-2,-1))
    low=np.indices(stable.shape)[0]>=240
    base=y@WEIGHTS
    generated=z@WEIGHTS
    delta=generated-base
    change=np.abs(z.astype(np.int16)-y)
    def detail(mask):
        if not np.any(mask):
            return dict(pixels=0)
        return dict(pixels=int(mask.sum()),rgb_mae=round(float(change[mask].mean()),4),
                    luma_mae=round(float(abs(delta[mask]).mean()),4),
                    luma_gain_over_30=int((delta[mask]>30).sum()),
                    luma_loss_over_30=int((delta[mask]<-30).sum()))
    return dict(unchanged_neighborhood=detail(stable),bottom_quarter_stable=detail(low & stable),
                native_edit=detail(~valid))

def report():
    out=CHECKS.parent/"gpu"
    src=out/"checks/a3_pair.json"
    doc=json.loads(src.read_bytes())
    require(doc["all_pairs_complete"] and doc["verified"] and doc["checkpoint"]==MODEL
            and doc["qwen_pairs"]==[70,80,90] and doc["qwen_calls"]==doc["cold_calls"]==6,"Missing pair")
    def img(name,expected):
        file=out/"media"/name
        require(file.name==name and sha(file)==expected,"Mismatched image")
        with Image.open(file) as im:
            require(im.size==(480,320) and im.mode=="RGB","Wrong size")
            return np.asarray(im)
    rows=[]
    forward=restore=0.
    for pair in doc["pairs"]:
        i=pair["raw"]
        for cam in ("front","front_right"):
            r=pair[cam]
            q=r["qwen"]
            suffix=f"{cam}_{i:03d}.png"
            before=img("log_"+suffix,r["log_sha256"])
            native=img("delete_a3_"+suffix,r["native_sha256"])
            result=img(q["file"],q["sha256"])
            data=measure(before,native,result)
            require(data["native_edit"]["pixels"]==r["changed"] and r["a3_pixels"]==0,"Changed native capture")
            forward+=q["seconds"]
            restore+=q["cold_seconds"]
            rows.append(dict(raw=i,camera=cam,log_a3_pixels=r["log_a3_pixels"],**data))
    return dict(verified=True,probe_source=sha(src),script=sha(__file__),checkpoint=MODEL,metrics=rows,
                first_seconds=round(forward,3),cold_seconds=round(restore,3),training=0,human_verdict=None)

if __name__=="__main__":
    result=report()
    (CHECKS.parent/"gpu/checks/paired_quality.json").write_bytes((json.dumps(result,indent=1,allow_nan=False)+"\n").encode())
    print("seconds",result["first_seconds"],result["cold_seconds"])
    for r in result["metrics"]:
        print(r["raw"],r["camera"],r["log_a3_pixels"],r["bottom_quarter_stable"])
