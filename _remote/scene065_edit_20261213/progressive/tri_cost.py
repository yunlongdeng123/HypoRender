"""Read-only frame equivalence, source protocol and historical capacity check."""
import hashlib
import json
from pathlib import Path
import subprocess
import statistics
import numpy as np

from schedule import HERE, MODEL, CAM, require, sha
from tri_observation import read, png, NATIVE
from tri_audit import processed

KEEP=HERE.parents[2]/"S1_front3_recam199_20261211"/"recam"
CANDIDATES={"creep10":("front_left","front_right"),"delete_a3":("front_left",)}


def main():
    inputs={}
    cases={}
    paths=sorted((HERE/"gpu_runs").glob("*_full*/complete.json"))
    for p in paths:
        if p.parent.name=="stop_back10_full01":
            continue
        d=read(p)
        name=d["case"]
        require(d["checkpoint"]==MODEL and name not in inputs,"Wrong native capture")
        views=inputs[name]={}
        record=cases[name]={}
        for c in CAM:
            r=read(p.parent/"native"/name/c/"complete.json",d["receipts"][c])["rows"]
            require([x["raw"] for x in r]==list(range(199)),"Native index")
            views[c]=r
            changed=[x["raw"] for x in r if x["rgb"]!=x["base"]]
            record[c]=dict(native_sha256=d["receipts"][c],changed=len(changed),
                first_last=([changed[0],changed[-1]] if changed else None),
                window_changes=[sum(st<=i<st+121 for i in changed) for st in [0,78]])
    require(len(cases)==10,"Incomplete input coverage")
    same=[]
    for name,cams in CANDIDATES.items():
        for c in cams:
            target,origin=inputs[name][c],inputs["creep05"][c]
            require(all(a["rgb"]==a["base"] and all(a[k]==b[k] for k in ("raw","rgb","camera","K","exposure"))
                    and all(a["files"][k]==b["files"][k] for k in ("native.png","owner.png"))
                    for a,b in zip(target,origin)),"Not identical")
            same.append(dict(case=name,camera=c,origin="creep05",identical=199))
    old=[]
    for c in CAM:
        data=inputs["creep05"][c]
        base=HERE/"gpu_runs/creep05_full01/native/creep05"/c
        for start in [0,78]:
            key=f"w{start:03d}_{start+120:03d}"
            cam="CAM_"+c.upper()
            metadata=KEEP/"pairs/keep"/cam/(key+".json")
            receipt=KEEP/"runs/keep"/cam/(key+"_steps50")/"complete.json"
            job=read(receipt)
            pair=read(metadata,job["identity"]["pair_sha256"])
            require(pair["checkpoint_sha256"]==MODEL and pair["camera"]==cam and
                    pair["raw_start"]==start and job["finite_model_outputs"]==50 and
                    job["identity"]["seed"]==0 and len(pair["rows"])==121,"Unexpected baseline")
            count=dict(source=0,condition=0)
            mae={k:[] for k in count}
            for i,item in enumerate(pair["rows"],start):
                r=data[i]
                arr=processed(png(base/f"raw{i:03d}"/"base.png",r["files"]["base.png"],size=NATIVE))
                for k in count:
                    img=png(item[k]["path"],item[k]["sha256"])
                    require(i==item["raw"] and hashlib.sha256(img.tobytes()).hexdigest()==item[k]["rgb_sha256"],
                            "Stale baseline")
                    count[k]+=int(np.array_equal(img,arr))
                    mae[k].append(float(np.mean(abs(img.astype("i2")-arr))))
            old.append(dict(camera=c,start=start,pair_sha256=sha(metadata),receipt_sha256=sha(receipt),
                            equal=count,mae={k:statistics.mean(v) for k,v in mae.items()}))
    calls=[row for p in (HERE/"gpu_runs/delete_a3_probe01").glob("q_*/predictions.json")
           for row in read(p)["completed"].values()]
    require(len(calls)==6 and all(r["steps"]==40 for r in calls),"Fixed-reference samples")
    current=read(HERE/"gpu_runs/creep05_full01/tri/front/stream.json")
    cap=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.total","--format=csv,noheader,nounits"]))
    q=max(r["peak_reserved_gib"] for r in calls)*1024
    v=max(w["peak_bytes"] for w in current["windows"])/2**20
    return dict(checkpoint=MODEL,verified=True,same_native=same,baseline=old,cases=cases,
                protocol="Compare saved actual/35K inputs with current unedited 35K/35K",
                qwen_samples=len(calls),qwen_mean_s=statistics.mean(x["seconds"] for x in calls),
                memory_mib=dict(qwen_peak_reserved=q,recam_peak_reserved=v,card=cap,excess=q+v-cap),
                concurrent_gpu_test=False,stream_gate="container + GPU + sampler + weights + input method")


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
