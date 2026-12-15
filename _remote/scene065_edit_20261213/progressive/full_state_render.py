"""35K CPU coverage beyond R01/R02. Run after full_state_cpu.py audit.

The retained output consists of state / layer digests, not image assets.
All cameras use a single packet per case and time. Only summary.json is portable.
"""
from pathlib import Path
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np

import full_state as f
import full_state_cpu as cpu
from full_state import CAM,HERE,read,sha,digest,require
from full_state_cases import Plans,PINS
from scene import overlap


def raw_list(key,spec):
    if key in ("delete_a9","delete_a7"):return list(range(199))
    if key=="log":return []
    if key=="steer060":return [2,19,32,51,91]
    if key=="restore_a9":return [59,60,100,101,198]
    if key.startswith("stop"):return [10,62,108,198]
    return dict(R03=[10,62,108,198],R04=[20,58,96,198],R05=[35,70,105],
                R07=[10,28,41,50,198],R08=[130,131,160,198],R09=[80,120,145,198],
                R10=[132,140,150,165,198],R11=[10,30,80,145,198],R12=[132,140,150,165,198],
                R13=[58,70,80,90,100,145,198],R14=[35,66,70,90,101,105])[spec["id"]]


def archived(p):
    path=f.na.ROOT/"plan.json"
    require(sha(path)=="d5f8c3c93a4d2ae7793747bd7b03332f49666c3d86c74ad41d7e93bec4324373",
            "Archived raw070 plan changed")
    data=read(path)
    e4=[r for r in data["records"] if r["group"]=="E4" and r["key"].startswith("E4_")]
    require([r["key"] for r in e4]==[f"E4_{i:03d}" for i in range(121)]
            and data["source"]["anchor_raw"]==70,"Wrong queue fixture")
    series={a:[] for a in ("a20","a9")}
    gaps=[]
    for i,r in enumerate(e4):
        req=p.s.request(70)
        for a in series:
            T=r["request"]["actors"][a]["pose"]
            req["actors"][a]=f.controlled(T)
            orig=np.asarray(e4[0]["request"]["actors"][a]["pose"])
            series[a].append(float(np.linalg.norm(np.asarray(T)[:3,3]-orig[:3,3])))
        q=p.s.compile(req).read()["actors"]
        gap=-overlap(q["a9"],q["a20"])
        require(abs(gap-r["gap_m"])<.0001 and abs(r["request"]["timestamp"]-i*.1)<1e-6,
                "Archived queue gap or clock drift")
        gaps.append(gap)
    return dict(plan_sha256=sha(path),anchor_raw=70,steps=len(gaps),gap_min_m=min(gaps),
        first_step={a:next(i for i,v in enumerate(ts) if v>1e-5) for a,ts in series.items()},
        advance_m={a:ts[-1] for a,ts in series.items()},replay_sha256=digest([series,gaps]))


def worker(root,k,inputs,proof):
    s=f.Scene()
    rig=cpu.Rig(s,k,root)
    cam=CAM[k]
    ref=HERE/"audit"/(cam+".json")
    require(sha(ref)==proof["cameras"][cam]["layer_trace_sha256"],"Baseline hashes")
    baseline=read(ref)
    out={}
    for key,requests in inputs.items():
        rows=[]
        for i,packet_sha in requests:
            state=read(root/key/f"{i:03d}.json")
            require(i==state["raw"] and digest(state)==packet_sha,"State drift")
            log=baseline[i]["control"]
            result=rig.query(state)
            changed=result["layers"]["rgb"]!=log["layers"]["rgb"]
            if not state["anchor_edits"] and not state["deleted"]:
                require(result==log,"Return to log mismatch")
            for actor in state["deleted"]:require(result["owners"][actor]==0,"Absent owner")
            counts={a:[log["owners"][a],result["owners"][a]] for a in ("a9","a20","a7","a13","a2","a3")}
            rows.append(dict(raw=i,state=packet_sha,layers=result["layers"],changed=changed,owners=counts,
                             shadow_changed=result["layers"]["shadow"]!=log["layers"]["shadow"]))
        out[key]=rows
        if len(rows)>100:print(cam,key,len(rows),time.strftime("%T"),flush=True)
    cpu.put(root/(cam+".json"),out)
    return out


def run():
    start=time.monotonic()
    proof=read(HERE/"audit/summary.json")
    require(proof["binding"]==cpu.binding() and proof["verified"] and proof["compared_cpu_frames"]==597,
            "Finish and verify R01/R02 first")
    p=Plans()
    old=archived(p)
    root=HERE/"cases"
    root.mkdir(exist_ok=False)
    inputs={}
    returns={}
    for key,spec in p.cases.items():
        indices=raw_list(key,spec)
        if not indices:continue
        inputs[key]=[]
        returns[key]=[]
        for i in indices:
            packet=p.commit(key,i)
            state=packet.read()
            if not state["anchor_edits"] and not state["deleted"]:returns[key].append(i)
            cpu.put(root/key/f"{i:03d}.json",state)
            inputs[key].append((i,packet.sha256))
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(worker,root,k,inputs,proof) for k in range(3)]
        data={cam:future.result() for cam,future in zip(CAM,futures)}
    summaries={}
    for key,rr in inputs.items():
        x=dict(id=p.cases[key]["id"],frames_per_camera=len(rr),raw="0-198" if len(rr)==199 else
               [i for i,h in rr],equal_log_raw=returns[key],states_sha256=digest(rr),cameras={})
        for cam,runs in data.items():
            rows=runs[key]
            require([(r["raw"],r["state"]) for r in rows]==rr,"Asynchronous input")
            a=dict(rgb_sha256=digest([r["layers"]["rgb"] for r in rows]),
                rgb_changed=sum(r["changed"] for r in rows),shadow_changed=sum(r["shadow_changed"] for r in rows))
            if key.startswith("delete_"):
                target=key.split("_")[-1]
                a.update(target_after_px=sum(r["owners"][target][1] for r in rows),
                         target_before_px=sum(r["owners"][target][0] for r in rows))
                for actor in ["a20"] if target=="a9" else ["a13","a2"] if target=="a7" else []:
                    diffs=[r["owners"][actor][1]-r["owners"][actor][0] for r in rows]
                    a[actor]=dict(gained=sum(d>0 for d in diffs),peak_gain_px=max(diffs),
                                  visible=sum(r["owners"][actor][1]>0 for r in rows))
            if key.startswith(("a3_","a20_","a9_")):
                target=key.split("_")[0]
                a["target_px"]=[r["owners"][target][1] for r in rows]
            x["cameras"][cam]=a
        summaries[key]=x
    doc=dict(schema="scene065.full_state_render.v1",verified=True,source=p.s.pin,inputs=PINS,
        run_dir=str(root),binding=sha(HERE/"audit/summary.json"),archived_E4=old,cases=summaries,
        code={r.name:sha(r) for r in (Path(__file__),HERE/"full_state_cases.py")},
        traces={cam:sha(root/(cam+".json")) for cam in CAM},queries=3*sum(map(len,inputs.values())),
        elapsed_s=time.monotonic()-start,visual_acceptance=None,recam=False,gpu_queries=0)
    cpu.put(root/"summary.json",doc)
    print("Verified CPU",doc["queries"],doc["elapsed_s"],sha(root/"summary.json"),flush=True)


if __name__=="__main__":run()
