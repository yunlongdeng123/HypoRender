"""Evaluate all 199 positions in every P0/P1 state branch against an independent CPU baseline.

Run under full_state02 after the bidirectional/recovery gate, CPU only. Cache only
identical render queries. Retain per-frame layer hashes on the server, no media.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import os,time,multiprocessing
from pathlib import Path
from full_state import CAM,MODEL,HERE,Scene,sha,read,require,digest
from full_state_cases import Plans
import full_state_cpu as cpu

ROOT=HERE/"grid01"
def pin():
    base=read(HERE/"audit/summary.json")
    require(cpu.binding()==base["binding"] and base["verified"] and
            base["compared_cpu_frames"]==597,"Unverified engine")
    return base

def save(path,obj):
    if path.exists():require(read(path)==obj,"Changed evidence "+str(path))
    else:cpu.put(path,obj)

def worker(k,pipe):
    cam=CAM[k]
    s=Scene()
    rig=cpu.Rig(s,k,ROOT)
    ref=HERE/"audit"/(cam+".json")
    require(sha(ref)==pin()["cameras"][cam]["layer_trace_sha256"],"Baseline changed")
    baseline=read(ref)
    cache={}
    calls=0
    out={}
    while True:
        batch=pipe.get()
        if batch is None:break
        key,states=batch
        rows=[]
        before=calls
        for i,state in enumerate(states):
            require(state["raw"]==i and state["timestamp_us"]==s.stamps[i] and
                    state["scene_sha256"]==s.identity,"Wrong packet")
            log=baseline[i]["control"]
            footprint=digest([state[k] for k in ("scene_sha256","raw","timestamp_us","anchor_edits","deleted","views")])
            if footprint in cache:y=cache[footprint]
            else:
                y=rig.query(state)
                calls+=1
                cache[footprint]=y
            if not state["anchor_edits"] and not state["deleted"]:require(y==log,"Incorrect restoration")
            for actor in state["deleted"]:require(y["owners"][actor]==0,"Deleted ownership")
            rows.append(dict(raw=i,packet=digest(state),query=footprint,observed=y,
                    changed=[t for t,h in y["layers"].items() if h!=log["layers"][t]]))
        output=ROOT/cam/(key+".json")
        save(output,rows)
        changes={t:[r["raw"] for r in rows if t in r["changed"]] for t in ("rgb","depth","owner","shadow","alpha")}
        stats={t:[len(ids),ids[0] if ids else None,ids[-1] if ids else None] for t,ids in changes.items()}
        out[key]=dict(trace=sha(output),calls=calls-before,frames=len(rows),state_sha=digest([r["packet"] for r in rows]),
               changes=stats,max_pose_error=max(r["observed"]["pose_error"] for r in rows))
        print(cam,key,len(rows),calls-before,stats["rgb"],time.strftime("%T"),flush=True)
    return out

def main():
    cpu.cpu()
    ROOT.mkdir(exist_ok=True)
    p=Plans()
    binding=pin()
    previous=read(HERE/"cases/summary.json")
    require(previous["verified"],"Missing sparse screen")
    groups=sorted(p.cases,key=lambda k:(p.cases[k]["id"],k))
    code={f:sha(HERE/f) for f in ["full_state.py","full_state_cpu.py","full_state_cases.py","full_state_grid.py"]}
    save(ROOT/"binding.json",dict(sha=sha(HERE/"cases/summary.json"),code=code,checkpoint=MODEL,keys=groups))
    ctx=multiprocessing.get_context("spawn")
    charts={}
    with ctx.Manager() as mgr, ProcessPoolExecutor(max_workers=3,mp_context=ctx) as ex:
        pipes=[mgr.Queue(maxsize=2) for c in CAM]
        futures=[ex.submit(worker,k,pipe) for k,pipe in enumerate(pipes)]
        try:
            for key in groups:
                packets=[p.commit(key,i).read() for i in range(199)]
                charts[key]=dict(id=p.cases[key]["id"],states=digest([digest(x) for x in packets]),
                                 unedited=sum(not x["anchor_edits"] and not x["deleted"] for x in packets))
                for f,pipe in zip(futures,pipes):
                    if f.done():f.result()
                    pipe.put((key,packets),timeout=240)
        finally:
            for f,pipe in zip(futures,pipes):
                if not f.done():pipe.put(None,timeout=240)
        cams={cam:f.result() for cam,f in zip(CAM,futures)}
    for key,row in charts.items():
        q={cam:results[key] for cam,results in cams.items()}
        require(all(x["state_sha"]==row["states"] and x["frames"]==199 for x in q.values()),"Asynchronous cameras")
        row.update(cameras=q)
    calls=sum(x["calls"] for c in cams.values() for x in c.values())
    out=dict(verified=True,source="S1 35K CPU",checkpoint=MODEL,frames=199,branches=len(groups),camera_order=list(CAM),
             query_count=597*len(groups),distinct_camera_calls=calls,recam=False,training=0,code=code,cases=charts,
             changes="Each layer records count, first and last raw differing from the original CPU render",
             coverage="One render per unique frame, camera pose, actor transforms and presence. Reuse exact matching native queries only.")
    save(ROOT/"summary.json",out)
    print("OK",len(groups),calls,sha(ROOT/"summary.json"),flush=True)

if __name__=="__main__":main()
