"""R21 CPU ablation. Use a separate progressive/full_counterNN folder.

One sensor intervention at a time, starting at raw070. The detector is an
explicit synthetic owner-to-box adapter. Its outputs alone reach the driver.
No learned vision, ReCam or physics changes driven by RGB.
"""
from pathlib import Path
import json
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
if not (HERE/"full_state.py").exists():sys.path.insert(0,str(HERE.parent/"full_state02"))
import full_state as f
from full_state import CAM,require,sha,digest,read,pack
from full_state_cases import Plans,footprints
from full_state_observation import Observation
import full_state_cpu as cpu

START,END=70,86
TARGETS=("a9","a3")


def sensor(batch):
    """Extract actual 35K native image digests and visible components before faults."""
    result={}
    for cam,v in batch["views"].items():
        rgb=v["rgb"]
        require(cpu.signature(rgb)==v["digests"]["rgb"],"RGB transport")
        detections={}
        for a in (*TARGETS,"a20"):
            y,x=np.nonzero(v["owner"]==f.NAMES[a])
            if len(x)>=32:
                detections[a]=[len(x),int(x.min()),int(y.min()),int(x.max()),int(y.max())]
        result[cam]=dict(rgb=v["digests"]["rgb"],exposure=v["timestamp_s"],boxes=detections)
    return result


def fault(samples,kind,target):
    dropped={"front" if target=="a9" else "front_right"} if kind=="single_camera" else (
        set(CAM) if kind=="all_cameras" else set())
    delivered={k:r["rgb"] for k,r in samples.items() if k not in dropped}
    visible={k:{a:box for a,box in r["boxes"].items() if kind!="mask" or a!=target}
             for k,r in samples.items() if k not in dropped}
    return delivered,visible


def decision(memory,visible):
    """No world list, intervention reason or unmasked image is available here."""
    history=memory["history"]
    seen=sorted({a for r in visible.values() for a in r})
    counts={a:0 if a in seen else memory["missed"].get(a,0)+1 for a in TARGETS}
    tracked=[a for a in TARGETS if sum(a in row for row in history)>=2]
    reason=memory["latched"]
    if not visible:reason="all_cameras_absent"
    if not reason and any(counts[a]>=2 for a in tracked):reason="lost_two_observations"
    area=visible.get("front",{}).get("a9",[0])[0]
    decel=4. if reason=="all_cameras_absent" else 3.5 if reason else (
        2.8 if area>9000 else 1.4 if area>4000 else .45)
    return dict(history=(history+[seen])[-4:],missed=counts,latched=reason),-decel


def velocity(s,i):
    T=np.asarray(s.base[i-1]["ego"])
    dt=(s.stamps[i]-s.stamps[i-1])*1e-6
    u=T[:2,0]/np.linalg.norm(T[:2,0])
    return float((np.asarray(s.base[i]["ego"])[:2,3]-T[:2,3])@u/dt)


def physical(w,target):
    boxes=footprints(w)
    actors=sorted(set(boxes)-{"ego"})
    sat=f.na.g.sat(np.asarray(boxes["ego"]),np.asarray([boxes[a] for a in actors]))
    q=boxes.get(target)
    return dict(on_scene=target in w["actors"],collision_candidate=target in actors,
                footprint_m2=0. if q is None else q[3]*q[4],occupied=target in boxes,
                roster_sha=digest(actors),occupancy_sha=digest(boxes),
                nearest=actors[int(sat.argmin())],min_sat_m=float(sat.min()),
                contacts=[a for a,v in zip(actors,sat) if v<=0.])


def run():
    p=Plans()
    s=p.s
    cpu.cpu()
    results={}
    cache={}
    with Observation(s) as io:
        def render(c):
            if c.sha256 not in cache:cache[c.sha256]=sensor(io.render(c))
            return cache[c.sha256]
        history={"history":[],"missed":{},"latched":None}
        warm=f.Episode(s,"log")
        for i in range(START):
            c,_=warm.step()
            if i>=START-4:
                _,observed=fault(render(c),"base",None)
                history,_=decision(history,observed)
        require(all(set(TARGETS)<=set(r) for r in history["history"][-2:]),"Targets not both observed")
        initial=pack(dict(world=json.loads(warm.snapshot()),controller=history,offset=0.,speed=velocity(s,START)))

        def branch(kind,target):
            snap=json.loads(initial)
            episode=f.Episode.restore(s,pack(snap["world"]))
            require(episode.next==START and episode.snapshot()==warm.snapshot(),"Incorrect initial history")
            memory=snap["controller"]
            v,offset=snap["speed"],snap["offset"]
            records=[]
            for i in range(START,END+1):
                req=p.request("delete_"+target if kind=="world" else "log",i)
                if offset:req["actors"]["ego"]=f.controlled(f.shifted(s.base[i]["ego"],forward=offset))
                c=s.compile(req)
                raw=render(c)
                samples=render(p.commit("delete_"+target,i)) if kind=="visual_only" else raw
                delivered,visible=fault(samples,kind,target)
                memory,acc=decision(memory,visible)
                record=dict(raw=i,world=c.sha256,physics=physical(c.read(),target),
                    rendered={cam:r["rgb"] for cam,r in raw.items()},delivered=delivered,
                    detections_sha=digest(visible),tracked=memory["history"][-1],
                    target_views=[cam for cam,r in visible.items() if target in r],
                    speed=v,offset=offset,reason=memory["latched"],command=acc if v>0 else 0.)
                records.append(record)
                if kind=="visual_only" or i==END:break
                dt=(s.stamps[i+1]-s.stamps[i])*1e-6
                vn=max(0.,v+acc*dt)
                travel=.5*(v+vn)*min(dt,-v/acc)
                offset+=travel-velocity(s,i+1)*dt
                v=vn
            return records

        for target in TARGETS:
            branches={}
            for kind in ("base","world","mask","single_camera","all_cameras","visual_only"):
                rows=branch(kind,target)
                z=rows[0]
                if kind=="base":base=rows
                b=base[0]
                require(z["physics"]["on_scene"]==z["physics"]["collision_candidate"]==
                        z["physics"]["occupied"]==(z["physics"]["footprint_m2"]>0)==(kind!="world"),
                        "Physical isolation")
                if kind!="world":
                    require(z["world"]==b["world"] and z["physics"]==b["physics"]
                            and z["rendered"]==b["rendered"],"Sensor fault changed current world")
                else:
                    require(z["rendered"]!=b["rendered"] and not z["target_views"],"True removal")
                if kind=="mask":
                    require(z["delivered"]==b["delivered"] and z["detections_sha"]!=b["detections_sha"]
                            and target not in z["tracked"],"Mask leaked to RGB")
                if kind=="visual_only":
                    require(len(rows)==1 and z["delivered"]==branches["world"]["at_trigger"]["delivered"]
                            and target not in z["tracked"],"Fixed-state control")
                if kind in ("single_camera","all_cameras"):
                    require(len(z["delivered"])==(2 if kind=="single_camera" else 0)
                        and all(rgb==b["delivered"][k] for k,rgb in z["delivered"].items()),"Stream integrity")
                if kind!="visual_only":
                    require(all(r["physics"]["on_scene"]==(kind!="world") for r in rows),"World edit leaked")
                def change(key):
                    return next((r["raw"] for r,ref in zip(rows,base) if r[key]!=ref[key]),None)
                first_guard=next((r["raw"] for r in rows if r["reason"]),None)
                first_stop=next((r["raw"] for r in rows if r["speed"]==0.),None)
                if kind in ("mask","all_cameras"):
                    require(first_guard is not None and first_stop is not None,"Guard did not stop")
                branches[kind]=dict(at_trigger=z,observations=len(rows),history_sha=digest(rows),
                    first_guard=first_guard,first_stop=first_stop,
                    first_control_delta=None if kind=="visual_only" else change("command"),
                    first_ego_delta=change("offset"),final_ego_vs_base_m=rows[-1]["offset"]-base[len(rows)-1]["offset"],
                    min_sat_m=min(r["physics"]["min_sat_m"] for r in rows),
                    contacts=[[r["raw"],r["physics"]["contacts"]] for r in rows if r["physics"]["contacts"]],
                    input_sha=digest([r["delivered"] for r in rows]),
                    action_sha=None if kind=="visual_only" else digest([r["command"] for r in rows]))
                print("R21",target,kind,len(cache),first_guard,first_stop,flush=True)
            again=branch("mask",target)
            require(digest(again)==branches["mask"]["history_sha"],"Restore changed mask trajectory")
            results[target]=branches
    return dict(schema="scene065.full_counter_r21.v1",verified=True,scene=s.pin,code=sha(__file__),
        adapter=sha(Path(f.HERE)/"full_state_observation.py"),initial_sha=digest(initial),
        initial_speed_mps=velocity(s,START),window=[START,END],distinct_native_views=3*len(cache),
        intervention_raw=START,source="35K CPU owner-derived detections, no learned detector",
        protection="two missed observations for a tracked actor or all-camera loss; latched braking",
        retained="world unchanged by visual faults, command applied next timestamp, other traffic logged",
        fixed_visual_only=True,restored_mask_exact=True,results=results,recam=False,gpu_queries=0)


if __name__=="__main__":
    result=run()
    print("R21_RESULT",pack(result).decode(),flush=True)
