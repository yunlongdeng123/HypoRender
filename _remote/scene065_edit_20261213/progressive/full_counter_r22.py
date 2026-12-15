"""Causal RGB-only appearance and policy history check for the R22 creep pair.

On AutoDL run in progressive/full_counterNN next to the preserved full_state02.
No camera after the decision time is passed to a policy. ReCam files do not
enter this script; the independently audited offline control is metadata only.
"""
import copy
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
if not (HERE/"full_state.py").exists():sys.path.insert(0,str(HERE.parent/"full_state02"))
import full_state as f
from full_state import CAM,require,sha,digest,read,pack,PROG
from full_state_cases import Plans,footprints
from full_state_observation import Observation
import full_state_cpu as cpu
from tri_observation import png,NATIVE

CASES=("creep05","creep10")
MODES=("native","causal")
CONTROL="535a4e5dc4289d0d4dd17a44a0b7961ceea5fadc64374f4773acf1a58df47721"
START,ANCHOR,END=120,130,150


def rgb_hash(rgb):
    return {cam:cpu.signature(rgb[cam]) for cam in CAM}


class Driver:
    """Fixed-camera white-car centroid response, not a learned driving stack.

    Camera pixels, ego's own integrated speed and a deterministic, seeded
    photometric threshold are the only inputs. The latest six centroid
    samples define a short-term reference. No target boxes or owner masks.
    """
    def __init__(self,mode,start=0):
        require(mode in MODES,"Offline image path rejected")
        self.prev=None
        self.next=start
        self.history=[]
        self.v=0.
        self.command=0.
        self.mode=mode
        self.rng=np.random.default_rng(42)

    def snapshot(self):
        return dict(mode=self.mode,next=self.next,history=list(self.history),speed=self.v,
                    command=self.command,rng=self.rng.bit_generator.state,
                    previous=None if self.prev is None else rgb_hash(self.prev))

    def restore(self):
        """Independent buffer copies and random state, including prior RGB for causal filtering."""
        image=None if self.prev is None else {c:a.copy() for c,a in self.prev.items()}
        state=copy.deepcopy(self.snapshot())
        q=Driver(state["mode"],state["next"])
        q.prev=image
        q.history=state["history"]
        q.v=state["speed"]
        q.command=state["command"]
        q.rng.bit_generator.state=state["rng"]
        require(q.snapshot()==self.snapshot(),"Bad history restore")
        return q

    def step(self,i,rgb):
        require(i==self.next and set(rgb)==set(CAM) and all(a.shape==(320,480,3)
                and a.dtype==np.uint8 for a in rgb.values()),"Unexpected camera sample")
        self.next+=1
        if self.mode=="causal":
            shown=rgb if self.prev is None else {cam:
                ((3*rgb[cam].astype(np.uint16)+self.prev[cam]+2)//4).astype(np.uint8) for cam in CAM}
            self.prev={cam:rgb[cam].copy() for cam in CAM}
        else:shown=rgb
        # Use all three images to reject a blind or empty exposure.
        valid=all(float(np.std(a[::8,::8]))>2. for a in shown.values())
        threshold=self.rng.uniform(139.75,140.25)
        rear=shown["front"][188:320,180:330].min(axis=2)
        weights=np.clip(rear.astype(np.float64)-threshold,0.,90.).sum(axis=1)
        y=float(weights@np.arange(188,320)/weights.sum()) if weights.sum()>1000. else None
        before=self.history
        if not valid or y is None:
            cmd=-1.25
            self.history=[]
        else:
            drift=(sum(before)/len(before)-y) if before else 0.
            cmd=1.25*float(np.tanh(.20*drift-.90*self.v))
            self.history=(before+[y])[-6:]
        self.command=cmd
        return dict(raw=i,inputs=rgb_hash(shown),history=digest(self.snapshot()),
                    centroid=y,command_mps2=cmd,speed_mps=self.v)

    def integrate(self,dt):
        require(.099<dt<.101,"Bad clock")
        v0=self.v
        self.v=max(0.,v0+self.command*dt)
        dur=dt if v0+self.command*dt>=0. else -v0/self.command
        return .5*(v0+self.v)*dur


def first(a,b,key):
    require(len(a)==len(b) and [r["raw"] for r in a]==[r["raw"] for r in b],"Unsynchronized")
    return next((u["raw"] for u,v in zip(a,b) if u[key]!=v[key]),None)


def compare(a,b):
    names=["world","native","inputs","history","command_mps2","speed_mps"]
    if "ego" in a[0]:names.append("ego")
    if "ego" in a[0]:
        require(a[0]["raw"]==b[0]["raw"]==START and a[-1]["raw"]==END,"Feedback coverage")
    else:require(a[0]["raw"]==0 and a[-1]["raw"]==198,"Archive coverage")
    out={k:first(a,b,k) for k in names}
    require(all(out[k]==131 for k in ("world","native","inputs")) and
            all(t is None or t>ANCHOR for t in out.values()),"Future information in causal path")
    prefix=lambda rows:[v for v in rows if v["raw"]<=ANCHOR]
    require(prefix(a)==prefix(b),"Pre-action trajectory changed")
    return dict(first_difference=out,common_through_raw=ANCHOR,identical_steps=len(prefix(a)),
                prefix_sha256=digest(prefix(a)),trajectories=[digest(u) for u in (a,b)],
                input_sha256=[digest([r["inputs"] for r in u]) for u in (a,b)],
                action_sha256=[digest([r["command_mps2"] for r in u]) for u in (a,b)],
                max_command_delta=max(abs(x["command_mps2"]-y["command_mps2"]) for x,y in zip(a,b)))


def calibrated(p,key):
    d=PROG/"gpu_runs"/(key+"_full01")
    roots,rows,pins={},{},{}
    for c in CAM:
        stream=read(d/"tri"/c/"stream.json")
        base=d/"native"/key/c
        require(stream["verified"] and stream["checkpoint"]==f.MODEL and stream["frames"]==199
                and sha(base/"complete.json")==stream["native_sha256"],"Unverified native sequence")
        pins[c]=stream["native_sha256"]
        roots[c]=base
        rows[c]=read(base/"complete.json")["rows"]
    def input_at(i):
        imgs={}
        state=p.commit(key,i)
        doc=state.read()
        for c in CAM:
            r=rows[c][i]
            require(i==r["raw"] and np.allclose(r["camera"],doc["views"][c]["T_map_camera"],
                    atol=1e-6,rtol=0) and np.allclose(r["K"],doc["views"][c]["K"],atol=1e-5,rtol=0),
                    "Exposure or rig changed")
            require(r["edit"]["a9_delta"]==p.presets[key][i]["a9_delta_map_m"] and
                    r["edit"]["ego_delta"]==[0.,0.,0.] and r["edit"]["delete"] is None and
                    r["exposure"]==doc["views"][c]["model_time"],"Wrong intervention or clock")
            a=png(roots[c]/f"raw{i:03d}"/"native.png",r["files"]["native.png"],size=NATIVE)
            require(cpu.signature(a)==r["rgb"],"Native pixels changed")
            imgs[c]=a
        return state.sha256,imgs
    return input_at,pins


def archive(p,key,control):
    at,pins=calibrated(p,key)
    result={}
    def iterate(start,drivers):
        out={m:[] for m in drivers}
        clocks=p.s.stamps
        for i in range(start,199):
            state,rgb=at(i)
            h=rgb_hash(rgb)
            for m,d in drivers.items():
                if i:d.integrate((clocks[i]-clocks[i-1])*1e-6)
                r=d.step(i,rgb)
                out[m].append(dict(r,world=state,native=h))
            if i==99:
                result["resume"]={m:d.restore() for m,d in drivers.items()}
        return out
    data=iterate(0,{m:Driver(m) for m in MODES})
    snapshots={m:digest(d.snapshot()) for m,d in result["resume"].items()}
    restored=iterate(100,result["resume"])
    for m in MODES:require(restored[m]==data[m][100:],"Restored control mismatch")
    for cam in CAM:
        xs=[r["native"][cam] for r in data["native"][:131]]
        require(digest(xs)==control["R22"][cam]["native"]["pre_action_hash"][CASES.index(key)],
                "Different original inputs from independent check")
    return data,dict(source=pins,steps=199,checkpoint_after_raw=99,restored=99,
                     snapshots=snapshots,first_restore_difference=None)


def feedback(p):
    s=p.s
    stamps=s.stamps
    cache={}
    with Observation(s) as io:
        def rgb(commit):
            if commit.sha256 not in cache:
                x=io.render(commit)
                cache[commit.sha256]={c:a["rgb"] for c,a in x["views"].items()}
            return cache[commit.sha256]
        def rollout(key,mode):
            driver=Driver(mode,START)
            rows=[]
            pos=0.
            low=1000.
            for i in range(START,END+1):
                req=p.request(key,i)
                if i>ANCHOR:
                    # Hold the raw130 world-frame origin and advance from the previous action.
                    pos+=driver.integrate((stamps[i]-stamps[i-1])*1e-6)
                    req["actors"]["ego"]=f.controlled(f.shifted(s.base[ANCHOR]["ego"],forward=pos))
                c=s.compile(req)
                w=c.read()
                boxes=footprints(w)
                sat=f.na.g.sat(np.asarray(boxes["ego"]),np.asarray([b for a,b in boxes.items() if a!="ego"]))
                low=min(low,float(np.min(sat)))
                inputs=rgb(c)
                z=driver.step(i,inputs)
                rows.append(dict(z,world=c.sha256,native=rgb_hash(inputs),ego=digest(w["actors"]["ego"])))
                if i==ANCHOR:driver=driver.restore()
            return rows,dict(final_advance_m=pos,min_sat_m=low)
        results={}
        for mode in MODES:
            branches=[rollout(k,mode) for k in CASES]
            stats=compare(*[r for r,x in branches])
            require(stats["first_difference"]["ego"] is not None and
                    stats["first_difference"]["ego"]>stats["first_difference"]["command_mps2"],
                    "Control had no effect on subsequent camera")
            results[mode]=dict(stats,branches={k:z for k,(_,z) in zip(CASES,branches)})
    return dict(window=[START,END],takeover_after=130,snapshot_after=130,unique_cpu_views=len(cache)*3,
                source="35K CPU synchronous triplets; controller only sees RGB",modes=results)


def run():
    cpu.cpu()
    p=Plans()
    ctl=PROG/"logs/full_controls01.json"
    require(sha(ctl)==CONTROL,"Comparison receipt changed")
    control=read(ctl)
    archived={}
    full={}
    for key in CASES:
        full[key],archived[key]=archive(p,key,control)
        print("R22",key,"archive and restore OK",flush=True)
    comparison={m:compare(*[full[key][m] for key in CASES]) for m in MODES}
    require(all(archived["creep05"]["snapshots"][m]==archived["creep10"]["snapshots"][m]
                for m in MODES),"Divergent initial history")
    live=feedback(p)
    offline={k:control["R22"]["front"][k]["first"] for k in ("recam_raw","recam_aligned")}
    require(all(t==99 for t in offline.values()),"Offline check changed")
    return dict(schema="scene065.full_counter_r22.v1",verified=True,scene=p.s.pin,code=sha(__file__),
        control_sha=CONTROL,archive=archived,paired=comparison,feedback=live,
        history="six earlier centroids; seed 42 photometric threshold, 3/4 current + 1/4 previous RGB",
        archive_scope="recorded ego, shadow driver actions; no feedback to archived pixels",
        model="fixed-camera white-pixel centroid response with speed feedback, no detector or labels",
        offline_first=offline,offline_policy_eligible=False,recam_input_frames=0,gpu_queries=0)


if __name__=="__main__":
    result=run()
    print("R22_RESULT",pack(result).decode(),flush=True)
