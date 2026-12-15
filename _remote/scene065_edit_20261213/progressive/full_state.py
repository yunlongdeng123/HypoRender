"""Scene 065 timed world transaction. Pure CPU. Poses are T_map_object.

The ego pose is at the logged rear axle. Other poses are at box centres.
Scene.request(raw) supplies every observation, including physical-only actors.
Replace a row with controlled(...) or removed(), then Scene.compile(request).
Episode publishes one immutable frame only after every validation succeeds.
"""
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from threading import RLock
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
PROG = HERE if (HERE/"native_adapter.py").exists() else HERE.parent
sys.path.insert(0,str(PROG))
import native_adapter as na
from scene import CATALOG, NAMES, pose, rigid, sha, read
from schedule import MODEL, CAM, require

ROSTER = {tid:name for name,tid in CATALOG["aliases"].items()}
PRIMARY = ("ego","a9","a20","a3")


def pack(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def digest(x):
    return hashlib.sha256(x if isinstance(x,bytes) else pack(x)).hexdigest()


def strict_pose(x):
    y = np.asarray(x)
    require(y.shape==(4,4) and y.dtype.kind in "fiu" and
            not any(isinstance(v,(bool,np.bool_)) for a in x for v in a),"Non-numeric pose")
    return rigid(y)


def shifted(T, forward=0., left=0., yaw=0., vector=None):
    """Move in the horizontal heading axes, then yaw about the object's own centre."""
    T = rigid(T)
    a = math.atan2(T[1,0],T[0,0])
    c,s = math.cos(a),math.sin(a)
    out = T.copy()
    if vector is not None:
        require(forward==left==0 and np.shape(vector)==(3,),"Conflicting map and heading controls")
        out[:3,3] += vector
    else:
        out[:2,3] += [forward*c-left*s,forward*s+left*c]
    if yaw:
        out[:3,:3] = pose(0,0,0,yaw)[:3,:3] @ T[:3,:3]
    return rigid(out).tolist()


def controlled(T):
    return dict(source="controlled",active=True,pose=strict_pose(T).tolist())


def removed():
    return dict(source="removed",active=False)


def transform(t):
    m=np.eye(4)
    m[:3,3]=t
    return m


class Commit(NamedTuple):
    payload: bytes
    sha256: str

    def read(self):
        require(digest(self.payload)==self.sha256,"Invalid commit")
        return json.loads(self.payload)


class Scene:
    def __init__(self):
        source=na.check()
        self.frames=json.loads(gzip.decompress((na.DATA/"physics/map_tracks.json.gz").read_bytes()))["frames"]
        self.offsets=np.asarray([f["map_offset"] for f in self.frames])
        self.stamps=[f["timestamp_us"] for f in self.frames]
        require(np.max(abs(np.diff(self.stamps)-100000))<1000,"Scene clock changed")
        mapping=read(na.DATA/"actor_mapping.json")
        require(all(mapping["track_to_owner"][CATALOG["aliases"][a]]==t
                    and mapping["owner_to_track"][str(t)]==CATALOG["aliases"][a] for a,t in NAMES.items()),
                "Candidate track mapping drift")
        self.pin=dict(scene=source["scene"],checkpoint=MODEL,tracks=source["tracks_sha256"],
                      catalog=source["catalog_sha256"],views=source["camera_fingerprint"],
                      actor_mapping=sha(na.DATA/"actor_mapping.json"),renderer_owners=NAMES)
        self.identity=digest(self.pin)
        exposures={(v["raw"],v["camera"]):v for v in na.source_views()}
        self.camera=[]
        self.base=[]
        self.dim=[]
        self.ids={}
        for i,f in enumerate(self.frames):
            frame={}
            for cam,name in zip(CAM,na.g.CAMS):
                v=exposures[i,name]
                require(v["frame_timestamp_us"]==f["timestamp_us"] and (v["W"],v["H"])==(480,320)
                        and abs(1000*(v["timestamp_s"]-self.stamps[i]/1e6)-v["exposure_offset_ms"])<.001,
                        "Exposure is not bound to this raw")
                T=transform(self.offsets[i])@rigid(v["T_source_world_from_camera"])
                K=np.asarray(v["K"],dtype=float).copy()
                K[:2,2]-=.5
                require(np.allclose(K,na.gpu.calibration(v)[0],atol=1e-7,rtol=0),"Intrinsics changed")
                frame[cam]=dict(K=K.tolist(),T_map_camera=T.tolist(),timestamp_s=v["timestamp_s"],
                                exposure_offset_ms=v["exposure_offset_ms"],model_time=v["model_timestamp"])
            self.camera.append(frame)
            actors={"ego":(transform(self.offsets[i])@rigid(f["ego"])).tolist()}
            dims={"ego":[5.224,2.05,1.8]}
            for box in f["boxes"]:
                tid=box["track_id"]
                a=ROSTER.get(tid,("pedestrian_" if box["type"]==2 else "sign_")+tid)
                require(a not in actors and (box["type"]!=1 or tid in ROSTER),"Duplicate or unmapped vehicle")
                actors[a]=pose(*(np.asarray(box["xyz"])+self.offsets[i]),box["yaw"]).tolist()
                dims[a]=box["dimensions"]
                self.ids[a]=tid
            self.base.append(actors)
            self.dim.append(dims)
        require([i for i,b in enumerate(self.base) if "a20" not in b]==[0] and
                all(set(("ego","a3","a7","a9"))<=set(b) for b in self.base),"Actor coverage")

    def request(self,raw):
        require(type(raw) is int and 0<=raw<199,"Bad raw")
        return dict(raw=raw,timestamp_us=self.stamps[raw],scene_sha256=self.identity,
                    actors={a:dict(source="log",active=True,pose=copy.deepcopy(T))
                            for a,T in self.base[raw].items()})

    def compile(self,request):
        """Validate the entire roster before exposing a camera or modifying any state."""
        require(type(request) is dict and set(request)=={"raw","timestamp_us","scene_sha256","actors"} and
                request["scene_sha256"]==self.identity,"Invalid transaction")
        i=request["raw"]
        require(type(i) is int and 0<=i<199 and type(request["timestamp_us"]) is int and
                request["timestamp_us"]==self.stamps[i],"Unexpected raw timestamp")
        rows=request["actors"]
        base=self.base[i]
        require(type(rows) is dict and set(rows)==set(base),"Missing or unknown actor")
        active,deleted,edits={},[],{}
        basis=transform(self.offsets[70]-self.offsets[i])
        inv_basis=transform(-basis[:3,3])
        for a in sorted(rows):
            r=rows[a]
            require(type(r) is dict and type(r.get("active")) is bool,"Invalid active flag")
            if not r["active"]:
                require(a in NAMES and r==removed(),"Ambiguous removal or unavailable asset")
                deleted.append(a)
                continue
            require(set(r)=={"source","active","pose"} and r["source"] in ("log","controlled"),
                    "Each active observation needs one source and an absolute pose")
            if r["source"]=="log":
                require(r["pose"]==base[a], "Pose conflicts with log")
                T=np.asarray(base[a])
            else:
                require(a=="ego" or a in NAMES,"No independent visual asset")
                T=strict_pose(r["pose"])
            active[a]=dict(pose=T.tolist(),dims=self.dim[i][a],source=r["source"])
            if not np.array_equal(T,base[a]):
                delta=T@np.linalg.inv(base[a])
                require(np.max(abs(delta@base[a]-T))<1e-8,"Wrong absolute motion")
                edits[a]=(basis@delta@inv_basis).tolist()
        old=np.asarray(base["ego"])
        ego=np.asarray(active["ego"]["pose"])
        delta=ego@np.linalg.inv(old) if "ego" in edits else np.eye(4)
        views={}
        rig_error=0.
        for cam in CAM:
            v=self.camera[i][cam]
            orig=np.asarray(v["T_map_camera"])
            moved=delta@orig
            # Independently compose body-relative rotation and translated optical centre.
            R=ego[:3,:3]@old[:3,:3].T
            err=max(np.max(abs(moved[:3,3]-(ego[:3,3]+R@(orig[:3,3]-old[:3,3])))),
                    np.max(abs(moved[:3,:3]-R@orig[:3,:3])),
                    np.max(abs(basis@moved-np.asarray(edits.get("ego",np.eye(4)))@basis@orig)))
            require(err<1e-7,"Exposure or installation drift")
            rig_error=max(rig_error,float(err))
            views[cam]=dict(v,T_map_camera=moved.tolist())
        obj=dict(raw=i,timestamp_us=self.stamps[i],scene_sha256=self.identity,actors=active,deleted=deleted,
                 unknown=sorted(self.ids.keys()-base.keys()),views=views,anchor_edits=edits,rig_error=rig_error)
        payload=pack(obj)
        return Commit(payload,digest(payload))


class Episode:
    """Transactional replay test controller. No image feedback, actor reactions or training."""
    def __init__(self,scene,branch="combined",seed=42):
        require(branch in ("combined","log"),"Unsupported replay")
        self.scene=scene
        self.lock=RLock()
        self.branch=branch
        self.next=0
        self.tracks={}
        self.last=None
        self.controller={a:0. for a in PRIMARY}
        self.rng=np.random.Generator(np.random.PCG64(seed))

    def step(self,reverse=False,mutate=None):
        # Stage controller, RNG and all actor updates privately. A failure publishes nothing.
        with self.lock:
            i=self.next
            req=self.scene.request(i)
            trial=copy.deepcopy(self.rng)
            dt=(self.scene.stamps[i]-self.scene.stamps[i-1])*1e-6 if i else 0.
            ctrl=self.controller.copy()
            actions={}
            if self.branch=="combined":
                # Small simultaneous motions for the order/recovery test only.
                # Fixed alias order for the RNG, one simultaneous Euler update.
                for a,gain in zip(PRIMARY,(.12,.18,.22,.08)):
                    if a not in req["actors"]:
                        continue
                    A=self.controller[a]
                    desired=gain*math.sin(math.pi*(i-10)/175.)**2 if 10<i<185 else 0.
                    jitter=trial.uniform(-.0005,.0005) if 10<i<185 else 0.
                    # The measurement history participates in subsequent decisions.
                    prev=self.tracks.get(a,[])
                    feedback=0. if len(prev)<2 else .05*(prev[-2][1]-A)
                    velocity=(desired+jitter+feedback-A)/dt if dt else 0.
                    ctrl[a]=A+velocity*dt
                    actions[a]=dict(delta_velocity_mps=velocity,offset_m=ctrl[a],source="test_controller")
                    T=req["actors"][a]["pose"]
                    req["actors"][a]=controlled(shifted(T,left=ctrl[a] if a=="a3" else 0.,
                        forward=0. if a=="a3" else ctrl[a],yaw=ctrl[a]*.04 if a in ("ego","a3") else 0.))
            if reverse:
                req["actors"]=dict(reversed(list(req["actors"].items())))
            if mutate is not None:
                mutate(req)
            commit=self.scene.compile(req)
            state=commit.read()
            tracks={}
            for a,r in state["actors"].items():
                row=[i,ctrl.get(a,0.),[axis[3] for axis in r["pose"][:3]]]
                tracks[a]=(self.tracks.get(a,[])+[row])[-4:]
            self.next,self.controller,self.rng,self.last,self.tracks=i+1,ctrl,trial,commit,tracks
            return commit,actions

    def snapshot(self):
        with self.lock:
            body=dict(schema="scene065.full_state.v1",scene=self.scene.identity,branch=self.branch,
                      next=self.next,controller=self.controller,tracks=self.tracks,rng=self.rng.bit_generator.state,
                      world=None if self.last is None else self.last.read())
            return pack(dict(content=body,sha256=digest(body)))

    @classmethod
    def restore(cls,scene,blob):
        doc=json.loads(blob)
        b=doc["content"]
        require(digest(b)==doc["sha256"] and b["schema"]=="scene065.full_state.v1" and
                b["scene"]==scene.identity and type(b["next"]) is int and 0<=b["next"]<=199,
                "Snapshot digest or scene mismatch")
        obj=cls(scene,b["branch"])
        obj.next,obj.controller,obj.tracks=b["next"],b["controller"],b["tracks"]
        obj.rng.bit_generator.state=b["rng"]
        if obj.next:
            req=scene.request(obj.next-1)
            for a,T in b["world"]["actors"].items():
                if T["source"]=="controlled":
                    req["actors"][a]=controlled(T["pose"])
            for a in b["world"]["deleted"]:
                req["actors"][a]=removed()
            obj.last=scene.compile(req)
        require(obj.snapshot()==blob,"Incomplete state reconstruction")
        return obj
