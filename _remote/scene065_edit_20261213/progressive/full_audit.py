"""R04 native calibration, shot membership, RGB hashes, ReCam seam, cross-view and readback."""
import hashlib,sys,json
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import tri_audit as a
import tri_observation as obs
import tri_post,tri_register
import full_recam as rec
from tri_audit import CAM,COUNT,Scene,visual,processed,read,sha,require,png,proof,NATIVE,MODEL,digest
from tri_run import immutable

def checks(root):
    done=read(root/"complete.json")
    case=done["case"]
    require(root==rec.directory(case) and done["verified"] and done["images"]==597 and
        done["raws"]==list(range(COUNT)) and done["checkpoint"]==MODEL,"Native coverage")
    scene=Scene("right025")
    scene.case=case
    plan=read(root/"plan.json")
    scene.plan=scene.plans[case]=plan["rows"]
    require(plan["case"]==case and plan["checkpoint"]==MODEL and
        scene.timestamps==[r["timestamp_us"] for r in scene.plan],"Incorrect timeline")
    scene.state_sha=[proof(scene.state(i)) for i in range(COUNT)]
    return done,scene

def original(root,scene,cam,done):
    folder=root/"native"/scene.case/cam
    rows=read(folder/"complete.json",done["receipts"][cam])["rows"]
    require(len(rows)==COUNT,"Native frames")
    for i,r in enumerate(rows):
        scene.calibration(i,cam,r)
        require(r["timestamp_us"]==scene.timestamps[i] and read(folder/f"raw{i:03d}/receipt.json")==r,
                "Original capture drift")
    return rows

class Camera(a.Camera):
    def __init__(self,root,scene,cam,done):
        self.root,self.scene,self.cam=root,scene,cam
        self.folder=rec.native(scene.case,cam)
        self.native=original(root,scene,cam,done)
        d=rec.base(scene.case,cam)
        self.digest=sha(d/"stream.json")
        self.stream=s=read(d/"stream.json",self.digest)
        plan=read(root/"recam_plan.json")
        gate=rec.gate(scene.case,plan["device"])
        require(s["verified"] and s["frames"]==199 and s["case"]==scene.case and s["camera"]==cam and
           s["native_sha256"]==sha(self.folder/"complete.json") and s["checkpoint"]==MODEL and
           s["method"]==rec.METHOD and s["gate_sha256"]==sha(gate) and plan["code"]==rec.code(),"Invalid stream")
        self.join=read(root/"outputs"/scene.case/(cam+".json"),s["joined_sha256"])
        self.windows={}
        require([w["start"] for w in s["windows"]]==[0,78],"Wrong windows")
        for w in s["windows"]:
            st=w["start"]
            b=d/str(st)
            pair=read(b/"pair.json",w["pair_sha256"])
            result=read(b/"formal/complete.json",w["receipt_sha256"])
            ident=result["identity"]
            require(pair==rec.material(scene.case,cam,st) and ident["pair_sha256"]==w["pair_sha256"] and
                result["phase"]=="formal" and ident["steps"]==result["finite_model_outputs"]==50 and
                result["hardware"]==plan["device"]["hardware"] and ident["seed"]==0 and
                ident["code"]==rec.code() and len(result["frames"])==121 and ident["route"]==rec.ROUTE,
                "Unbound inference")
            self.windows[st]=pair["rows"],result["frames"]
        self.samples,self.seam,self.overlap,self.outputs=[],[],[],[]
        self.rgb=hashlib.sha256()

    def frame(self,i):
        r=self.native[i]
        calib=self.scene.calibration(i,self.cam,r)
        d=self.folder/f"raw{i:03d}"
        native=png(d/"native.png",r["files"]["native.png"],size=NATIVE)
        owner=png(d/"owner.png",r["files"]["owner.png"],owner=True,size=NATIVE)
        require(digest(native.tobytes())==r["rgb"],"35K native changed")
        target=processed(native)
        outputs={}
        source=None
        for start,(inputs,frames) in self.windows.items():
            j=i-start
            if not 0<=j<121:continue
            g=inputs[j]
            f=frames[j]
            require(g["raw"]==i and g["step"]==j==f["step"]==f["index"] and
                g["key"]==f["key"]==f"raw{i:03d}" and g["timestamp_s"]==f["timestamp_s"]==i/10 and
                g["timestamp_us"]==self.scene.timestamps[i] and g["camera"]==self.cam and
                g["exposure_s"]==r["camera_timestamp_s"],"Index drift")
            images=[]
            for item in (g["source"],g["condition"],f):
                x=png(item["path"],item["sha256"])
                require(digest(x.tobytes())==item["rgb_sha256"],"Changed RGB")
                images.append(x)
            x,y,z=images
            require(np.array_equal(y,target) and (source is None or np.array_equal(source,x)) and
                not np.array_equal(x,z) and not np.array_equal(y,z),"Wrong condition, seam, or copied frame")
            source=x
            outputs[start]=z
            if start==(0 if i<99 else 78):
                require(self.join["rows"][i]==dict(raw=i,path=f["path"],sha256=f["sha256"]),"Seam")
                output=z
                self.outputs.append(f["rgb_sha256"])
        if len(outputs)==2:self.overlap.append(float(np.abs(outputs[0].astype("i2")-outputs[78]).mean()))
        if 97<=i<=100:self.seam.append(output)
        self.samples.append(output[::4,::4].copy())
        self.rgb.update(output.tobytes())
        return dict(**calib,native=visual.half(target),source=visual.half(source),
                owner=processed(owner,True)[1::2,1::2],output=visual.half(output))

class Observations(obs.Observations):
    def __init__(self,case,version="raw",review_only=False):
        root=rec.directory(case)
        done,self.scene=checks(root)
        self.case,self.root=case,root
        require(version in ("raw","align04"),"Unknown output")
        base=root/"tri"
        raw=read(base/"audit.json")
        self.audit=r=raw if version=="raw" else read(base/version/"audit.json")
        if version!="raw":
            require(r["raw_audit_sha256"]==sha(base/"audit.json") and r["streams"]==raw["streams"],"Wrong audit")
        self.accepted=r["sync_pass"] and r["cross_view_pass"]
        require(r["verified"] and r["case"]==case and r["checkpoint"]==MODEL and r["frames"]==COUNT and
           r["states_sha256"]==proof(self.scene.state_sha) and r["limits"]==visual.LIMITS and
           (review_only or self.accepted),"Missing or failed audit")
        self.native,self.output={},{}
        for cam in CAM:
            stream=read(base/cam/"stream.json",r["streams"][cam])
            self.native[cam]=read(rec.native(case,cam)/"complete.json",stream["native_sha256"])["rows"]
            if version=="raw":
                frames=read(root/"outputs"/case/(cam+".json"),stream["joined_sha256"])
            else:frames=read(base/version/cam/"frames.json",r["aligned"][cam])
            self.output[cam]=frames["rows"]

@contextmanager
def bound():
    # Standalone interpreter. Supply R04 data providers to unchanged audit/correction kernels.
    old=a.checks,a.Camera
    a.checks,a.Camera=checks,Camera
    try:yield
    finally:a.checks,a.Camera=old

def audit(case,native_only=False):
    root=rec.directory(case)
    done,scene=checks(root)
    for cam in CAM:original(root,scene,cam,done)
    print(case,"calibration and timestamps",597,proof(scene.state_sha),flush=True)
    if native_only:return
    base=root/"tri"
    version="raw"
    with bound():
        result=a.audit(root,Camera)
        result["code"]["full_audit.py"]=sha(__file__)
        immutable(base/"audit.json",result)
        if not result["accepted"] and (result["sync_pass"] or tri_register.profile(result)):
            try:tri_post.aligned(root,"align04")
            except SystemExit as exc:
                if exc.code!=2:raise
            aligned=read(base/"align04/audit.json")
            if aligned["accepted"]:version="align04"
    dataset=Observations(case,version,review_only=True)
    rows=[]
    for i in range(COUNT):
        x=dataset[i]
        rows.append([i,x["frame_timestamp_us"],proof(x["world_state"]),
                     *[digest(x["views"][k]["rgb"].tobytes()) for k in CAM]])
    path=base/("audit.json" if version=="raw" else version+"/audit.json")
    summary=dict(case=case,version=version,frames=len(rows),frames_sha256=proof(rows),audit_sha256=sha(path),
        offline_only=True,review_only=not dataset.accepted,sync_pass=dataset.audit["sync_pass"],
        cross_view_pass=dataset.audit["cross_view_pass"],visual_acceptance=None)
    immutable(base/"readback.json",summary)
    from full_appearance import compare
    compare(case,"release")
    print(json.dumps(summary))

if __name__=="__main__":
    audit(sys.argv[1],"--native-only" in sys.argv)
