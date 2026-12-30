"""Build all 398 side-road RGB masks. Use hyporender-cpu with -IB.
--build streams the original scene once and checks the frozen 320.
Without --build, verify only the new tree and its upstream source bindings.
"""
from pathlib import Path
import argparse
import os
import sys
import json
import hashlib
import inspect
import io
import subprocess

HERE=Path(__file__).resolve().parent
W=Path("/root/autodl-tmp/_wsjob")
JOB=W/"s1_vehicle_full_20261230"
CODE=JOB/"runtime/code"
DEST=JOB/"side_masks"
STAMP=DEST/"manifest.json"
SRC=W/"s1_h35_20261227/coord/D/runtime"
BASE=HERE.parent/"s1_side_audit_20261225"
SIDE=("CAM_FRONT_LEFT","CAM_FRONT_RIGHT")
GEO=HERE.parent/"scene065_consistency_20261221"
CLOCK=HERE.parent/"s1_unified_20261223"
PINS={
    BASE/"records/road.json":"3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb",
    BASE/"road_probe.py":"b7031bd5caee6ce942e1e18842d8f4c70f0f2bc080e7ce91b9f6f03ca03de749",
    BASE/"sampling.py":"74425456fdf7e60e6f71eb46a22d0bee6a37111cee120c41213da6ad30f4c27d",
    GEO/"geometry.py":"81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf",
    CLOCK/"clock_check.py":"1eeff49dfe2ce98908b2ab4dfc616e2d3f0286752aba1d2e9653b48ef252c644",
    SRC/"code/road_masks.py":"a0666f3eba396c0c3a71cafcfd49bcfcf93d35270bd1c093a7cab83dfa306acd",
    SRC/"config_C.json":"d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578",
}


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def name(i,c):
    return f"{i:03}_{c}.npy"


def checked(p,d):
    data=p.read_bytes()
    check(sha(data)==d,f"invalid input {p}")
    return data


def put(p,data,replace=None):
    check(JOB in p.parents and p.resolve()==p,"output escaped full tree")
    if p.exists():
        if p.read_bytes()==data:
            return
        check(replace and sha(p.read_bytes())==replace,f"protect existing {p}")
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".part")
    with tmp.open("xb") as f:
        f.write(data)
    checked(tmp,sha(data))
    tmp.replace(p)


def adapter(pin):
    original=SRC/"code/road_masks.py"
    text=checked(original,PINS[original]).decode()
    edits=[
        ('Use only the pre-registered, occlusion-vetoed side-road support in the training split.',
         'All 199 raws. Occlusion-vetoed road RGB support on side cameras only.'),
        (str(BASE/"records/road.json"),str(STAMP)),
        (PINS[BASE/"records/road.json"],pin),
        (' if i%5!=4 for c in sides',' for c in sides'),
        ('lru_cache(maxsize=320)','lru_cache(maxsize=398)'),
        ('assert i%5!=4 and c in sides','assert 0<=i<199 and c in sides')]
    for old,new in edits:
        check(text.count(old)==1,f"adapter drift {old}")
        text=text.replace(old,new)
    # The old low-resolution helper has its own 160-frame assertion.
    # Inline its exact checked function, preserving all other operations.
    helper=CODE/"road_rgb.py"
    rgb=checked(helper,"0fc803318d45a249cf4aa5e092222f6cf63bad714d83c11f6ea36e2f2022d1c3").decode()
    check(rgb.count("cam.raw%5!=4")==1 and text.count("from road_rgb import static_road_term")==1,
          "unexpected low-resolution guard")
    rgb=rgb[rgb.index("def static_road_term"):].replace("cam.raw%5!=4","0<=cam.raw<199")
    text=text.replace("from road_rgb import static_road_term",rgb)
    compile(text,str(CODE/"road_masks.py"),"exec")
    return text.encode()


def first_pass():
    for p,h in PINS.items():
        checked(p,h)
    spec=json.loads((BASE/"records/road.json").read_bytes())
    check(spec["source"]==PINS[BASE/"road_probe.py"],"road rule")
    check(set(spec["masks"])=={name(i,c) for i in range(199) if i%5!=4 for c in SIDE},"historical split")
    checked(CODE/"road_rgb.py",spec["model"])
    return spec


def build(old):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    sys.path[:0]=[str(GEO),str(CLOCK)]
    import geometry as g
    import clock_check as op
    check(Path(g.__file__).resolve()==GEO/"geometry.py" and
          Path(op.__file__).resolve()==CLOCK/"clock_check.py","unexpected projection code")
    # Exactly the pre-semantic visibility cut from sampling.py. No rendered
    # or validation predictions enter the road mask.
    source=inspect.getsource(g.project).split("    seg=support")[0]
    check(source.endswith("    visible&=cv2.erode(support(v,'valid'),kernel)[ty,tx]>0\n"),"visibility guard")
    env=dict(vars(g))
    exec(source+"    return idx[visible],tx[visible],ty[visible],z[visible],canvas[visible]\n",env)
    pre_mask=env["project"]
    actors=json.loads((SRC/"config_C.json").read_bytes())["dynamic_actor_ids"]
    views=g.read(g.read(SRC/"config_C.json")["front3_views"])
    for v in views:
        if v["camera"] in SIDE:
            hist=g.V[v["raw"],v["camera"]]
            check(v["input_sha256"]==hist["input_sha256"],"side labels differ")
    source,scene,n,pin=op.SOURCES["065"]
    check(pin==g.SOURCE and n==199 and source.stat().st_size==935219451,"original scene")
    packets={}
    log=[]
    k5=np.ones((5,5),"B")
    k11=np.ones((11,11),"B")
    for i,f in op.records(source,scene,n,pin):
        xyz,cp,beams,t=g.returns(f,i==0)
        owner,vel=g.moving(f,xyz)
        for cal in f.context.camera_calibrations:
            if cal.name not in (2,3):
                continue
            cam=g.CAM[cal.name]
            key=name(i,cam)
            check(cam in SIDE and key not in packets,"unexpected camera")
            v=g.V[i,cam]
            inst,sem,valid=[g.support(v,k) for k in ("instance","semantic","valid")]
            valid=valid>0
            with np.load(io.BytesIO(g.check(v["depth"],v["input_sha256"]["depth"])),
                         allow_pickle=False) as z:
                dep=z["depth"]
            u,x,y,_,_=pre_mask(i,f,cal,xyz,cp,t,vel)
            dyn=owner[u]!=0
            positive=(dep>.5)&(dep<80)&(sem==0)
            inner=cv2.erode((valid&(sem==0)).astype("B"),k11,borderValue=0,borderType=0)>0
            start=inner&np.isin(inst,actors)&(cv2.dilate(positive.astype("B"),k5)>0)
            vehicle=np.zeros_like(inst,"B")
            vehicle[y[dyn],x[dyn]]=1
            mask=start&(cv2.dilate(vehicle,k5)==0)
            known=valid&(((inst==0)&(sem<=10))|(np.isin(inst,actors)&(sem>=13)&(sem<=18)))
            check(not mask[y[dyn],x[dyn]].any() and not (mask&known).any(),"unsafe road overlap")
            log.append(dict(raw=i,view="left" if cal.name==2 else "right",
                selected=int(mask.sum()),before=int(start.sum()),veto_hits=int(start[y[dyn],x[dyn]].sum()),
                unknown_vehicle_hits_after=int(mask[y[dyn],x[dyn]].sum()),a3=int((mask&(inst==4)).sum()),
                background_top=int(np.count_nonzero(mask[y,x]&(owner[u]==0)))))
            buffer=io.BytesIO()
            np.save(buffer,np.packbits(mask),allow_pickle=False)
            packet=buffer.getvalue()
            if i%5!=4:
                prior=checked(Path(old["folder"])/key,old["masks"][key])
                check(prior==packet,f"recomputed historical mask differs {key}")
            packets[key]=packet
        if i%50==0:
            print(i,len(packets),flush=True)
    check(len(packets)==len(log)==398,"incomplete full scene")
    totals={}
    for side in ("left","right"):
        for split in ("train","held","train_late","held_late"):
            rows=[a for a in log if a["view"]==side and (a["raw"]%5!=4)==split.startswith("train")
                  and (not split.endswith("late") or a["raw"]>=100)]
            stats={k:sum(a[k] for a in rows) for k in (
                "before","selected","veto_hits","unknown_vehicle_hits_after","a3","background_top")}
            stats.update(n=len(rows),nonempty=sum(a["selected"]>0 for a in rows))
            group=side+"_"+split
            check(all(old["groups"][group][k]==v for k,v in stats.items()),f"historical counts {group}")
            totals[group]=stats
    spec=dict(source=sha(Path(__file__).read_bytes()),historical_record=PINS[BASE/"records/road.json"],
              scene_source=pin,model=old["model"],folder=str(DEST/"packed"),
              masks={k:sha(b) for k,b in packets.items()},historical_matched=320,new=78,training_views=398,
              selection="199 training raws. Legacy train/held labels below identify the historical check only.",
              historical_counts=totals,rows=log)
    payload=(json.dumps(spec,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    loader=adapter(sha(payload))
    for key,b in packets.items():
        put(DEST/"packed"/key,b)
    put(STAMP,payload)
    put(CODE/"road_masks.py",loader,replace=PINS[SRC/"code/road_masks.py"])


def verify(old):
    import numpy as np
    h=sha(STAMP.read_bytes())
    check((CODE/"road_masks.py").read_bytes()==adapter(h),"loader mismatch")
    spec=json.loads(STAMP.read_bytes())
    check(spec["source"]==sha(Path(__file__).read_bytes()) and spec["model"]==old["model"],"source drift")
    check(set(spec["masks"])=={name(i,c) for i in range(199) for c in SIDE},"missing view")
    n=0
    for k,d in spec["masks"].items():
        blob=checked(DEST/"packed"/k,d)
        bits=np.load(io.BytesIO(blob),allow_pickle=False)
        check(bits.dtype==np.uint8 and bits.shape==(19200,),"packed mask")
        if k in old["masks"]:
            check(d==old["masks"][k],"old digest")
        else:
            n+=int(np.unpackbits(bits).sum())
    print(json.dumps(dict(status="verified",masks=398,new_pixels=n,old_byte_equal=320,
                          sha256=h,loader=sha((CODE/"road_masks.py").read_bytes()))))


if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var]="1"
    sys.dont_write_bytecode=True
    os.nice(19-os.nice(0))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    args=parser.parse_args()
    check(__debug__,"projection requires assertions")
    subprocess.run(["df","-B1","-T","/",str(JOB),"/cloud/cloud-s3fs"],check=True)
    old=first_pass()
    if args.build:
        build(old)
    verify(old)
