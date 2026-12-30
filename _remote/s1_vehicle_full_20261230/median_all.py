"""Right-camera optical-Z median targets on the 199-time training grid.
Run with the hyporender-cpu interpreter and -IB. --build generates the fixed
targets from the historical 160-time road geometry. Default is a read-only
CPU loader, membership, coverage-window and gradient check on all targets.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
W=Path("/root/autodl-tmp/_wsjob")
JOB=W/"s1_vehicle_full_20261230"
R=JOB/"runtime"
OUT=JOB/"median"
STAMP=OUT/"records/targets.json"
CODE=R/"code/median_depth.py"
NATIVE=HERE.parent/"s1_h35_20261227/coord/targets"
COORD=W/"s1_h35_20261227/coord"
SRC=COORD/"D/runtime/code/median_depth.py"
CAM="CAM_FRONT_RIGHT"
HIST=COORD/"targets/records/targets.json"
SIDE=JOB/"side_masks/manifest.json"
SOURCE=W/"s1_a3_visibility_20261225/world_support.npz"
PINS={
    SRC:"44af440ca687ad2a0344bb33be5c9dac653334fd0eccbd8aa73cea24dd36c8c1",
    HIST:"e33fb6ee89ed627513bd8f5a42ec5c76ef6b3cc106bd284457437362e197e9d9",
    SIDE:"7a4e211d10d6fde523df596111a6d89c8564acd72c603d7ba5a1e51e54d182fb",
    NATIVE/"median.py":"ab9f51f92cc909ca1388c7d637c31e1134ccec28e232cb5b463180fdd26c25d3",
    NATIVE/"target_paths.py":"42943e379abdf13f4ef224b8776bdecc293b805340e7011d3f5424652edd7cc2",
    R/"inputs/s1_dz.json":"22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627",
}
TRAIN=tuple(i for i in range(199) if i%5!=4)
EXTRA=tuple(range(4,199,5))


def must(ok,why):
    if not ok:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(path,pin):
    b=Path(path).read_bytes()
    must(sha(b)==pin,f"SHA256 mismatch {path}")
    return b


def name(i):
    return f"{i:03}_{CAM}.npy"


def source_info():
    for p,h in PINS.items():
        checked(p,h)
    old=json.loads(HIST.read_bytes())
    sides=json.loads(SIDE.read_bytes())
    must(old["camera"]==CAM and old["train_only"] and
         set(old["rows"])=={name(i) for i in TRAIN},"historical roster")
    must(sides["historical_record"]==old["masks"] and
         len(sides["masks"])==398 and sides["historical_matched"]==160*2,"mask roster")
    must(old["offsets"]==PINS[R/"inputs/s1_dz.json"],"offset pin")
    config=json.loads((R/"config_C.json").read_bytes())
    raw=checked(config["front3_views"],config["front3_views_sha256"])
    def right(data):
        views={x["raw"]:x for x in json.loads(data) if x["camera"]==CAM}
        must(set(views)==set(range(199)),"incomplete right-view roster")
        return views
    views=right(raw)
    baseline=right(checked(COORD/"scene/views.json",old["views"]))
    for i,v in views.items():
        must(v["train"] and all(v[k]==baseline[i][k] for k in
             ("K","T_source_world_from_camera","timestamp_s","input_sha256","W","H")),
             f"changed physical inputs {i}")
    return old,sides,views,sha(raw)


def write(p,b):
    must(p.resolve()==p and p.is_relative_to(JOB),"unsafe destination")
    if p.exists():
        if p.read_bytes()==b:
            return
        must(p==CODE and p.stat().st_nlink==1 and sha(p.read_bytes())==PINS[SRC],
             f"existing input protected {p}")
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".part")
    with tmp.open("xb") as f:
        f.write(b)
    checked(tmp,sha(b))
    tmp.replace(p)


def loader(pin):
    text=checked(SRC,PINS[SRC]).decode()
    for old,new in [
        ('Candidate, not enabled in the trained baseline. Add to routed immediately after add_road_gradient.',
         'Full 199-time right-road median prior. Historical geometry and loss unchanged.'),
        (str(COORD/"targets"),str(OUT)),(PINS[HIST],pin),
        ("lru_cache(maxsize=160)","lru_cache(maxsize=199)"),
        ("if i%5==4 or not 0<=i<199","if not 0<=i<199")]:
        must(text.count(old)==1,f"unexpected loader {old}")
        text=text.replace(old,new)
    compile(text,str(CODE),"exec")
    return text.encode()


def one_pixel(xyz,raws,i,v,pix,depth):
    """Independent scalar cross-check per new active view."""
    import numpy as np
    T,K=np.asarray(v["T_source_world_from_camera"]),np.asarray(v["K"])
    q=(xyz-T[:3,3])@T[:3,:3]
    ok=(q[:,2]>1)&(q[:,2]<65)&(np.abs(raws.astype(np.int64)-i)>=5)
    q=q[ok]
    key=raws[ok]
    xy=np.floor((q@K.T)[:,:2]/q[:,2:])
    target=(xy[:,0]==pix%480)&(xy[:,1]==pix//480)
    nearest={}
    for r,d in zip(key[target],q[target,2]):
        nearest[int(r)]=min(float(d),nearest.get(int(r),float("inf")))
    z=float(np.median(list(nearest.values())))
    support=[r for r,d in nearest.items() if abs(d-z)<=.15+.025*z]
    must(len(support)>=2 and max(support)-min(support)>=5 and np.float32(z)==depth,
         f"multi-time support {i}")
    return dict(pixel=int(pix),depth_m=float(depth),support=len(support),
                first=min(support),last=max(support))


def build():
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    old,masks,views,viewsha=source_info()
    sys.path.insert(0,str(NATIVE))
    import median as m
    must(Path(m.__file__).resolve()==NATIVE/"median.py" and m.CAM==CAM and
         m.sha(m.CODE)==old["algorithm"] and m.HIST["world"]==old["world"] and
         tuple(m.TRAIN)==TRAIN,"wrong median implementation")
    dz=m.offsets()
    with np.load(io.BytesIO(checked(SOURCE,old["world"])),allow_pickle=False) as f:
        xyz,raws=f["xyz"],f["raws"]
    must(xyz.shape==(1553725,3) and xyz.dtype==np.float64 and np.isfinite(xyz).all()
         and raws.shape==(len(xyz),) and np.issubdtype(raws.dtype,np.signedinteger)
         and np.unique(raws).tolist()==list(TRAIN),"wrong historical road source")
    xyz[:,2]+=dz[raws]
    original=m.read(m.D/"config_C.json")
    raw={x["raw"]:x for x in json.loads(checked(original["front3_views"],
        "193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4")) if x["camera"]==CAM}
    rows={}
    payloads={}
    for i,v in sorted(views.items()):
        k=name(i)
        T=np.array(raw[i]["T_source_world_from_camera"])
        T[2,3]+=dz[i]
        np.testing.assert_allclose(T,v["T_source_world_from_camera"],atol=1e-10,rtol=0.)
        bits=checked(Path(masks["folder"])/k,masks["masks"][k])
        mask=np.unpackbits(np.load(io.BytesIO(bits),allow_pickle=False)).reshape(320,480)>0
        instance=checked(v["instance"],v["input_sha256"]["instance"])
        area=mask&(cv2.imdecode(np.frombuffer(instance,"B"),-1)==4)
        result=m.packed(xyz,raws,i,v,area)
        must(result.dtype==np.float32 and result.shape==(len(result),2),"target dtype")
        out=io.BytesIO()
        np.save(out,result,allow_pickle=False)
        payloads[k]=out.getvalue()
        row=dict(raw=i,mask=int(area.sum()),n=len(result),sha=sha(payloads[k]),historical=i in TRAIN)
        if i in TRAIN:
            archived=old["rows"][k]
            must(checked(Path(old["folder"])/k,archived["sha"])==payloads[k] and
                 all(row[j]==archived[j] for j in ("n","mask","sha","raw")),f"historical mismatch {i}")
        elif len(result):
            pix,z=result[len(result)//2]
            row["probe"]=one_pixel(xyz,raws,i,v,int(pix),z)
        rows[k]=row
        if i%40==0:
            print("checked",i,flush=True)
    def totals(keys):
        sel=[rows[name(i)] for i in keys]
        return dict(views=len(sel),mask=sum(r["mask"] for r in sel),n=sum(r["n"] for r in sel),
                    active=sum(r["n"]>0 for r in sel),empty_area=[r["raw"] for r in sel if not r["mask"]],
                    no_consensus=[r["raw"] for r in sel if r["mask"] and not r["n"]])
    legacy,new=totals(TRAIN),totals(EXTRA)
    must(all(legacy[k]==old["totals"][k] for k in ("n","mask","active")),"legacy totals")
    must(new["mask"]==masks["historical_counts"]["right_held"]["a3"] and new["n"]>0,
         "new mask coverage")
    folder=OUT/"median_targets"
    spec=dict(source=sha(Path(__file__).read_bytes()),camera=CAM,train_only=True,steps=0,
              base=PINS[HIST],algorithm=old["algorithm"],generator=old["source"],world=old["world"],
              road_source_times=TRAIN,source_points=len(xyz),offsets=old["offsets"],views=viewsha,
              masks=PINS[SIDE],folder=str(folder),rows=rows,historical=legacy,additional=new,
              totals=totals(range(199)),selection=(
                "Project the unchanged 160-time road point set after its per-source dz. "
                "Use 199 target cameras and their original intrinsics. "
                "Filter source time gap >=5, 1<Z<65, one nearest return per source time per pixel. "
                "Take median Z. Require at least 5 raw indices between extremal support times "
                "within 0.15+0.025*Z. Intersect the right road mask with raster ID 4."))
    data=(json.dumps(spec,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    code=loader(sha(data))
    for k,b in payloads.items():
        write(folder/k,b)
    write(STAMP,data)
    write(CODE,code)


def verify():
    import torch
    torch.set_num_threads(1)
    from types import SimpleNamespace as NS
    old,_,_,viewsha=source_info()
    h=sha(STAMP.read_bytes())
    spec=json.loads(STAMP.read_bytes())
    must(spec["views"]==viewsha and spec["source"]==sha(Path(__file__).read_bytes()) and
         spec["road_source_times"]==list(TRAIN) and spec["world"]==old["world"] and
         set(spec["rows"])=={name(i) for i in range(199)} and CODE.read_bytes()==loader(h),
         "full median binding")
    sys.path.insert(0,str(CODE.parent))
    import median_depth,road_masks,surface_loss
    must(Path(median_depth.__file__).resolve()==CODE and road_masks.SEAL==PINS[SIDE],"loader path")
    for bad in [-1,199]:
        try:
            median_depth.data(bad)
        except ValueError:
            continue
        raise AssertionError("bad raw accepted")
    active=total=additional=0
    for i in range(199):
        pix,z=median_depth.data(i)
        row=spec["rows"][name(i)]
        if i in TRAIN:
            must(row["sha"]==old["rows"][name(i)]["sha"],"old target")
        mask,n=road_masks.fetch(i,CAM)
        must(len(pix)==row["n"] and mask.ravel()[pix].all(),"mask containment")
        total+=len(pix)
        if not len(pix):
            continue
        active+=1
        surface_loss.windows(z)
        if i in EXTRA:
            additional+=1
            cam=NS(raw=i,camera_name=CAM,_road_color_only=(mask,n,i,CAM),valid_pixels=(~mask)[None])
            b=NS(scale=.1,step=1000)
            alpha=torch.ones(1,320,480,requires_grad=True)
            depth=torch.full_like(alpha,.01,requires_grad=True)
            stats={}
            score=median_depth.add_median_depth(dict(static_alpha=alpha,static_depth=depth),
                                                cam,torch.tensor(0.),stats,b)
            score.backward()
            must(stats["median_valid"]==len(z) and torch.isfinite(score) and
                 int(torch.count_nonzero(depth.grad))==len(z),"new depth gradient")
    must(total==spec["totals"]["n"] and active==spec["totals"]["active"] and
         additional==spec["additional"]["active"] and not torch.cuda.is_initialized(),"loading")
    print(json.dumps(dict(status="verified",sha256=h,loader=sha(CODE.read_bytes()),
                          views=199,active=active,samples=total,old_byte_equal=160,
                          new=spec["additional"],cpu_backward=additional)))


if __name__=="__main__":
    sys.dont_write_bytecode=True
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
        os.environ[key]="1"
    os.nice(19-os.nice(0))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    check=argparse.ArgumentParser()
    check.add_argument("--build",action="store_true")
    args=check.parse_args()
    must(__debug__,"requires assertions")
    subprocess.run(["df","-B1","-T","/",str(JOB),"/cloud/cloud-s3fs"],check=True)
    if args.build:
        build()
    verify()
