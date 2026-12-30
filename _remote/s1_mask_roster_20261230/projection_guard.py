"""Conservative, order-invariant camera-box assignment and seed visibility guard.

Drop-in computation for the mask loop of prepare_masks.py (lines 29-45).
    nxt = frames[raw+1] if raw+1 < len(frames) else None
    guarded = prepare_view(frame, nxt, view, track_to_id, trained_actor_ids,
                           valid=rectified_valid, semantic=rectified_semantic)
    mask = guarded["labels"]                 # uint8, 0 static, 255 ignore
    may_color = guarded["static_ok"][y, x]   # AND with the original measured-depth test
The input uses the unshifted extraction chart T_world_from_camera, never a
shifted pose mixed with unshifted raw boxes. Returned maps are for the physical
rectified K only. A projected cuboid is a proposal, not a silhouette.
No path lookup, global thread change, CUDA or I/O on library import.
"""
import os
if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[_k]="1"
    if os.nice(0)<19:os.nice(19-os.nice(0))
import argparse, hashlib, io, json, shutil
from pathlib import Path
from itertools import product, permutations
from collections import Counter
from numbers import Integral
from typing import NamedTuple
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
CORNERS=np.array(list(product((-1.,1.),repeat=3)))
EDGES=[(i,i^bit) for i in range(8) for bit in (1,2,4) if (i^bit)>i]
IGNORE=255
def require(ok,detail):
    if not ok:raise ValueError(detail)
def proper(p):
    a=np.asarray(p,dtype=np.float64)
    require(a.shape==(4,4) and np.isfinite(a).all() and np.allclose(a[3],(0,0,0,1),atol=1e-8,rtol=0),
            "Missing finite rigid 4x4 transform")
    r=a[:3,:3]
    require(np.allclose(r.T@r,np.eye(3),atol=1e-6,rtol=0) and np.linalg.det(r)>0,"Invalid rotation")
    return a
def ids(frame):
    rows=frame["objects"]
    out={o["track_id"]:o for o in rows}
    require(len(out)==len(rows) and all(isinstance(t,str) and t for t in out),"Duplicate or missing track ID")
    return out
def world(E,o):
    a=float(o["heading_vehicle"])
    p=np.asarray(o["center_vehicle"],float)
    require(p.shape==(3,) and np.isfinite(p).all() and np.isfinite(a),"Invalid box pose")
    c,s=np.cos(a),np.sin(a)
    return E[:3,:3]@np.array([[c,-s,0],[s,c,0],[0,0,1.]]),E[:3,:3]@p+E[:3,3]
def clipped_hull(pc,K,near):
    points=list(pc[pc[:,2]>near])
    for i,j in EDGES:
        a,b=pc[i],pc[j]
        if (a[2]>near)!=(b[2]>near):points.append(a+(near-a[2])/(b[2]-a[2])*(b-a))
    if len(points)<3:return None
    h=np.array(points)@K.T
    xy=h[:,:2]/h[:,2:]
    return cv2.convexHull(np.clip(xy,-20000,20000).astype("float32")).astype("int32")
def depth_tile(invK,rect,R,center,half,near):
    """Intersect integer pixel-center rays with an OBB. Return optical z."""
    x,y,w,h=rect
    u=np.arange(x,x+w,dtype=float)[None,:]
    v=np.arange(y,y+h,dtype=float)[:,None]
    A=R.T@invK
    origin=-R.T@center
    entry=np.full((h,w),near,dtype=np.float64)
    leave=np.full((h,w),np.inf,dtype=np.float64)
    for j in range(3):
        d=A[j,0]*u+A[j,1]*v+A[j,2]
        parallel=np.abs(d)<1.e-12
        safe=np.where(parallel,1.,d)
        a=(-half[j]-origin[j])/safe
        b=(half[j]-origin[j])/safe
        lo=np.minimum(a,b)
        hi=np.maximum(a,b)
        lo[parallel]=-np.inf
        hi[parallel]=np.inf if abs(origin[j])<=half[j] else -np.inf
        np.maximum(entry,lo,out=entry)
        np.minimum(leave,hi,out=leave)
    entry[leave<entry]=np.inf
    return entry
class Layer(NamedTuple):
    owner:int
    sl:tuple
    raster:np.ndarray
    depth:np.ndarray
    registerable:bool
def layers_for(frame,next_frame,view,mapping,*,padding_m=.25,near_m=.20):
    """Build independent cropped per-track footprints at the camera exposure."""
    require(np.isfinite(padding_m) and padding_m>=0 and np.isfinite(near_m) and near_m>0,"Invalid box padding or near plane")
    h,w=view["H"],view["W"]
    require(isinstance(w,Integral) and isinstance(h,Integral) and 0<w<20000 and 0<h<20000,"Invalid canvas")
    K=np.asarray(view["K"],float)
    require(K.shape==(3,3) and np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0
            and np.allclose(K[2],[0,0,1],rtol=0,atol=1e-10),"Invalid optical K")
    invK=np.linalg.inv(K)
    T=np.linalg.inv(proper(view["T_world_from_camera"]))
    require(all(isinstance(k,str) and k for k in mapping) and
            all(isinstance(k,Integral) and not isinstance(k,bool) and 1<=k<IGNORE for k in mapping.values())
            and len(mapping)==len(set(mapping.values())),"Mapping must be one-to-one, integer IDs 1..254")
    require(view["raw"]==frame["raw"] and view["frame_timestamp_us"]==frame["timestamp_us"],"Camera and laser frame mismatch")
    E=proper(frame["T_world_from_ego"])
    this=ids(frame)
    t=view["timestamp_s"]-frame["timestamp_us"]*1.e-6
    require(np.isfinite(t) and t>=-1.e-6,"Exposure before current frame")
    if next_frame is not None and next_frame["raw"]==frame["raw"]:
        require(next_frame==frame,"Ambiguous terminal frame")
        next_frame=None
    if next_frame is not None:
        dt=(next_frame["timestamp_us"]-frame["timestamp_us"])*1.e-6
        require(next_frame["raw"]==frame["raw"]+1 and dt>0 and t<=dt+1.e-6,"Exposure outside successive laser frames")
        other=ids(next_frame);E2=proper(next_frame["T_world_from_ego"])
        weight=float(np.clip(t/dt,0,1))
    else:other={}
    out=[]
    scratch=np.zeros((h,w),np.uint8)
    for name,obj in this.items():
        axes,center=world(E,obj)
        if name in other:
            require(obj["type"]==other[name]["type"],"Changing track category")
            r,p=world(E2,other[name])
            axes=Slerp([0,1],Rotation.from_matrix(np.stack([axes,r])))([weight]).as_matrix()[0]
            center=(1-weight)*center+weight*p
        dims=np.asarray(obj["dimensions"],float)
        require(dims.shape==(3,) and np.isfinite(dims).all() and (dims>0).all(),"Invalid box dimensions")
        half=dims/2+padding_m
        pc=((CORNERS*half)@axes.T+center)@T[:3,:3].T+T[:3,3]
        q=clipped_hull(pc,K,near_m)
        if q is None:continue
        x,y,l,b=cv2.boundingRect(q)
        x0=max(0,x-1);x1=min(w,x+l+1)
        y0=max(0,y-1);y1=min(h,y+b+1)
        if x0>=x1 or y0>=y1:continue
        sl=np.s_[y0:y1,x0:x1]
        # Full canvas matches OpenCV's edge clipping before making a cropped copy.
        cv2.fillConvexPoly(scratch,q,1)
        raster=scratch[sl]>0
        scratch[sl]=0
        depth=depth_tile(invK,(x0,y0,x1-x0,y1-y0),T[:3,:3]@axes,T[:3,:3]@center+T[:3,3],half,near_m)
        out.append(Layer(int(mapping.get(name,IGNORE)),sl,raster,depth,obj["type"]==1))
    return out
def resolve(layers,actors,*,valid,semantic,near_m=.20,tie_m=.10):
    """Guarded arbitration. No box wins a contested pixel, even at large depth gaps."""
    valid=np.asarray(valid)
    semantic=np.asarray(semantic)
    require(valid.ndim==2 and valid.shape==semantic.shape and valid.dtype==np.bool_ and
            np.issubdtype(semantic.dtype,np.integer),"Need boolean valid and integer semantic in the same HxW grid")
    require(np.isfinite(tie_m) and tie_m>=0 and near_m>0 and np.isfinite(near_m),"Invalid tolerance")
    active=set(actors)
    require(all(isinstance(k,Integral) and not isinstance(k,bool) and 1<=k<IGNORE for k in active),"Invalid training IDs")
    shape=valid.shape
    taken=np.zeros(shape,bool)
    contested=taken.copy()
    unstable=taken.copy()
    clipped=taken.copy()
    owner=np.full(shape,IGNORE,np.uint8)
    first=np.full(shape,np.inf)
    second=first.copy()
    for actor,sl,raster,z,vehicle in layers:
        analytic=np.isfinite(z)
        occupied=raster|analytic
        contested[sl]|=occupied&taken[sl]
        taken[sl]|=occupied
        unstable[sl]|=raster^analytic
        clipped[sl]|=z<=near_m+1.e-9
        if actor in active and vehicle:owner[sl][occupied]=actor
        x,y=first[sl],second[sl]
        y[:]=np.minimum(y,np.maximum(x,z))
        x[:]=np.minimum(x,z)
    tie=np.isfinite(second)&(second<=first+tie_m)
    static=valid&~taken&(semantic>=0)&(semantic<=10)
    accept=valid&taken&~contested&~unstable&~clipped&~tie&(semantic>=13)&(semantic<=18)
    labels=np.full(shape,IGNORE,np.uint8)
    labels[static]=0
    labels[accept]=owner[accept]
    return dict(labels=labels,static_ok=static,conflict=contested,near_tie=tie,near_clipped=clipped,
                raster_disagreement=unstable,covered=taken)
def prepare_view(frame,next_frame,view,mapping,actors,*,valid,semantic,padding_m=.25,near_m=.20,tie_m=.10):
    """Return labels and seed gate for an unshifted rectified camera. Caller retains its depth check."""
    require(np.shape(valid)==(view["H"],view["W"]),"Wrong validity canvas")
    layers=layers_for(frame,next_frame,view,mapping,padding_m=padding_m,near_m=near_m)
    return resolve(layers,actors,valid=valid,semantic=semantic,near_m=near_m,tie_m=tie_m)
def old_paint(layers,shape):
    """Audit reference only. Never use for training or seed admission."""
    canvas=np.zeros(shape,np.uint8)
    for code,sl,mask,_,_ in layers:canvas[sl][mask]=code
    return canvas
def self_test():
    cases=[]
    K=[[30.,0.,32.],[0.,30.,24.],[0.,0.,1.]]
    E=np.eye(4).tolist()
    view=dict(W=64,H=48,raw=0,frame_timestamp_us=1000000,timestamp_s=1.05,K=K,T_world_from_camera=E)
    def box(track,x,z,length=2):
        return dict(track_id=track,type=1,heading_vehicle=0.,center_vehicle=[x,0,z],dimensions=[length,2.,2.])
    def frame(rows,i=0):return dict(raw=i,timestamp_us=1000000+i*100000,T_world_from_ego=E,objects=list(rows))
    n=box("near",0,6.)
    f=box("far",0,16.)
    off=box("off",4,7.)
    mapping={"near":10,"far":21,"off":20}
    valid=np.ones((48,64),bool)
    sem=np.full((48,64),13,np.uint8)
    def trial(rows,semantic=sem,validity=valid,padding=.25):
        return prepare_view(frame(rows),frame(list(rows)[::-1],1),view,mapping,[10,20,21],valid=validity,semantic=semantic,padding_m=padding)
    p=(24,32)
    require(trial([n])["labels"][p]==10,"Lost singleton")
    cases.append("singleton")
    ref=trial([n,f,off])
    for seq in permutations((n,f,off)):
        d=trial(seq)
        require(all(np.array_equal(v,ref[k]) for k,v in d.items()),"Output order dependency")
    require(ref["conflict"][p] and ref["labels"][p]==IGNORE and not ref["near_tie"][p],"Depth-separated overlap accepted")
    cases.append("six permutations and separated overlap")
    for delta in (0.,.05):
        tie=trial([n,box("far",0.,6.+delta)])
        require(tie["near_tie"][p] and tie["labels"][p]==IGNORE and not tie["static_ok"][p],"Near tie accepted")
    cases.append("equal depth and within 10 cm")
    cut=trial([box("near",0.,.8)],padding=0)
    require(cut["near_clipped"][p] and cut["labels"][p]==IGNORE,"Near-clipped ray admitted")
    cases.append("near-plane crossing")
    bg=np.zeros_like(sem)
    behind=trial([box("near",0.,-3.)],bg)
    require(behind["static_ok"].all() and not behind["covered"].any(),"Behind-camera box present")
    cases.append("behind camera")
    require(trial([n],bg)["labels"][p]==IGNORE and trial([n],bg)["static_ok"][0,0],"Background seed leak")
    require(trial([n],validity=~valid)["labels"][p]==IGNORE,"Invalid pixel assigned")
    require(trial([box("unknown",0.,6.)])["labels"][p]==IGNORE,"Unknown track admitted")
    require(trial([])["labels"][p]==IGNORE,"Unboxed vehicle converted to background")
    cases.append("unknown track, invalid, unsupported vehicle and static seed veto")
    try:trial([n,n])
    except ValueError:cases.append("reject duplicate track")
    else:raise RuntimeError("Repeated track accepted")
    return cases
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def audit():
    root=Path(__file__).resolve().parent
    work=Path("/root/autodl-tmp/_wsjob")
    data=work/"s1_multiview_a9_20261204/data"
    hist=work/"s1_h35_20261227/coord/D/runtime"
    for p in [Path("/"),root,work]:require(shutil.disk_usage(p).free>10_300_000_000,"Disk budget")
    pins={data/"frames.json":"b74b71ce838bd40b6195b2ff3eb2c4fcbaef15f5a22047a15ad38dd3ec53a6d0",
          data/"views.json":"54ccebb3d7a16b93173430d8e8bf8e26b95177941bd870b5b6ba87480e5761ba",
          data.parent/"code/prepare_masks.py":"b2ef95859127b76eef10a6c40e3d8cb7d08ae4f5b9f622424565f1c9ad074d87",
          hist/"config_C.json":"d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578",
          hist/"evidence/actor_roster.json":"f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db",
          hist.parents[1]/"scene/views.json":"e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b"}
    for p,h in pins.items():require(digest(p)==h,str(p))
    cfg=load(hist/"config_C.json")
    actors=cfg["dynamic_actor_ids"]
    mapping={value:int(code) for code,value in load(hist/"evidence/actor_roster.json").items()}
    require(len(mapping)==29 and len(actors)==16,"Bad roster")
    raw={(v["raw"],v["camera"]):v for v in load(data/"views.json")}
    grid={(v["raw"],v["camera"]):v for v in load(hist.parents[1]/"scene/views.json")}
    frames=load(data/"frames.json")
    cams=("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT")
    require(len(frames)==199 and len(raw)==len(grid)==597 and set(raw)==set(grid)==set(product(range(199),cams)),"Incomplete grid")
    h=hashlib.sha256()
    per_camera={cam:Counter() for cam in cams}
    total=Counter()
    peaks=[]
    for i,f in enumerate(frames):
        nxt=frames[i+1] if i+1<len(frames) else None
        for j,cam in enumerate(cams):
            v=raw[i,cam];ref=grid[i,cam]
            require(v["K"]==ref["K"] and v["timestamp_s"]==ref["timestamp_s"],"Inconsistent calibration")
            def buffered(key):
                b=Path(ref[key]).read_bytes()
                require(hashlib.sha256(b).hexdigest()==ref["input_sha256"][key],key)
                return b
            valid=cv2.imdecode(np.frombuffer(buffered("valid"),np.uint8),0)>0
            sem=np.load(io.BytesIO(buffered("semantic")),allow_pickle=False)
            baseline=cv2.imdecode(np.frombuffer(buffered("instance"),np.uint8),-1)
            layers=layers_for(f,nxt,v,mapping)
            n=len(layers)
            perm=np.random.default_rng(650000+3*i+j).permutation(n)
            variants=[layers,layers[::-1],[layers[q] for q in perm]]
            before=[old_paint(x,valid.shape) for x in variants]
            require(np.array_equal(before[0],baseline),f"legacy reproduction failed {i}/{cam}")
            a=resolve(layers,actors,valid=valid,semantic=sem)
            for seq in variants[1:]:
                b=resolve(seq,actors,valid=valid,semantic=sem)
                require(all(np.array_equal(a[key],b[key]) for key in a),"Guarded output changes with order")
            h.update(f"{i:03}/{cam}\n".encode())
            for key in sorted(a):h.update(a[key].tobytes())
            def old_gate(x):
                ask=(np.isin(x,actors)&(sem>=13)&(sem<=18))|((x==0)&(sem<=10))
                return np.where(valid&ask,x,255).astype("B")
            old=old_gate(before[0]);reverse=old_gate(before[1])
            changes=before[0]!=before[1]
            shuffled=before[0]!=before[2]
            semantic_changes=old!=reverse
            either=changes|shuffled
            require(not (either&~a["conflict"]).any(),"Order effect escaped footprint union")
            require(np.all(a["labels"][a["conflict"]]==IGNORE),"Conflict assigned")
            require(np.all(a["labels"][a["near_tie"]]==IGNORE),"Depth tie assigned")
            require(np.all(a["labels"][a["near_clipped"]]==IGNORE),"Near clip assigned")
            require(np.array_equal(a["static_ok"],a["labels"]==0) and not (a["static_ok"]&(baseline!=0)).any(),"Static leakage")
            m=dict(views=1,pixels=valid.size,legacy_reversed_changed_px=int(changes.sum()),
                  legacy_reversed_changed_views=int(changes.any()),legacy_permuted_changed_px=int(shuffled.sum()),
                  legacy_permuted_changed_views=int(shuffled.any()),legacy_any_order_change_px=int(either.sum()),
                  legacy_any_order_change_views=int(either.any()),legacy_gated_reversed_changed_px=int(semantic_changes.sum()),
                  legacy_gated_reversed_changed_views=int(semantic_changes.any()),
                  legacy_gated_vehicle_swaps=int(((old>0)&(old<255)&(reverse>0)&(reverse<255)&semantic_changes).sum()),
                  guard_conflict_px=int(a["conflict"].sum()),guard_tie_px=int(a["near_tie"].sum()),
                  guard_near_clip_px=int(a["near_clipped"].sum()),guard_raster_edge_px=int(a["raster_disagreement"].sum()),
                  guard_static_px=int(a["static_ok"].sum()),guard_vehicle_px=int(((a["labels"]>0)&(a["labels"]<255)).sum()),
                  guard_ignore_px=int((a["labels"]==IGNORE).sum()),guard_reversed_changed_px=0,guard_permuted_changed_px=0,
                  legacy_conflicts_in_guarded_static=0,legacy_reproduction_error_px=0)
            total.update(m);per_camera[cam].update(m)
            peaks.append(dict(raw=i,camera=cam,changed=m["legacy_reversed_changed_px"],gated=m["legacy_gated_reversed_changed_px"]))
        if i%50==49:print("AUDITED",total["views"],flush=True)
    require(total["views"]==597 and total["pixels"]==sum(total[k] for k in ("guard_static_px","guard_vehicle_px","guard_ignore_px")),"Incomplete counters")
    findings=[]
    if total["legacy_any_order_change_px"]:
        findings.append(dict(code="LEGACY_PROJECTED_ID_ORDER",severity="block",detail=(
            f"旧投影在 {total['legacy_any_order_change_views']}/597 个物理视图依赖目标绘制顺序。逆序改变 {total['legacy_reversed_changed_px']} 像素，"
            f"经过语义和有效区筛选仍改变 {total['legacy_gated_reversed_changed_px']} 像素。禁止将旧覆盖结果直接用于身份监督。")))
    findings.extend([dict(code="BOX_CONFLICT_ABSTENTION",severity="review",detail=(
        f"新投影对 {total['guard_conflict_px']} 个多框冲突像素置 255，保留 {total['guard_vehicle_px']} 个单框车类候选像素。需以独立雷达和图像核验候选身份与覆盖。")),
        dict(code="PROJECTION_ORDER_INVARIANT",severity="info",detail=(
        "597 个物理视图均按原序、逆序和固定随机置换核验。输出标签、静态初始化准入及冲突标记逐像素一致，"
        "原投影前景进入静态初始化的像素为 0。该检查不覆盖正前旧版原生标签。"))])
    return dict(schema="projection_guard.v1",status="PASS",scene="065",views=597,cpu=True,cuda=False,training_updates=0,
        source=digest(Path(__file__)),inputs={str(p):v for p,v in pins.items()},
        history=dict(entry=str(data.parent/"code/prepare_masks.py"),mask_lines=[29,40],seed_lines=[44,46],
            old_allowed=not bool(total["legacy_any_order_change_px"]),mapping_source="actor_roster.json, historical original ID rasters matched exactly"),
        checks=self_test(),findings=findings,totals=total,per_camera=per_camera,
        worst_gated_views=sorted(peaks,key=lambda x:-x["gated"])[:12],guarded_digest=h.hexdigest(),
        parameters=dict(padding_m=.25,near_m=.2,tie_m=.1,permutation="numpy default_rng(650000+3*raw+camera_index)",
            cameras=cams,grid=[480,320],actor_ids=actors,ignore=255,static=0),
        rules=["Conflict means at least two distinct source tracks cover the same integer pixel by exact ray or legacy raster.",
               "All conflicts, ray-raster disagreements, near-plane intersections, unknown objects and invalid cells abstain.",
               "A singleton requires an active vehicle track and semantic class 13..18. Static requires no box and semantic 0..10.",
               "The seed gate must also pass the original measured-depth and multi-time checks.",
               "The guarded digest covers all seven output maps in sorted name order for each raw then camera; diagnostic only."])
def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--test",action="store_true");g.add_argument("--write",action="store_true");g.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.test:
        print(json.dumps(self_test(),ensure_ascii=False));return
    result=audit()
    blob=(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n").encode()
    output=Path(__file__).resolve().with_name("projection.json")
    if a.write and not output.exists():
        tmp=output.with_name(".projection."+str(os.getpid())+".tmp")
        with tmp.open("xb") as f:f.write(blob)
        os.link(tmp,output);tmp.unlink()
    if a.write or a.verify:require(not output.is_symlink() and output.read_bytes()==blob,"Receipt differs")
    print(json.dumps(dict(status=result["status"],sha256=hashlib.sha256(blob).hexdigest(),totals=result["totals"],findings=result["findings"]),ensure_ascii=False),flush=True)
if __name__=="__main__":main()

