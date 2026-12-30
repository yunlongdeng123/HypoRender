"""Audit scene-065 a3 identity continuity. No model, render, or GPU access.

Run from this folder with the hyporender-cpu interpreter and -IB.
By default only stdout is used. --write creates continuity.json exclusively.
"""
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[var] = "1"
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import hashlib
import io
from itertools import product, groupby
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"s1_vehicle_policy_20261230"))
import observations as obs

W = Path("/root/autodl-tmp/_wsjob")
R = W/"s1_h35_20261227/coord/D/runtime"
B = (R/"inputs/velodyne").resolve().parent
D = W/"s1_multiview_a9_20261204/data"
PROTOCOL = W/"s1_vehicle_b6_20261229/U05/job/formal_R/loaded_protocol.json"
PRE = "s1_a3_visibility_20261225"
CAMS = obs.CAMERAS
FRONT, LEFT, RIGHT = CAMS
CORNERS = np.array(list(product((-1.,1.), repeat=3)))
K3 = np.ones((3,3),np.uint8)
K5 = np.ones((5,5),np.uint8)
WID, HGT = 480,320
TARGET = 4
ALIAS = "a3"


def check(test, msg):
    if not test:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pins(path, hashes):
    data=path.read_bytes()
    hashes[str(path)]=digest(data)
    return json.loads(data)


def xy_indices(xy):
    x,y=np.floor(xy+.5).astype(np.int32).T
    ok=(x>=0)&(x<WID)&(y>=0)&(y<HGT)
    return x,y,ok


def native_front(uv, K, dist):
    """The legacy front ID map was decoded on the original Brown image."""
    if not len(uv):
        return np.empty((0,2))
    rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T
    return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),K,dist)[0].reshape(-1,2)


def pose(frame, obj):
    E=np.asarray(frame["T_world_from_ego"])
    axes=Rotation.from_euler("z",obj["heading_vehicle"]).as_matrix()
    return E[:3,:3]@axes,E[:3,:3]@obj["center_vehicle"]+E[:3,3]


def exposure(f, rows, idx, stamp):
    R0,C0=pose(f[idx],rows[idx])
    if idx+1==len(f):
        return R0,C0
    R1,C1=pose(f[idx+1],rows[idx+1])
    u=(stamp*1e6-f[idx]["timestamp_us"])/(f[idx+1]["timestamp_us"]-f[idx]["timestamp_us"])
    check(0<=u<=1, "camera outside adjacent track samples")
    axes=Slerp([0.,1.],Rotation.from_matrix([R0,R1]))(u).as_matrix()
    return axes,(1-u)*C0+u*C1


def fov(vertices, K, valid):
    """A 3D box only tests the frustum. It supplies no foreground pixels."""
    points=list(vertices[vertices[:,2]>.2])
    for i in range(8):
        for axis in (1,2,4):
            if i&axis:
                continue
            a,b=vertices[i],vertices[i|axis]
            if (a[2]>.2)!=(b[2]>.2):
                points.append(a+(.2-a[2])/(b[2]-a[2])*(b-a))
    if len(points)<3:
        return "out",0
    q=np.asarray(points)@K.T
    x=q[:,:2]/q[:,2:]
    hull=cv2.convexHull(x.astype("f"))
    region=np.zeros_like(valid,np.uint8)
    cv2.fillConvexPoly(region,np.rint(hull).astype("i"),1)
    area=int((region&valid).sum())
    inside=(x>=0).all() and (x<[WID,HGT]).all() and int(region.sum())==area
    return ("out" if not area else "in" if inside else "clipped"),area


def local_points(cloud,obj):
    rot=Rotation.from_euler("z",obj["heading_vehicle"]).as_matrix()
    return (cloud-np.array(obj["center_vehicle"]))@rot


def candidates(cloud,frame,obj):
    """Require actual elevated returns in a tight, unique track volume."""
    loc=local_points(cloud,obj)
    half=np.asarray(obj["dimensions"])/2
    guard=(np.abs(loc)<=half+.15).all(1)
    target=(np.abs(loc)<=half).all(1)&(loc[:,2]>-half[2]+.20)
    ids=np.flatnonzero(target)
    ambiguous=np.zeros(len(ids),bool)
    for other in frame["objects"]:
        if other["track_id"]==obj["track_id"]:
            continue
        d=np.asarray(other["dimensions"])/2
        if np.linalg.norm(np.subtract(other["center_vehicle"],obj["center_vehicle"]))>np.linalg.norm(d)+np.linalg.norm(half)+.2:
            continue
        ambiguous|=(np.abs(local_points(cloud[ids],other))<=d+.05).all(1)
    target[ids[ambiguous]]=False
    return loc,target,guard,int(ambiguous.sum())


def visibility(pixel, depths, owners, ring):
    """Frontmost return per pixel. Close non-target geometry blocks a ray.
    Returns positions into the projected point list, never image labels.
    """
    x,y=pixel.T
    image=np.full((HGT,WID),np.inf,"f")
    outside=image.copy()
    np.minimum.at(image,(y,x),depths)
    np.minimum.at(outside,(y[~ring],x[~ring]),depths[~ring])
    p=np.flatnonzero(owners)
    q=y[p]*WID+x[p]
    order=np.lexsort((depths[p],q))
    p=p[order]
    q=q[order]
    if len(p):
        p=p[np.r_[True,np.diff(q)!=0]]
    tol=.15+.025*depths[p]
    near=cv2.erode(image,K3)[y[p],x[p]]
    other=cv2.erode(outside,K3)[y[p],x[p]]
    blocked=depths[p]>other+tol
    visible=depths[p]<=near+tol
    return p[visible],len(p),int(blocked.sum())


def project(v, frames, objs, cloud, local, target, guard, valid, K, dist):
    """Project measured returns at each exposure, preserving raw point IDs."""
    i=v["raw"]
    T=np.asarray(v["raw_camera_pose"])
    E=np.asarray(frames[i]["T_world_from_ego"])
    axes,center=exposure(frames,objs,i,v["timestamp_s"])
    pc=(cloud@(E[:3,:3].T@T[:3,:3]))+(E[:3,3]-T[:3,3])@T[:3,:3]
    pc[guard]=(local[guard]@axes.T+center-T[:3,3])@T[:3,:3]
    half=np.asarray(objs[i]["dimensions"])/2
    vertices=((CORNERS*half)@axes.T+center-T[:3,3])@T[:3,:3]
    state,box_area=fov(vertices,K,valid)
    z=pc[:,2]
    index=np.flatnonzero((z>.5)&(z<80)&(abs(pc[:,0])<.57*z)&(abs(pc[:,1])<.4*z))
    uv=pc[index]@K.T
    uv=uv[:,:2]/uv[:,2:]
    native=native_front(uv,K,dist) if v["camera"]==FRONT else uv
    x,y,keep=xy_indices(native)
    if v["camera"]!=FRONT:
        keep[keep]=valid[y[keep],x[keep]]
    pix=np.column_stack((x[keep],y[keep]))
    ids=index[keep]
    selected,n,blocked=visibility(pix,z[ids],target[ids],guard[ids])
    visible=ids[selected]
    return dict(fov=state,fov_box_px=box_area,projected_px=n,external_blocked=blocked,
                local_depth_cut=n-len(selected)-blocked,visible=len(selected)),visible,pix[selected],uv[keep][selected]


def erosion(mask):
    return cv2.erode(mask.astype("B"),K5,borderType=cv2.BORDER_CONSTANT,borderValue=1)>0


def labels_at(pixel,labels,core,near):
    x,y=pixel.T
    val=labels[y,x]
    hit=val==TARGET
    other=Counter(map(int,val[(~hit)&(val!=0)&(val!=255)]))
    return dict(hit=int(hit.sum()),in_core=int(core[y,x].sum()),within2=int(near[y,x].sum()),
                other_ids={str(k):n for k,n in sorted(other.items())}),hit


def top_check(k,v,manifest,labels,core,near,K,dist,beam,projected,pool):
    """Independent TOP first-return CP visibility check on available cached rays."""
    key=f"{v['raw']:03}_{k}"
    m=manifest.get(key)
    if m is None:
        return None
    p=W/PRE/"pre"/(key+".npz")
    data=p.read_bytes()
    check(m["camera"]==v["camera"] and m["timestamp_s"]==v["timestamp_s"] and
          m["image"]==v["sha256"] and digest(data)==m["sha"],"TOP input mismatch")
    # The 'common' field already depends on masks. Do not load it.
    with np.load(io.BytesIO(data),allow_pickle=False) as a:
        rays=a["rays"]
    check(len(rays)==m["rays"],"TOP rays length")
    a=rays[rays[:,3]==TARGET]
    xy=a[:,:2]
    # Match the original TOP beam number. Use the raw elevated-return
    # selection to restrict the looser +15 cm historical ownership rule.
    _,orig,proj=np.intersect1d(a[:,4],beam,return_indices=True)
    if k==1:
        xy=native_front(xy,K,dist)
    x,y,keep=xy_indices(xy)
    p=np.c_[x[keep],y[keep]]
    counts,match_ids=labels_at(p,labels,core,near)
    pool[k]=(a[keep,4],match_ids)
    match=keep[orig]
    orig,proj=orig[match],proj[match]
    direct=np.c_[x[orig],y[orig]]
    subset,_=labels_at(direct,labels,core,near)
    err=np.linalg.norm(direct-projected[proj],axis=1)
    return dict(visible=len(p),**counts,same_beam=dict(visible=len(orig),**subset,
            center_error_median=round(float(np.median(err)),3) if len(err) else None,
            center_error_p95=round(float(np.percentile(err,95)),3) if len(err) else None))


def ranges(seq):
    out=[]
    for _,group in groupby(enumerate(sorted(seq)),lambda v:v[1]-v[0]):
        x=[n for _,n in group]
        out.append([x[0],x[-1]])
    return out


def ratio(a,b):
    return round(a/b,5) if b else None


def compare(ids,hits,other_ids,other_hits):
    common,left,right=np.intersect1d(ids,other_ids,assume_unique=True,return_indices=True)
    a,b=hits[left],other_hits[right]
    return dict(common=len(common),both=int((a&b).sum()),front_only=int((a&~b).sum()),
                right_only=int((~a&b).sum()),miss_both=int((~a&~b).sum()))


def split_summary(rows):
    out={}
    for key in ("train","held","all"):
        part=[r for r in rows if key=="all" or key==r["split"]]
        def measure(fn):
            return ranges(r["raw"] for r in part if fn(r))
        def total(field):
            return sum(r[field] for r in part)
        hit=total("hit")
        n=total("visible")
        out[key]=dict(views=len(part),label_views=sum(r["label_px"]>0 for r in part),
                      eligible_views=sum(r["core_px"]>=8 for r in part),label_px=total("label_px"),
                      core_px=total("core_px"),visible_return_px=n,hit=hit,pooled_hit=ratio(hit,n),
                      pooled_within2=ratio(total("within2"),n),other=sum(sum(r["other_ids"].values()) for r in part),
                      external_blocked=total("external_blocked"),
                      projected=total("projected_px"),missing=sum(r["zero_with_support"] for r in part))
        if key=="all":
            out[key].update(fov_out=measure(lambda r:r["fov"]=="out"),
                fov_clipped=measure(lambda r:r["fov"]=="clipped"),
                with_label=measure(lambda r:r["label_px"]>0),eligible=measure(lambda r:r["core_px"]>=8),
                support=measure(lambda r:r["visible"]>=20),
                no_return_in_fov=measure(lambda r:r["fov"]!="out" and r["visible"]==0),
                zero_with_support=measure(lambda r:r["zero_with_support"]),
                low_coverage=measure(lambda r:r["low_coverage"]),
                label_outside_fov=measure(lambda r:r["fov"]=="out" and r["label_px"]>0),
                cp_views=sum(r["top"] is not None for r in part))
    return out


def view_masks(v,raw,k,source_hash):
    def read(name):
        data=Path(v[name]).read_bytes()
        check(digest(data)==v["input_sha256"][name],f"changed {name}")
        return io.BytesIO(data)
    with Image.open(read("instance")) as f:
        inst=np.array(f)
    with Image.open(read("valid")) as f:
        valid=np.array(f)>0
    sem=np.load(read("semantic"),allow_pickle=False)
    check(sem.shape==inst.shape==valid.shape==(HGT,WID),"grid")
    rect_labels=np.where(valid&(sem>=13)&(sem<=18),inst,0)
    labels=rect_labels
    if k==1:
        b=(R/f"inputs/mask/mask_0/Annotations/0065{raw:03}.png").read_bytes()
        source_hash.update(b)
        with Image.open(io.BytesIO(b)) as f:
            labels=cv2.resize(np.array(f).astype(np.float32),(WID,HGT),interpolation=cv2.INTER_NEAREST)
    mask=labels==TARGET
    core=erosion(mask)
    near=cv2.dilate(mask.astype("B"),K5)>0
    return labels,core,near,valid,rect_labels,inst,sem


def scan(raws):
    hashes={}
    cfg=pins(R/"config_C.json",hashes)
    check(hashes[str(R/"config_C.json")]==obs.CONFIG_SHA,"runtime config")
    table=pins(Path(cfg["front3_views"]),hashes)
    check(hashes[cfg["front3_views"]]==cfg["front3_views_sha256"],"view source")
    protocol=pins(PROTOCOL,hashes)
    train=set(protocol["train_raws"])
    held=set(protocol["validation_raws"])
    check(train==set(obs.TRAIN) and held==set(range(199))-train and
          (protocol["train_views"],protocol["validation_views"])==(480,117),"formal split")
    observations=obs.load()
    hashes[str(obs.DEFAULT)]=observations.sha256
    registry=pins(B/"track_registry.json",hashes)
    track,=[k for k,e in registry["actors"].items() if e["alias"]==ALIAS]
    check(track=="FDoqPvKui7wiOzIdTqqYiw" and TARGET==1+int(ALIAS[1:]) and
          TARGET in cfg["dynamic_actor_ids"],"target mapping")
    frames=pins(D/"frames.json",hashes)
    cal=pins(D/"calibration.json",hashes)
    raw_views={(v["raw"],v["camera"]):v for v in pins(D/"views.json",hashes)}
    dz=pins(R/"inputs/s1_dz.json",hashes)["dz_m"]
    pre=pins(HERE.parent/PRE/"records/pre.json",hashes)
    for name,h in pre["inputs"].items():
        p=Path(name)
        if p.suffix==".py" and p.name in ("geometry.py","pre.py","sampling.py"):
            check(digest(p.read_bytes())==h,"TOP derivation changed")
            hashes[name]=h
    views={(v["raw"],v["camera"]):v for v in table}
    check(len(frames)==199 and len(views)==len(table)==597 and
          set(views)==set(product(range(199),CAMS)),"missing frame or view")
    objects=[]
    for i,f in enumerate(frames):
        obj,=[x for x in f["objects"] if x["track_id"]==track]
        check(f["raw"]==i and obj["type"]==1,"track mismatch")
        objects.append(obj)
    ledger={c:[] for c in CAMS}
    pairs=[]
    stale=sorted({i for (i,c),v in views.items() if v["train"]!=(i in train)})
    source_hash=hashlib.sha256()
    lidar_hash=hashlib.sha256()
    frame_details=[]
    for i in raws:
        obj=objects[i]
        frame=frames[i]
        path=B/f"velodyne/0065{i:03}.bin"
        check(not path.is_symlink(),"local raw returns required")
        blob=path.read_bytes()
        lidar_hash.update(blob)
        clouds=np.frombuffer(blob,dtype="<f4").reshape(-1,6)
        xyz=clouds[:,:3]
        check(len(xyz)>0 and np.isfinite(xyz).all(),"invalid LiDAR scan")
        loc,target,guard,ambiguous=candidates(xyz,frame,obj)
        frame_details.append(dict(raw=i,returns=len(xyz),elevated=int(target.sum()),
                                  ambiguous=ambiguous,center_ego=np.round(obj["center_vehicle"],4).tolist()))
        active=[]
        pool={}
        for k,cam in enumerate(CAMS,1):
            v=views[i,cam]
            check(v["frame_timestamp_us"]==frame["timestamp_us"] and
                  v["K"]==cal[cam]["K"] and (v["W"],v["H"])==(WID,HGT),"calibration")
            # Cloud and track coordinates are before scene height alignment.
            raw_view=raw_views[i,cam]
            v["raw_camera_pose"]=raw_view["T_world_from_camera"]
            corrected=np.array(v["raw_camera_pose"])
            corrected[2,3]+=dz[i]
            check(raw_view["timestamp_s"]==v["timestamp_s"] and raw_view["K"]==v["K"] and
                  np.allclose(corrected,v["T_source_world_from_camera"],atol=1e-7,rtol=0),
                  "camera and LiDAR coordinate system mismatch")
            K=np.asarray(v["K"])
            dist=np.asarray(cal[cam]["source_distortion"])
            labels,core,near,valid,rect,inst,sem=view_masks(v,i,k,source_hash)
            m=int((labels==TARGET).sum())
            nc=int(core.sum())
            body=int((rect==TARGET).sum())
            if i in train:
                ref=observations.lookup(i,cam,ALIAS)
                check([m,nc,body]==[ref[x] for x in ("label_px","core_px","body_px")],
                      f"train mismatch {i}/{cam}")
            geom,ids,pix,rect_uv=project(v,frames,objects,xyz,loc,target,guard,valid,K,dist)
            cnt,hits=labels_at(pix,labels,core,near)
            top=top_check(k,v,pre["views"],labels,core,near,K,dist,clouds[ids,5],pix,pool)
            x,y,ok=xy_indices(rect_uv)
            ok[ok]=valid[y[ok],x[ok]]
            # Same physical rays, sampled on the rectified chart only for diagnosis.
            u,t=x[ok],y[ok]
            rect_hits=(rect[t,u]==TARGET)
            in_box=inst[t,u]==TARGET
            same_chart=dict(n=len(u),hit=int(rect_hits.sum()),instance_miss=int((~in_box).sum()),
                            semantic_miss=int((in_box&~rect_hits).sum()),
                            recovered_vs_native=int((rect_hits&~hits[ok]).sum()),
                            lost_vs_native=int((~rect_hits&hits[ok]).sum()))
            stable=cv2.dilate(near.astype("B"),K5)>0
            miss4=int((~stable[pix[:,1],pix[:,0]]).sum())
            previous=ledger[cam][-1] if ledger[cam] and ledger[cam][-1]["raw"]==i-1 else None
            vis=geom["visible"]
            nmiss=vis-cnt["within2"]
            area_step=ratio(m,previous["label_px"]) if previous else None
            rec=dict(raw=i,split="train" if i in train else "held",
                     label_px=m,core_px=nc,body_px=body,train_eligible=i in train and nc>=8,
                     instance_px=int((inst==TARGET).sum()),**geom,**cnt,
                     coverage=ratio(cnt["hit"],vis),coverage2=ratio(cnt["within2"],vis),
                     missed_beyond2=nmiss,missed_beyond4=miss4,rectified=same_chart,top=top,
                     area_ratio_prev=area_step,zero_with_support=vis>=20 and m==0,
                     low_coverage=vis>=20 and cnt["within2"]<.8*vis)
            check(0<=cnt["in_core"]<=cnt["hit"]<=cnt["within2"]<=vis and nc<=m and
                  geom["local_depth_cut"]>=0 and vis<=geom["projected_px"]<=int(target.sum()),
                  "count conservation")
            active.append((ids,hits))
            ledger[cam].append(rec)
        link=compare(*active[0],*active[2])
        check(link["common"]==sum(v for k,v in link.items() if k!="common"),"pair conservation")
        cp=compare(*pool[1],*pool[3]) if 1 in pool and 3 in pool else None
        pairs.append(dict(raw=i,split=ledger[FRONT][-1]["split"],**link,top=cp))
    return dict(track=track,alias=ALIAS,train_id=TARGET,source_hash=hashes,
                legacy_flags_mismatch_raw=stale,legacy_mismatches=sum(v["train"]!=(i in train) for (i,c),v in views.items()),
                scans=frame_details,front_png_sha256=source_hash.hexdigest(),
                lidar_sha256=lidar_hash.hexdigest(),views=ledger,front_right=pairs)


def summarize(r):
    stats={cam:split_summary(rows) for cam,rows in r["views"].items()}
    pairs=r["front_right"]
    def pair_total(rows):
        return {k:sum(x[k] for x in rows) for k in ("common","both","front_only","right_only","miss_both")}
    sync={split:pair_total([x for x in pairs if x["split"]==split]) for split in ("train","held")}
    sync["all"]=pair_total(pairs)
    sync["common_ranges"]=ranges(x["raw"] for x in pairs if x["common"])
    sync["top_pooled"]=pair_total([x["top"] for x in pairs if x["top"]])
    sync["top_ranges"]=ranges(x["raw"] for x in pairs if x["top"] and x["top"]["common"])
    rank=[]
    for cam,rows in r["views"].items():
        for x in rows:
            if x["visible"]>=20 and x["missed_beyond4"]:
                rank.append(dict(camera=cam,**{k:x[k] for k in (
                    "raw","split","visible","hit","coverage","missed_beyond2","missed_beyond4","label_px","core_px")}))
    rank.sort(key=lambda x:(-x["missed_beyond4"],x["coverage"],x["raw"]))
    r.update(summary=stats,cross=sync,ranking=rank[:30])
    check(all(sum(v["split"]=="train" for v in rows)==160 for rows in r["views"].values()),
          "training cardinality")
    check(len(pairs)==199 and all(len(v)==199 for v in r["views"].values()),"frame cardinality")
    check(all(v["train_eligible"]==(v["split"]=="train" and v["core_px"]>=8)
              for rows in r["views"].values() for v in rows),"holdout leakage")
    check(all(0<=x["missed_beyond4"]<=x["missed_beyond2"] for rows in r["views"].values() for x in rows),
          "dilation counts")


def tests():
    v=np.ones((HGT,WID),bool)
    K=np.array([[500.,0,240],[0,500,160],[0,0,1]])
    check(fov(CORNERS+[0.,0.,8.],K,v)[0]=="in" and
          fov(CORNERS+[14.,0.,8.],K,v)==("out",0) and
          fov(CORNERS+[4.,0.,8.],K,v)[0]=="clipped","frustum")
    # Foreground blocker at the next pixel, two returns at the same pixel.
    p=np.array([[4,5],[5,5],[7,8],[7,8]],int)
    owner=np.array([True,False,True,True])
    a,n,b=visibility(p,np.array([8.,2.,5.,6.]),owner,owner)
    check(a.tolist()==[2] and n==2 and b==1,"depth test")
    check(erosion(v).all() and not erosion(~v).any(),"erosion border")
    x=compare(np.array([4,5]),np.array([False,True]),np.array([5,4]),np.array([True,True]))
    check(x["common"]==2 and x["both"]==x["right_only"]==1,"common returns")
    check(ranges([2,3,5])==[[2,3],[5,5]],"ranges")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    tests()
    if args.self_test:
        print("CPU_TEST_PASS")
        return
    out=HERE/"continuity.json"
    if args.write:
        check(not out.exists(),"existing receipt protected")
    disks=subprocess.check_output(["df","-B1","-T","/",str(HERE),str(B),str(D)],text=True)
    r=scan(range(199))
    summarize(r)
    r.update(schema=1,script=digest(Path(__file__).read_bytes()),disks=disks,
        inputs=dict(scan=str(B/"velodyne/0065{raw:03d}.bin"),
                    front=str(R/"inputs/mask/mask_0/Annotations/0065{raw:03d}.png"),
                    top=str(W/PRE/"pre/{raw:03d}_{camera_index}.npz")),
        definitions=dict(
        split="Formal loaded_protocol. Compare all 480 training views to pinned observations. Held labels are diagnostics only.",
        labels="Native 480x320 effective ID. Front original Brown mask, nearest. Sides rectified valid instance AND vehicle classes 13..18. Body uses the latter rule on all views.",
        eligible="Core after radius-two erosion with exterior preserved. At least 8 core pixels. train_eligible excludes held views.",
        fov="Unpadded cuboid in valid rectified frustum. Box pixels cannot establish actual visibility or mask accuracy.",
        visible="Raw five-sensor dual returns inside unique 3D track volume, >20 cm above its bottom, transported to camera pose timestamp via track interpolation. Nearest return per pixel kept if within 0.15 + 0.025*Z metres of nearest in 3x3. Exposure-centre approximation without per-beam timing.",
        blocking="external_blocked counts nearer returns beyond 15 cm padded target envelope. Other local depth rejections can include self occlusion. Missing returns alone cannot establish occlusion.",
        charts="Actual raw camera poses from data/views.json. Verify each reproduces aligned T_source_world_from_camera after adding per-frame dz_m once. Brown reprojection on historical front only.",
        coverage="Fraction of sparse visible target pixels with ID 4. within2 accepts Chebyshev radius 2. No dense segmentation or background precision inferred.",
        rectified="Same original target returns reprojected onto valid rectified chart. Semantic miss requires unmasked ID 4. Count either instance miss or semantic miss, never both.",
        top="Separate stored first-return TOP camera-projection rays, visibility before label checks. Same source sensor, separate projection and motion handling. same_beam compares matched TOP beam numbers. Original crop and loose 15 cm envelope differ from primary.",
        cross="Same original return index, separately visible and nearest in both cameras. TOP comparison uses measured beam ID. right_only means the right view alone has ID 4.",
        alerts="At least 20 visible samples. low_coverage is below 80% within 2 px. Ranking sorts by missed count beyond 4 px then exact coverage. These are diagnostic thresholds.",
        scope="Offline diagnostics. No training samples modified. No weights, rendering or validation-frame supervision used. SHA256 of unmodified scans and front PNG streams ordered by raw."))
    blob=(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n").encode()
    if args.write:
        with out.open("xb") as f:
            f.write(blob)
        check(digest(out.read_bytes())==digest(blob),"receipt write")
    print(json.dumps(dict(status="verified",write=args.write,sha256=digest(blob),bytes=len(blob),
                          ranked=r["ranking"][:4],common=r["cross"]["common_ranges"])))


if __name__=="__main__":
    main()
