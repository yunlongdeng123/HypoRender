"""Generate transient sparse supervision at S1 native resolution on AutoDL.

Same-exposure original and target cameras. The held-out target timestamp is
excluded from both static point fusion and neighbour counts. All projected
vehicle, pedestrian and cyclist boxes are guarded without a visual-ID filter.
Outputs are small counts/hashes. No checkpoints, images or point clouds exported.
"""
import gzip
from itertools import product
import json
import resource

import numpy as np
from PIL import Image

from s1_stream import S1, ROOT, DATA, MODEL, digest, require, load_json

CASE = ROOT/'progressive/full_right10_01'
SHAPE = 320, 480
CAMS = ("front_right", "front", "front_left")
FOUR = 39, 51, 58, 77
SIGNS = np.array(list(product((-1,1),repeat=3)),float)
NEAR = .25


def pinned(path, pin):
    require(digest(path)==pin, "source mismatch: "+str(path))
    return path


def geometry():
    views=pinned(S1.parent/'S1_full_scene_retrain_20261206/prepared/views.json',
                 "193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4")
    frames=pinned(DATA/'physics/map_tracks.json.gz',
                  "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a")
    plan=pinned(CASE/'plan.json',"bb5a1011ac8a20c50c409f57e3816a7c8071d4cdb32b23ebb0b173dc1c263254")
    audit=pinned(CASE/'complete.json',"070aa51a12e097f0b5ba4bfd993636ba5a2c1c800922cea363f61553eff453b4")
    records=load_json(plan)
    receipt=load_json(audit)
    require(records["checkpoint"]==receipt["checkpoint"]==MODEL and
            receipt["verified"] and receipt["frames"]==199 and receipt["images"]==597 and
            records['case']==receipt['case']=='right10',"different run")
    index={(r["raw"],r["camera"][4:].lower()): r for r in load_json(views)}
    ticks=json.loads(gzip.decompress(frames.read_bytes()))['frames']
    require(len(index)==597 and len(ticks)==len(records["rows"])==199,"timeline")
    return index,ticks,records['rows'],receipt


def camera(index,ticks,i,name,d):
    v=index[i,name]
    f=ticks[i]
    require(f["raw"]==i and f['timestamp_us']==v['frame_timestamp_us'] and
            (v["H"],v["W"])==SHAPE, "original exposure")
    k=np.array(v['K'],float)
    k[:2,2]-=.5
    t=np.array(v["T_source_world_from_camera"],float)
    t[:3,3]+=np.array(f["map_offset"])+d
    return k,t


def veto_mask(frame,k,t,offset_s):
    mask=np.zeros(SHAPE,bool)
    rects={}
    for box in frame["boxes"]:
        if box["type"]==3:  # signs in Waymo
            continue
        c,s=np.cos(box["yaw"]),np.sin(box["yaw"])
        # Conservative motion margin across clock skew, shutter and exposure.
        padding=.15+(abs(offset_s)+.015)*np.linalg.norm(box["speed_vehicle"])
        corners=(np.array(box["dimensions"])*.5+padding)*SIGNS
        world=corners@np.array([[c,s,0],[-s,c,0],[0,0,1]])+box["xyz"]+np.array(frame["map_offset"])
        cam=(world-t[:3,3])@t[:3,:3]
        valid=cam[:,2]>=NEAR
        if not valid.any():continue
        pts=cam[valid]
        for a in np.where(~valid)[0]:
            for bit in (1,2,4):
                b=a^bit
                if valid[b]:
                    v=cam[b]-cam[a]
                    pts=np.vstack((pts,cam[a]+v*(NEAR-cam[a,2])/v[2]))
        uv=pts@k.T
        xy=uv[:,:2]/uv[:,2:]
        x0,y0=np.maximum(0,np.floor(xy.min(0)).astype(int)-2)
        x1,y1=np.minimum(SHAPE[::-1],np.ceil(xy.max(0)).astype(int)+3)
        if x1>x0 and y1>y0:
            mask[y0:y1,x0:x1]=True
            rects[box["track_id"]]=[int(x) for x in (x0,y0,x1,y1)]
    return mask,rects


def measured(index,ticks,i,cam):
    k,t=camera(index,ticks,i,cam,0)
    v=index[i,cam]
    def filename(key):
        from pathlib import Path
        return pinned(Path(v[key]),v["input_sha256"][key])
    with np.load(filename("depth"),allow_pickle=False) as archive:
        z=archive["depth"]
    sem=np.load(filename("semantic"),allow_pickle=False)
    with Image.open(filename("valid")) as valid,Image.open(filename("instance")) as actor:
        require(sem.shape==z.shape==np.array(valid).shape==np.array(actor).shape==SHAPE,"image shape")
        # Static road and built environment. Exclude sky, plants, scene actors and unlabeled pixels.
        m=np.isin(sem,[0,1,2,3,4,5,6,7])&(z>2.5)&(z<65)&(np.asarray(valid)>0)&(np.asarray(actor)==0)
    m &= ~veto_mask(ticks[i],k,t,v['exposure_offset_ms']*.001)[0]
    y,x=np.nonzero(m)
    rays=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(k).T
    xyz=(rays*z[y,x,None])@t[:3,:3].T+t[:3,3]
    return xyz,sem[y,x]==0


def fuse(index,ticks,plans,receipt,i,name):
    d=np.asarray(plans[i]["ego_delta_map_m"])
    v=index[i,name]
    k,t=camera(index,ticks,i,name,d)
    folder=CASE/'native/right10'/name
    native=load_json(pinned(folder/'complete.json',receipt['receipts'][name]))["rows"][i]
    require(native["raw"]==i and np.max(abs(k-native['K']))<1e-8 and
            np.max(abs(t-native["camera"]))<1e-8 and
            native["timestamp_us"]==ticks[i]["timestamp_us"],"target S1 camera mismatch")
    veto,boxes=veto_mask(ticks[i],k,t,v["exposure_offset_ms"]*.001)
    with Image.open(pinned(folder/('raw%03d'%i)/'owner.png',native['files']['owner.png'])) as im:
        actor=np.asarray(im)>0
    # Per timestamp take nearest z over the three cameras, then require agreement
    # between at least two distinct raw timestamps. The target is withheld.
    donors=[j for j in range(max(i-2,0),min(i+3,199)) if j!=i and
            all(index[j,c]['train'] for c in CAMS)]
    zs=[]; roads=[]
    for j in donors:
        depth=np.full(SHAPE,np.inf)
        road=np.full(SHAPE,np.inf)
        for c in CAMS:
            xyz,isroad=measured(index,ticks,j,c)
            p=(xyz-t[:3,3])@t[:3,:3]
            pos=p[:,2]>NEAR
            p=p[pos]
            uv=p@k.T
            x,y=np.rint(uv[:,:2]/p[:,2:]).astype(int).T
            ok=(x>=0)&(x<SHAPE[1])&(y>=0)&(y<SHAPE[0])
            np.minimum.at(depth,(y[ok],x[ok]),p[ok,2])
            ok &= isroad[pos]
            np.minimum.at(road,(y[ok],x[ok]),p[ok,2])
        zs.append(depth)
        roads.append(road)
    require(len(donors)>=2,"fewer than two distinct training timestamps")
    zs=np.stack(zs)
    z=zs.min(0)
    votes=np.isfinite(zs)&(zs<=z+.20)
    n=votes.sum(0)
    # If support conflicts in depth, suppress this target instead of voting through an edge.
    valid=(n>=2)&(n==np.isfinite(zs).sum(0))&~veto&~actor
    ground=np.any(votes&(np.stack(roads)<=z+.2),axis=0)&valid
    forbid=veto|actor
    out=np.where(valid,np.where(votes,zs,0.).sum(0)/n.clip(1),0.)
    require(np.isfinite(out).all() and valid.any() and not valid[forbid].any(),"static support")
    return dict(z_m=out,ground=ground,valid=valid,forbid=forbid,K=k,T=t,raw=i,camera=name),dict(
        raw=i,camera=name,donor_raw=donors,unmasked_owner_risk_px=int((veto&~actor).sum()),
        masked_dynamic_px=int(forbid.sum()),eligible_static_px=int(valid.sum()),
        protected_ground_px=int(ground.sum()),eligible_non_ground_px=int((~ground&valid).sum()),
        ped31_veto_xyxy_exclusive=boxes.get("hwjbzpqVKF5st6Cw21qCyg"),masked_depth_overlap_px=int(valid[forbid].sum()))


if __name__=="__main__":
    scene=geometry()
    rows=[fuse(*scene,i,c)[1] for c in CAMS for i in FOUR]
    require(all(r["ped31_veto_xyxy_exclusive"] for r in rows if r["raw"] in [51,58] and
                r["camera"]=="front"),"pedestrian 31 missing from veto")
    print(json.dumps(dict(stage="sparse_static_depth_four_cpu",model=MODEL,case="right10",
           resolution=[480,320],mask="all projected dynamic boxes plus native owner",
           support="train-only neighbour LiDAR. Min 2 raw votes, 20 cm window, no conflicting depths.",
           notes="Conservative rectangles can include background. Counts measure mask support, not visibility.",
           rows=rows,peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=1))
