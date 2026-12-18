"""From /root/autodl-tmp/_wsjob/scene065_nvs_20261218, run drivingeditor Python -B.

One sweep per query. No file writes, photometric transfers or model calls.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import hashlib
import json
import itertools
from pathlib import Path
import numpy as np

track="hwjbzpqVKF5st6Cw21qCyg"
job=Path.cwd()
data=job.parent/"OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065/instances/instances_info.json"
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
meta=read(job/"checks/inputs.json")
assert sha(data)==meta["instances"] and meta["case"]=="right10"
actors=read(data)
ped,=[int(k) for k,v in actors.items() if v["id"]==track]


def boxes(i):
    for key,obj in actors.items():
        tags=obj["frame_annotations"]
        if i in tags["frame_idx"]:
            j=tags["frame_idx"].index(i)
            yield int(key),(np.asarray(tags["obj_to_world"][j]),np.asarray(tags["box_size"][j]))


def screen(xyz,tags,view,points):
    pose=np.array(view["T_target"])
    K=np.array(view["K"])
    crop=np.array([[832/1920,0,-.5],[0,555/1280,-38.5],[0,0,1]])
    def project(x):
        p=(x-pose[:3,3]) @ pose[:3,:3]
        q=p @ (crop@K).T
        return q[:,:2]/np.maximum(q[:,2:],.01),p[:,2]
    uv,z=project(xyz)
    ip=np.floor(uv+.5).astype(int)
    inside=(z>1)&(ip>=0).all(1)&(ip<[832,480]).all(1)
    ok=inside&(tags==ped)
    if not ok.any():
        return dict(in_view=0)
    pix=ip[:,0]+832*ip[:,1]
    other=inside & (tags!=ped)
    depths=np.full(832*480,np.inf)
    np.minimum.at(depths,pix[other],z[other])
    loc=ip[ok]
    near=loc[:,None,:]+np.array(list(itertools.product((-1,0,1),repeat=2)))
    near=np.clip(near,[0,0],[831,479])
    blocker=depths[near[:,:,0]+832*near[:,:,1]].min(1)
    keep=blocker>=z[ok]-.35
    bb,_=project(points)
    xy=uv[ok]
    dxdy=np.ptp(bb,axis=0)
    scale=np.ptp(xy,axis=0)/dxdy
    occupied=len(np.unique(pix[ok][keep]))
    return dict(in_view=int(ok.sum()),pixel_extent=np.round(np.r_[xy.min(0),xy.max(0)],2).tolist(),
        projected_box=np.round(np.r_[bb.min(0),bb.max(0)],2).tolist(),
        width_height_fraction=np.round(scale,3).tolist(),distinct_pixels=len(np.unique(pix[ok])),
        nearer_non_person_points=int((~keep).sum()),unknown_depth_points=int(np.isinf(blocker).sum()),
        candidate_pixels=occupied,point_to_box_area=round(float(occupied/np.prod(dxdy)),4))


def measure(i):
    f=job/f"data/sweeps/{i:03d}.npz"
    m=f.with_suffix(".json")
    assert sha(m)==meta["sweep_hashes"][str(i)]
    ledger=read(m)
    assert ledger["raw"]==i and ledger["sha"]==sha(f) and ledger["adapter"]==meta["adapter"]
    with np.load(f,allow_pickle=False) as d:
        local,tags,rgb=d["local"],d["actor"],d["rgb"]
    same=tags==ped
    body=local[same].copy()
    assert len(body)==ledger["ped31_colored"]>0 and rgb[same].shape==(len(body),3)
    assert np.isfinite(body).all() and rgb.dtype==np.uint8
    poses=dict(boxes(i))
    T,size=poses[ped]
    assert (np.abs(body)<=size/2+.05001).all()
    for k in np.unique(tags):
        if k<0:
            continue
        t,_=poses[k]
        match=tags==k
        local[match]=local[match]@t[:3,:3].T+t[:3,3]
    corners=np.array(list(itertools.product((-.5,.5),repeat=3)))*size
    corners=corners@T[:3,:3].T+T[:3,3]
    views={c:screen(local,tags,v,corners) for c,v in ledger["views"].items()}
    front=views["front"]
    valid=front["candidate_pixels"]>=20 and front["width_height_fraction"][1]>=.5 and not front["nearer_non_person_points"]
    return dict(raw=i,raw_points=ledger["ped31_raw"],painted=len(body),sha256=ledger["sha"],
                local_span_m=np.round(np.ptp(body,axis=0),3).tolist(),box_m=size.round(3).tolist(),
                targets=views,eligible_for_manual_probe=valid,appearance_accepted=False)

if __name__=="__main__":
    rows=[measure(i) for i in (39,51,58,77)]
    print(json.dumps(dict(track=track,instance_key=ped,inputs_sha256=sha(job/"checks/inputs.json"),
        presentation="right10, 832x480. Original coloured LiDAR returns in the 5 cm padded track box, one sweep at a time.",
        screen="Optional probe only, default off. At least 20 distinct pixels, half box height span and zero competing returns >0.35 m nearer within a 3x3 neighbourhood.",
        limitations="No neighbouring time samples or copied image patches. Sparse static and dynamic occluders may be missed. The padded box can contain background or road points. Unknown depth is not proof of visibility.",
        enabled=False,rows=rows),indent=1,allow_nan=False))
