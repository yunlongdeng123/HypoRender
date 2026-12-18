"""Selective support at silhouette edges. Vehicle and human pose records are immutable."""
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WEIGHT=.55
@lru_cache(maxsize=2)
def extra(split):
    if split not in ('train','val'):raise ValueError(split)
    with np.load(ROOT/'occlusion'/('extra_'+split+'.npz'),allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    if not np.all((d['raw']%5==4)==(split=='val')):raise ValueError('mixed fold')
    if not np.all((0<=d['raw'])&(d['raw']<199)):raise ValueError('frame range')
    xy=np.floor(d['uv']+.5).astype(int)
    assert (xy>=0).all() and (xy<[480,320]).all()
    assert (d['depth']>0).all() and np.isfinite(d['local']).all()
    assert d['rgb'].dtype==np.uint8
    assert len(set(zip(d['raw'],d['lidar_index'])))==len(xy)
    assert len(set(zip(d['raw'],xy[:,0],xy[:,1])))==len(xy)
    d['xy']=xy
    return d

def add_train(t):
    ext=extra('train')
    old=np.repeat(t['raw'],np.diff(t['offsets']))
    assert not set(zip(old,t['lidar_index']))&set(zip(ext['raw'],ext['lidar_index']))
    times=np.concatenate((old,ext['raw']))
    order=times.argsort(kind='stable')
    n=len(ext['raw'])
    for k,tail in dict(local=ext['local'],rgb=ext['rgb'],camera=np.ones(n,np.uint8),
                       confidence=np.full(n,WEIGHT,np.float32)).items():
        t[k]=np.concatenate((t[k],tail))[order]
    t['offsets']=np.r_[0,np.cumsum(np.bincount(times.astype(int),minlength=199)[t['raw']])]
    assert t['offsets'][-1]==len(times)
    return t

def allow_evidence(mask,cam):
    # Reproject to the actual training camera, including the legacy front view.
    if cam.raw%5==4:raise ValueError('validation in appearance path')
    if cam.camera_name!='CAM_FRONT':return
    from initial import guard
    t=extra('train')
    idx=t['raw']==cam.raw
    if not idx.any():return
    transform,scale,_=guard.geometry(guard.OLD)
    with np.load(ROOT/'observations/poses.npz',allow_pickle=False) as data:
        a=transform@data['T_source_actor'][cam.raw]
    xyz=t['local'][idx]@a[:3,:3].T+a[:3,3]
    w2c=guard._array(cam.world_view_transform)
    camera=xyz@w2c[:3,:3]+w2c[3,:3]
    d=camera[:,2]
    xy=np.floor(camera[:,:2]/d[:,None]*[cam.fx,cam.fy]+[cam.cx,cam.cy]).astype(int)
    keep=(d>0)&(xy>=0).all(1)&(xy<[480,320]).all(1)
    x,y=xy[keep].T
    labels=guard._array(cam.objects).reshape(320,480)[y,x]
    z=guard._array(cam.pts_depth).reshape(320,480)[y,x]
    ok=((labels==0)|(labels==255))&((z<=0)|(z>=d[keep]-.35*scale))
    mask[y[ok],x[ok]]=True

def add_evaluation(raw,xyxy,mask,support):
    d=extra('val' if raw%5==4 else 'train')
    xy=d['xy'][d['raw']==raw]
    if len(xy):
        from evaluation.baseline import _box
        x,y=xy.T
        if mask is None:mask=_box(xyxy)
        assert not support[y,x].any()
        support[y,x]=WEIGHT
    return mask
