"""Candidate, not enabled in the trained baseline. Add to routed immediately after add_road_gradient."""
from pathlib import Path
import hashlib,io,json,functools
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/root/HypoRender/_remote/s1_directed_split_20261226')
CAM='CAM_FRONT_RIGHT'
MANIFEST='4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9'
def read(p,h):
    b=Path(p).read_bytes()
    if hashlib.sha256(b).hexdigest()!=h:raise ValueError(p)
    return b
spec=json.loads(read(ROOT/'records/targets.json',MANIFEST))
assert spec['train_only'] and spec['camera']==CAM
@functools.lru_cache(maxsize=160)
def data(i):
    if i%5==4 or not 0<=i<199:raise ValueError('expected S1 training time')
    k=f'{i:03}_{CAM}.npy'
    row=spec['rows'][k]
    a=np.load(io.BytesIO(read(Path(spec['folder'])/k,row['sha'])),allow_pickle=False)
    assert row['raw']==i and a.shape==(row['n'],2) and a.dtype==np.float32
    ix,z=torch.from_numpy(a).T
    assert (ix==ix.long()).all() and (ix[1:]>ix[:-1]).all()
    assert (ix>=0).all() and (ix<480*320).all() and (z>1).all() and (z<65).all()
    return ix.long(),z
def term(p,index,z,scale,step):
    # Reuse S1 frontal depth units, smooth L1, weight and warmup only.
    # Normalize on the fixed target sample count to keep the scale stable with varying opacity.
    alpha=p['static_alpha'].reshape(-1)[index]
    premul=p['static_depth'].reshape(-1)[index]
    use=(alpha.detach()>=.1)
    tol=(.25+.01*z)
    pred=premul/alpha.clamp_min(.1)/scale
    l=F.smooth_l1_loss(pred/tol,z/tol,reduction='none')
    loss=.05*min(1.,step/1000.)*(l*use).sum()/max(1,len(index))
    if not torch.isfinite(loss):raise FloatingPointError('road depth')
    return loss,use
def add_median_depth(p,cam,routed,stats,bundle):
    if cam.camera_name!=CAM:return routed
    ix,z=data(cam.raw)
    if not hasattr(cam,'_road_color_only'):raise ValueError('route after add_road_gradient')
    mask,_,i,c=cam._road_color_only
    if i!=cam.raw or c!=CAM:raise ValueError('stale camera metadata')
    stats.update(median_target=len(ix),median_valid=0,median_depth=0.)
    if not len(ix):return routed
    if not hasattr(cam,'_road_static_depth'):
        uv=ix.to(mask.device)
        assert mask.reshape(-1)[uv].all()
        assert not cam.valid_pixels.detach().reshape(-1)[uv.to(cam.valid_pixels.device)].bool().any()
        cam._road_static_depth=i,uv,z.to(mask.device)
    t,u,y=cam._road_static_depth
    assert i==t and p['static_depth'].shape==p['static_alpha'].shape==(1,320,480)
    value,use=term(p,u,y,bundle.scale,bundle.step)
    assert value.requires_grad
    stats.update(median_valid=int(use.sum()),median_depth=float(value.detach()))
    return routed+value
