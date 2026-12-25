"""Extend visible-actor opacity supervision at measured free rays only."""
import io,hashlib,json,functools
from pathlib import Path
import torch
import numpy as np
from components import rotation
from common import ACTORS
from road_masks import sides,fetch

ROOT=Path(__file__).resolve().parents[3]
SOURCE=Path('/root/HypoRender/_remote/s1_visibility_loss_20261225/records/rays.json')
def verified(f,h):
    b=f.read_bytes()
    if hashlib.sha256(b).hexdigest()!=h:raise RuntimeError(str(f))
    return b
spec=json.loads(verified(SOURCE,'b5d724f892a3abf6deb22d19313f142e2185a8224c4c8e16a540f9754302b531'))
assert spec['actors']==ACTORS and spec['train_only'] and spec['top_first_only']
assert len(spec['rows'])==320

@functools.lru_cache(maxsize=320)
def data(i,c):
    if i%5==4 or c not in sides:raise ValueError('training sides only')
    key=f'{i:03}_{c}.npy'
    row=spec['rows'][key]
    a=np.load(io.BytesIO(verified(Path(spec['folder'])/key,row['sha'])),allow_pickle=False)
    assert a.shape==(row['n'],3) and a.dtype==np.float32 and np.isfinite(a).all()
    pixel,actor,z=torch.from_numpy(a).T
    ix=pixel.long();j=actor.long()
    assert torch.equal(ix.float(),pixel) and torch.equal(j.float(),actor)
    assert (ix>=0).all() and (ix<480*320).all() and (j>=0).all() and (j<len(ACTORS)).all()
    assert torch.unique(ix).numel()==len(ix) and (z>1).all() and (z<80).all()
    assert fetch(i,c)[0].view(-1)[ix].all()
    return ix,j,z

def measured_penalty(feature,ix,j,z,far,active,weight):
    # The bounds are selection evidence. Never drive a pose by changing the gate.
    earlier=active[j] & (far.detach()[j]<z-spec['margin_m']-spec['margin_relative']*z)
    a=feature[5:].reshape(len(ACTORS),-1)[j,ix]
    mass=a*earlier.to(a.dtype)
    return weight*mass.square().sum()/(480*320),earlier,mass

def visibility_term(b,p,cam,stats):
    key=(cam.raw,cam.camera_name)
    if not hasattr(cam,'_measured_free'):
        row=data(*key)
        ix=row[0]
        assert not cam.valid_pixels.cpu().bool().view(-1)[ix].any()
        cam._measured_free=(key,tuple(t.to(p['feature'].device) for t in row))
    old,(ix,j,z)=cam._measured_free
    assert old==key and cam.raw%5!=4 and key[1] in sides
    stats.update(ray_count=len(ix),ray_active=0,ray_loss=0.,ray_a3=0,ray_alpha_sum=0.)
    if not len(ix):return 0.
    with torch.no_grad():
        pos,q,av=b.bank.pose(cam.timestamp)
        axis=cam.world_view_transform[:3,2]
        centre=(pos@axis+cam.world_view_transform[3,2])/b.scale
        span=b.bank.half_dims/b.scale+b.args.editable_init_box_margin_m
        far=centre+((axis@rotation(q)).abs()*span).sum(-1)
    loss,take,mass=measured_penalty(p['feature'],ix,j,z,far,av,b.args.hybrid_lambda_dynamic_opacity)
    assert loss.requires_grad and loss.isfinite()
    stats.update(ray_active=int(take.sum()),ray_a3=int((take&(j==ACTORS.index(4))).sum()),
        ray_loss=float(loss.detach()),ray_alpha_sum=float(mass.detach().sum()))
    return loss
