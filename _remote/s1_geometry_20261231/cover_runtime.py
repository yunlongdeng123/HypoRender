"""Install only in training. No changes to checkpoint layout or render/evaluation code."""
from pathlib import Path
import numpy as np
import torch,hashlib,json,io
from functools import lru_cache
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
N=Path('/root/autodl-tmp/_wsjob')/Path(__file__).resolve().parent.name/'cover'
def read(name):
    data=(N/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest()['files'][name]
    with np.load(io.BytesIO(data),allow_pickle=False) as f:return dict(f.items())
@lru_cache(None)
def manifest():
    return json.loads((N/'manifest.json').read_bytes())
@torch.no_grad()
def place(m):
    z=read('overlay.npz')
    n=manifest()['initial']
    ids=torch.as_tensor(z['rows'],device=m._xyz.device,dtype=torch.long)
    assert not m.optimizer.state and len(m._xyz)==n['static_count']
    assert len(ids)==n['reassigned'] and ids.max()<n['ordinary']
    assert torch.equal(m.research_uid[ids],ids)
    x=m._xyz[ids].detach().cpu().numpy()
    assert np.max(abs(x-z['old']))<1e-6
    rec=z['observations']
    def assign(key,data):
        p=getattr(m,key)
        a=torch.as_tensor(np.ascontiguousarray(data),device=p.device,dtype=p.dtype)
        assert a.shape==p[ids].shape and torch.isfinite(a).all()
        p.index_copy_(0,ids,a)
    assign('_xyz',z['xyz'])
    assign('_rotation',z['rotation'])
    assign('_scaling',np.log(z['sigma']))
    assign('_features_dc',((rec['rgb'].astype('f')/255-.5)/.28209479177387814)[:,None,:])
    assign('_t',(rec['raw']*.02-1.98)[:,None])
    # Real colour and measured surface, with modest initial alpha reserved for these new points.
    assign('_opacity',np.full((len(ids),1),np.log(.1/.9)))
    return {'overlay':manifest()['files']['overlay.npz'],'reassigned':len(ids),'max_error':float(np.max(abs(x-z['old'])))}
@lru_cache(maxsize=32)
def rays(i):return read(f'rays_{i:03}.npz')['hits']
@lru_cache(maxsize=597)
def supervision(i,c):
    k=CAMS.index(c);d=rays(i)
    d=d[d['cam']==k]
    m=read(f'road_{i:03}_{k}.npz')
    ix=np.unique(d['pix'],return_index=True)[1]
    def mask(name):return np.unpackbits(m[name]).astype(bool)
    return torch.from_numpy(d['pix'][ix].astype('i8')),torch.from_numpy(d['depth'][ix]),torch.from_numpy(np.flatnonzero(mask('nearby')).astype('i8')),torch.from_numpy(np.flatnonzero(mask('reveal')).astype('i8'))
def loss(p,cam,stats,scale):
    alpha=p['static_alpha'].reshape(-1)
    pix,z,near,extra=[x.to(alpha.device,non_blocking=True) for x in supervision(cam.raw,cam.camera_name)]
    a=alpha[pix]
    pred=p['static_depth'].reshape(-1)[pix]/a.clamp_min(1e-5)/scale
    # Estimate depth only where a surface is present; support gradients act immediately.
    depth=(((pred-z).abs()/(.5+.02*z)).clamp_max(2.)*(a.detach()>.1)).sum()/max(1,len(pix))
    sparse=torch.relu(.9-a).sum()/max(1,len(pix))
    road=torch.relu(.9-alpha[near]).sum()/max(len(near),alpha.numel()//16)
    rgb=p['render_s'].reshape(3,-1)[:,extra]
    target=cam.original_image.to(rgb).reshape(3,-1)[:,extra]
    color=(rgb-target).abs().sum()/(3*alpha.numel())
    term=.01*depth+.04*sparse+.025*road+.8*color
    stats.update(covered_rays=len(pix),covered_road=len(near),covered_extra_color=len(extra),covered_term=float(term.detach()))
    if not torch.isfinite(term):raise FloatingPointError('Static support loss')
    return term
def install(tr):
    apply=tr.apply_capture_mask
    route=tr.route
    def changed(s,*args):
        result=apply(s,*args)
        result['static_support']=place(s)
        return result
    def routed(p,cam,r,stats,b,shift,engineering):
        r,clean=route(p,cam,r,stats,b,shift,engineering)
        assert clean is None
        return r+loss(p,cam,stats,b.bank.scale),clean
    tr.apply_capture_mask=changed
    tr.route=routed
