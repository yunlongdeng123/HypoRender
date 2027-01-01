"""Opt-in training adapter. No inference branch and no extra optimizer state."""
from pathlib import Path
from functools import lru_cache
import hashlib, json, io
import torch
import numpy as np
from policy import BINS, BETA, FLOOR, EPS, bucket

HERE=Path(__file__).resolve().parent
ROOT=Path('/root/autodl-tmp/_wsjob')/HERE.name/'witness'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')

def sha(v):
    return hashlib.sha256(v).hexdigest()

@lru_cache(None)
def manifest():
    data=(ROOT/'manifest.json').read_bytes()
    m=json.loads(data)
    assert len(m['files'])==796 and m['source']==sha((HERE/'witness.py').read_bytes())
    g=HERE.parent/'s1_geometry_20261231'
    assert m['projection']==sha((g/'cover_beams.py').read_bytes())
    for key,digest in m['inputs'].items():
        assert sha((ROOT.parents[1]/g.name/key).read_bytes())==digest
    v=(ROOT.parent/'contour/manifest.json').read_bytes()
    refined=json.loads(v)
    assert refined['witness']==sha(data) and refined['source']==sha((HERE/'contour.py').read_bytes())
    assert set(refined['files'])==set(m['files'])
    return refined['files'],sha(v)

@lru_cache(48)
def maps(raw,k,native):
    assert (k==0)==native, 'training grid mismatch'
    f=f"{raw:03}_{k}{'_native' if native else ''}.npz"
    data=(ROOT.parent/'contour'/f).read_bytes()
    assert sha(data)==manifest()[0][f]['sha']
    with np.load(io.BytesIO(data),allow_pickle=False) as m:
        lab,kind,depth,w,valid,allow=[m[q] for q in ('ids','typ','z','weight','valid','allow')]
    assert lab.shape==(320,480) and np.all((kind>0)==(w>0))
    assert not np.any((kind>0)&((lab!=255)|~valid))
    assert np.isfinite(w).all() and np.isfinite(depth).all()
    assert np.array_equal(depth>0,(kind==1)|(kind==2))
    bins=bucket(np,depth)
    # A missing prefix is not silently promoted to the nearest depth.
    w[(bins<0)&(kind<3)]=0.
    return tuple(torch.from_numpy(q) for q in (lab,kind,bins.astype('i8'),w,valid,allow))

def prefix_features(features,scale):
    # Geometry pass ABI = 21 arbitrary features followed by depth and alpha.
    assert features.ndim==2 and features.shape[1]==len(BINS)+2 and scale>0
    z=features[:,-2:-1].detach()/scale
    marks=(z<z.new_tensor(BINS)).to(features.dtype)
    return torch.cat([marks,features[:,-2:].detach()],1).contiguous()

def penalty(alpha):
    # Bounded near saturation. Optical thickness in the limit EPS -> 0.
    return -torch.log1p(-alpha.clamp(0.,1.)/(1.+EPS))

def terms(visible,prefix,lab,kind,idx,weight,valid,allow,actors):
    assert visible.shape[0]==len(actors) and prefix.shape[0]==len(BINS)
    assert visible.shape[1:]==prefix.shape[1:]==lab.shape==weight.shape==idx.shape==kind.shape
    # Full-scene compositing is needed for a silhouette without a trusted return.
    # At measured depth we explicitly integrate only BEFORE the return.
    front=prefix.gather(0,idx.clamp_min(0)[None])[0]
    selected=torch.where(kind>=3,visible.sum(0),front)
    loss=weight*torch.relu(penalty(selected)-penalty(allow))
    codes=lab.new_tensor(actors)
    mask=(lab[None]==codes[:,None,None])&valid[None]
    core=torch.nn.functional.avg_pool2d(mask.float(),5,1,2,count_include_pad=True)>.999
    rim=mask&~core
    support=-torch.log((visible.clamp(0.,1.)+1.e-4)/1.0001)
    # Normalization counts pixels, not independently varying sparse classes.
    # All actors share the same physical ray: count it only once.
    n=mask.sum()
    wt=.7*mask.float()/n.clamp_min(16)+.3*rim.float()/rim.sum().clamp_min(8)
    pos=(support*wt).sum()
    edge=(support*wt*rim*(visible.detach()<.98)).sum()
    free=BETA*loss.sum()/n.clamp_min(FLOOR)
    return pos,free,edge

class OnlyShape(torch.autograd.Function):
    """Keep these partial derivatives off the pose, appearance and densification screen."""
    @staticmethod
    def forward(ctx,value,op,scale,gop,gscale):
        ctx.save_for_backward(gop,gscale)
        return value.clone()
    @staticmethod
    def backward(ctx,g):
        a,s=ctx.saved_tensors
        return None,g*a,g*s,None,None

def limit(negative,edge):
    return torch.where(negative*edge<0,negative.sign()*torch.relu(negative.abs()-3*edge.abs()),negative)

def isolate(parts,params,screen):
    pos,negative,edge=parts
    term=pos+negative
    # autograd.grad can populate retained non-leaf buffers; restore the RGB screen.
    previous=screen.grad
    screen.grad=None
    try:
        g,h,r=[torch.autograd.grad(t,params,retain_graph=True) for t in (pos,negative,edge)]
        grads=[a+limit(b,c) for a,b,c in zip(g,h,r)]
    finally: screen.grad=previous
    if not torch.isfinite(torch.stack([term.detach(),*(g.norm() for g in grads)])).all():
        raise FloatingPointError('visibility objective')
    return OnlyShape.apply(term.detach(),*params,*[g.detach() for g in grads])

def objective(b,cam,p,d,stats,actors):
    assert b.handoff is None and (cam.image_height,cam.image_width)==(320,480)
    v=p['feature'][5:]
    k=CAMS.index(cam.camera_name)
    lab,kind,idx,w,valid,allow=[a.to(v.device) for a in maps(int(cam.raw),k,bool(cam.legacy_front))]
    assert torch.equal(lab,torch.as_tensor(cam.objects,device=v.device).reshape_as(lab))
    # Reuse precisely the same rolling-shutter-corrected state and sampled time.
    # A separate screen does not enter the native densification ledger.
    if (w>0).any():
        aux=dict(d,features=prefix_features(d['features'],b.scale))
        prefix=b._pass(cam,aux)[1]
    else:
        prefix=v.new_zeros((len(BINS),*lab.shape))
    pos,negative,edge=terms(v,prefix,lab,kind,idx,w,valid,allow,actors)
    term=isolate((pos,negative,edge),(b.dynamic._opacity,b.dynamic._scaling),p['viewspace_points'])
    stats.update(visibility_pos=float(pos.detach()),visibility_free=float(negative.detach()),
                 visibility_pixels=int((w>0).sum()),visibility_step=int(b.step))
    return term

def install(tr):
    """Call once after child597.bind(...,training=True) in an isolated new process."""
    assert __debug__ and not hasattr(tr,'visibility_evidence')
    tr.visibility_evidence=manifest()[1]
    paired,route,ident=tr.dual.paired,tr.route,tr.identity_loss
    def render(b,cam,shift):
        assert 'states' not in b.__dict__
        original=b.states
        found=[]
        def tap(*args,**kwargs):
            s,d=original(*args,**kwargs)
            found.append(d)
            return s,d
        b.states=tap
        try: p,hi=paired(b,cam,shift)
        finally: del b.states
        assert len(found)==1 and '_visibility_state' not in p
        p['_visibility_state']=found[0]
        return p,hi
    def routed(p,cam,r,stats,b,shift,engineering):
        r,clean=route(p,cam,r,stats,b,shift,engineering)
        d=p.pop('_visibility_state')
        p['_visibility_term']=objective(b,cam,p,d,stats,tr.ACTORS)
        return r,clean
    def identity(p,labels,actors):
        base,coverage=ident(p,labels,actors)
        # The standard identity ramp multiplies the combined value in BOTH resolution stages.
        return base+p.pop('_visibility_term'),coverage
    tr.dual.paired=render
    tr.route=routed
    tr.identity_loss=identity
