"""S1 right-road D/E. Three passive 24-channel passes on the original static state.

Only visible mass from entire optical-Z bins inside the measured tolerance is
eligible for the coverage reward. Bins straddling either boundary are neutral.
No gradient through bin selection. The B term remains responsible for continuous
depth migration. A ray with no contributing primitive has no raster derivative.
"""
import torch

CAM='CAM_FRONT_RIGHT'
WIDTH=24
PASSES=3
BINS=WIDTH*PASSES
COVER=.8
WEIGHT=.05
_AUDITED=set()


def tolerance(z):
    return .15+.025*z


@torch.no_grad()
def windows(z):
    """Log bins in Z+6. The tolerance .025*(Z+6) has fixed relative width."""
    z=z.detach()
    tau=tolerance(z)
    lo,hi=z-tau,z+tau
    # Two outer guard bins extend to infinity. All targets and both
    # tolerance endpoints are inside the 70 finite bins.
    a=torch.log1p((lo.min().double()-1e-4)/6.)
    b=torch.log1p((hi.max().double()+1e-4)/6.)
    q=torch.linspace(0.,1.,BINS-1,dtype=torch.float64,device=z.device)
    edges=(6.*torch.expm1(a+(b-a)*q)).to(z)
    left=torch.cat((edges.new_full((1,),-torch.inf),edges))[:,None]
    right=torch.cat((edges,edges.new_full((1,),torch.inf)))[:,None]
    good=(left>=lo)&(right<=hi)
    early=(right<=lo)
    center=(left<=z)&(z<right)
    if not ((center&good).any(dim=0).all() & (edges.diff()>0).all()):
        raise ValueError('Inadequate depth discretization for the active targets')
    return edges,good,early


def histogram(state,cam,bundle,pixel,edges,raster):
    """pass j carries bins 24*j..24*j+23, with identical visibility each time."""
    # Keep exactly the B view's visibility, mask, means, covariances and opacity.
    # The additional screen tensor from each pass is independent of the original.
    auxiliary=dict(state)
    f=state['features']
    assert f.shape==(len(state['means3D']),23) and f.dtype==torch.float32
    assert edges.dtype==f.dtype
    with torch.no_grad():
        ids=torch.bucketize((f[:,-2]/bundle.scale).contiguous(),edges,right=True)
        which=ids//WIDTH
        channel=(ids%WIDTH)[:,None]
        auxiliary.update(colors_precomp=torch.zeros_like(state['means3D']),shs=None)
    parts=[]
    for j in range(PASSES):
        with torch.no_grad():
            value=(which==j).to(f.dtype)*f[:,-1]
            feat=f.new_zeros((len(f),WIDTH))
            feat.scatter_(1,channel,value[:,None])
            auxiliary['features']=feat
        _,buffer,_,_=raster(cam,bundle.args,bundle.static.active_sh_degree,auxiliary,retain=False)
        assert buffer.shape==(WIDTH,cam.image_height,cam.image_width)
        parts.append(buffer.reshape(WIDTH,-1).index_select(1,pixel))
    return torch.cat(parts,dim=0)


def loss_terms(hist,good,early,step):
    near=(hist*good).sum(0)
    free=(hist*early).sum(0)
    weight=WEIGHT*min(1.,float(step)/1000.)
    # Fixed sample count. No alpha gate on the coverage shortfall.
    cover=weight*torch.relu(1.-near/COVER).square().mean()
    empty=weight*free.square().mean()
    return cover,empty,near,free


def audit(term,opacity,stats,arm,key):
    """First nonzero isolated gradient per arm and term. Leaves optimizer .grad unchanged."""
    if (arm,key) in _AUDITED or not term.detach().item()>0:
        return
    grad,=torch.autograd.grad(term,opacity,retain_graph=True)
    norm=grad.detach().norm()
    if not torch.isfinite(norm):
        raise FloatingPointError(key)
    if float(norm)>0:
        stats[key]=float(norm)
        _AUDITED.add((arm,key))


def add_surface(p,cam,routed,stats,bundle,arm,shift=None):
    if arm not in ('D','E'):
        raise ValueError(arm)
    if cam.camera_name!=CAM:
        return routed
    n=stats['median_target']
    stats.update(surface_target=n,surface_loss=0.,surface_mass=0.,surface_free_loss=0.,
                 surface_free_mass=0.,surface_partition_error=0.,surface_ge50=0)
    if not n:
        return routed
    raw,ix,z=cam._road_static_depth
    assert raw==cam.raw and 0<=raw<199 and raw%5!=4 and len(ix)==len(z)==n
    # No extra scene call or random samples. The state was prepared using this
    # exact training time shift, camera and active primitive population.
    state=p['_surface_state']
    from pair_render import raster
    edges,good,early=windows(z)
    hist=histogram(state,cam,bundle,ix,edges,raster)
    alpha=p['static_alpha'].detach().reshape(-1).index_select(0,ix)
    error=(hist.detach().sum(0)-alpha).abs().max()
    cover,empty,near,free=loss_terms(hist,good,early,bundle.step)
    if not (torch.isfinite(cover)&torch.isfinite(empty)&(error<=5e-5)):
        raise FloatingPointError(('S1 static visibility partition',float(error)))
    assert cover.requires_grad and empty.requires_grad
    stats.update(surface_loss=float(cover.detach()),surface_mass=float(near.detach().mean()),
                 surface_free_mass=float(free.detach().mean()),surface_partition_error=float(error),
                 surface_ge50=int((near.detach()>=.5).sum()))
    audit(cover,state['opacities'],stats,arm,'surface_opacity_grad_l2')
    result=routed+cover
    if arm=='E':
        stats['surface_free_loss']=float(empty.detach())
        audit(empty,state['opacities'],stats,arm,'surface_free_opacity_grad_l2')
        result=result+empty
    return result

