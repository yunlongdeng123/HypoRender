"""Optional local-centre partial of the existing dynamic visibility objective."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
V=H.parent/'s1_visibility_20270101'
sys.path.insert(0,str(V))
import visibility_runtime as base
from visibility_runtime import torch

class Partial(torch.autograd.Function):
    @staticmethod
    def forward(ctx,scalar,xyz,grad):
        ctx.save_for_backward(grad)
        return scalar.clone()
    @staticmethod
    def backward(ctx,upstream):
        return upstream,upstream*ctx.saved_tensors[0],None

def constrain(parts,params,screen,xyz,enabled,stats):
    pos,negative,edge=parts
    previous=screen.grad
    screen.grad=None
    try:
        a,b,c=[torch.autograd.grad(t,params+(xyz,),retain_graph=True) for t in parts]
    finally:
        screen.grad=previous
    # Same guard for opacity/size as in the frozen control. Only the local
    # position uses d(pos+negative), exactly as in the geometry experiment.
    op,size=[g+base.limit(h,r) for g,h,r in zip(a[:2],b[:2],c[:2])]
    coord=a[2]+b[2]
    val=(pos+negative).detach()
    norms=torch.stack([q.detach().norm() for q in (val,op,size,a[2],b[2],coord)])
    if not torch.isfinite(norms).all():raise FloatingPointError('nonfinite partial')
    nums=norms.tolist()
    stats.update(center_positive=nums[3],center_negative=nums[4],center_available=nums[5],
                 center_injected=nums[5] if enabled else 0.)
    shape=base.OnlyShape.apply(val,*params,op.detach(),size.detach())
    return Partial.apply(shape,xyz,coord.detach()) if enabled else shape

def install(tr,enabled):
    """One arm per process. Leave the native optimiser and its LR schedule intact."""
    assert type(enabled) is bool and not hasattr(tr,'visibility_evidence')
    assert base.__file__==str(V/'visibility_runtime.py')
    original=base.objective
    native=base.isolate
    def joint(b,cam,p,d,stats,actors):
        assert base.isolate is native
        params=(b.dynamic._opacity,b.dynamic._scaling)
        def partial(parts,pars,screen):
            assert all(x is y for x,y in zip(pars,params))
            return constrain(parts,pars,screen,b.dynamic._xyz,enabled,stats)
        base.isolate=partial
        try:
            out=original(b,cam,p,d,stats,actors)
        finally:
            base.isolate=native
        assert 'center_injected' in stats
        return out
    base.objective=joint
    base.install(tr)

def test():
    """Check scalar, gradient isolation and preservation of retained screen buffers."""
    torch.manual_seed(331)
    u,s,x,color,pose=[torch.randn(7,3,dtype=torch.float64,requires_grad=True) for _ in range(5)]
    screen=x*pose+color
    screen.retain_grad()
    parts=((screen*u+s).square().sum(),(u-s*screen).sum(),(s-u+screen).sum())
    target=torch.autograd.grad(sum(parts[:2]),x,retain_graph=True)[0]
    screen.grad=stored=torch.ones_like(screen)
    ref=base.isolate(parts,(u,s),screen)
    g0=torch.autograd.grad(ref,(u,s))
    for flag in [False,True]:
        stats={}
        y=constrain(parts,(u,s),screen,x,flag,stats)
        assert y.item()==ref.item() and screen.grad is stored
        gs=torch.autograd.grad(0.27*y,(u,s,x,color,pose,screen),allow_unused=True)
        assert all(q is None for q in gs[3:]) and screen.grad is stored
        for q,r in zip(gs,g0):torch.testing.assert_close(q,.27*r)
        if flag:torch.testing.assert_close(gs[2],.27*target)
        else:assert gs[2] is None
        assert (stats['center_injected']>0)==flag
    print('PASS partial')
if __name__=='__main__':test()
