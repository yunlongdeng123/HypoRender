"""C keeps the B depth derivative on geometry, recomputes opacity gradient from the A objective."""
from pathlib import Path
import torch
from median_depth import add_median_depth
from surface_loss import add_surface
ARM=Path(__file__).resolve().parents[2].name
assert ARM in ('C','D','E')
def route(p,cam,routed,stats,b,shift,engineering):
    arm=('C','D','E')[b.step%3] if engineering else ARM
    if cam.camera_name!='CAM_FRONT_RIGHT':return routed,None
    before=routed
    routed=add_median_depth(p,cam,routed,stats,b)
    stats['surface_arm']=arm
    if not stats['median_target']:return routed,None
    if arm=='C':return routed,before
    return add_surface(p,cam,routed,stats,b,arm=arm,shift=shift),None
def opacity_base(clean,non_rgb,param):
    if clean is None:return None
    grad,=torch.autograd.grad(non_rgb+clean,param,retain_graph=True)
    assert grad.shape==param.shape and torch.isfinite(grad).all()
    return grad.detach()
@torch.no_grad()
def isolate_opacity(clean,param,stats):
    if clean is None:return
    assert stats['surface_arm']=='C' and param.grad is not None
    stats['opacity_excluded_l2']=float((param.grad-clean).norm())
    stats['opacity_retained_l2']=float(clean.norm())
    param.grad=clean.clone()
    assert torch.equal(param.grad,clean)

