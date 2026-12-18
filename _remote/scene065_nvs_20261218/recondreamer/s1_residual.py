"""Independent S1 port of the pose-conditioned residual idea in ReconDreamer++.

This is a candidate for a differentiable FullRenderer, never the inference-only
Backend._query. No in-place writes to the checkpoint, optimizer or actor bank.
Only selected static rows enter the MLP. Never approve a generated image based
on its own RGB residual. Quality and task acceptance must be provided externally.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Support:
    # Fixed per-raw row policy across the three views, in FullRenderer.states order.
    # The unknown and dynamic classes are excluded from BOTH trainable heads.
    static: torch.Tensor
    ground: torch.Tensor
    geometric: torch.Tensor

    def validate(self,n):
        for a in (self.static,self.ground,self.geometric):
            if a.dtype != torch.bool or a.shape != (n,):
                raise ValueError('invalid row mask')
        if (self.geometric & (~self.static | self.ground)).any():
            raise ValueError('geometry permitted only on measured non-ground static rows')


@torch.no_grad()
def select_rows(xyz_model, scale, views, receivers, verified_non_ground=None):
    """Form one shared policy for all three cameras of a single original timestamp.
    views maps each camera name to (edited camera, support.fuse result dictionary).
    xyz_model is the canonical static S1 tensor, in FullRenderer.states row order.
    A missing trusted 3D non-ground mask keeps every centre fixed.
    """
    if set(views)!={'front','front_left','front_right'} or len({c.raw for c,_ in views.values()})!=1:
        raise ValueError('incomplete or asynchronous rig')
    if xyz_model.ndim!=2 or xyz_model.shape[1]!=3 or not 0<scale<1:
        raise ValueError('invalid S1 geometry')
    device=xyz_model.device
    eligible=torch.zeros(len(xyz_model),dtype=torch.bool,device=device)
    veto=torch.zeros_like(eligible)
    ground=torch.zeros_like(eligible)
    ground[receivers]=True
    for name,(cam,geometry) in views.items():
        if geometry['raw']!=cam.raw or geometry['camera']!=name:
            raise ValueError('projection key mismatch')
        K=torch.as_tensor(geometry['K'],device=device,dtype=xyz_model.dtype)
        depth=torch.as_tensor(geometry['z_m'],device=device,dtype=xyz_model.dtype)
        fields={k:torch.as_tensor(geometry[k],device=device) for k in ('valid','forbid','ground')}
        if any(v.shape!=depth.shape or v.dtype!=torch.bool for v in fields.values()):
            raise ValueError('geometry support grid mismatch')
        v=cam.world_view_transform
        h,w=depth.shape
        for begin in range(0,len(xyz_model),65536):
            points=xyz_model[begin:begin+65536]@v[:3,:3]+v[3,:3]
            z=points[:,2]/scale
            pix=points@K.T
            x,y=(pix[:,:2]/pix[:,2:].clamp_min(1.e-8)).round().long().unbind(1)
            ids=torch.where((z>0)&(x>=0)&(x<w)&(y>=0)&(y<h))[0]
            x,y=x[ids],y[ids]
            ok=fields['valid'][y,x]&((depth[y,x]-z[ids]).abs()<=.20)
            rows=begin+ids
            veto[rows]|=fields['forbid'][y,x]
            ground[rows]|=fields['ground'][y,x]
            eligible[rows]|=ok
    eligible &= ~veto
    if verified_non_ground is None:
        verified_non_ground=torch.zeros_like(eligible)
    if verified_non_ground.shape!=eligible.shape or verified_non_ground.dtype!=torch.bool:
        raise ValueError('missing trusted row labels')
    return Support(eligible,ground,eligible & verified_non_ground & ~ground)


class Branch(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.pose=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width))
        self.space_time=nn.Sequential(nn.Linear(12,width),nn.SiLU(),nn.Linear(width,width))
        self.out=nn.Linear(width,3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,xyz,time,delta):
        x=torch.cat((xyz,xyz.new_full((len(xyz),1),time)),dim=1)
        h=torch.cat((x,torch.sin(x*torch.pi),torch.cos(x*torch.pi)),dim=1)
        return torch.tanh(self.out(F.silu(self.space_time(h)+self.pose(delta))))


class S1Residual(nn.Module):
    """The input delta is in map metres. The MLP is shared by all three cameras.
    A bounded pose envelope makes the residual continuous near the logged pose.
    Delta XYZ output uses S1 model axes and is scaled from metres to model units.
    """
    def __init__(self):
        super().__init__()
        self.color=Branch()
        self.position=Branch()

    def adapt(self,state,world_view,scale,support,delta_m,raw,route):
        if route not in ('depth','rgb','eval') or not 0<=raw<199 or not 0<scale<1:
            raise ValueError('invalid input')
        x=state['means3D'].detach()
        c=state['colors_precomp'].detach()
        f=state['features'].detach()
        support.validate(len(x))
        d=x.new_tensor(delta_m).detach()
        if d.shape!=(3,) or not torch.isfinite(d).all() or torch.linalg.vector_norm(d)>1.00001:
            raise ValueError('probe calibrated only for translations up to one metre')
        envelope=torch.linalg.vector_norm(d).clamp(max=1.)
        if envelope.item()==0:
            return state
        # Independent networks and two rendering passes prevent the RGB teacher
        # from moving surfaces directly or through a shared hidden representation.
        adjusted=dict(state)
        idx=torch.where(support.geometric)[0]
        if len(idx):
            with torch.set_grad_enabled(route=='depth' and torch.is_grad_enabled()):
                offset=self.position(x[idx],raw/99.-1.,d)
                offset=.05*scale*envelope*F.normalize(offset,dim=1,eps=1.)
                moved=x.index_add(0,idx,offset)
                new_z=f[idx,-2: -1]+offset@world_view[:3,2:3].detach()
                feat=f.index_copy(0,idx,torch.cat([f[idx,:-2],new_z,f[idx,-1:]],dim=1))
                adjusted.update(means3D=moved,features=feat)
        idx=torch.where(support.static)[0]
        if len(idx):
            with torch.set_grad_enabled(route=='rgb' and torch.is_grad_enabled()):
                color=c[idx]+.05*envelope*self.color(x[idx],raw/99.-1.,d)
                adjusted.update(colors_precomp=c.index_copy(0,idx,color.clamp_min(0.)))
        return adjusted

    def render(self,bundle,cam,merge,support,delta_m,raw,route):
        """bundle is a frozen SH FullRenderer with the target exposure already set.
        merge is gaussian_renderer.merge_kwargs. Dynamic actors, time and shadow
        come from the frozen bundle. Only the candidate training adapter has grads.
        """
        if cam.raw!=raw:
            raise ValueError('raw mismatch')
        with torch.no_grad():
            if not any(delta_m):
                return bundle.render(cam,aux=False)
            static,dynamic=bundle.states(cam)
            env=bundle.env(cam.get_world_directions(False).permute(1,2,0)).permute(2,0,1)
        static=self.adapt(static,cam.world_view_transform,float(bundle.scale),support,delta_m,raw,route)
        rgb,_,z,alpha,_,_,_=bundle._pass(cam,merge(static,dynamic))
        return dict(render=rgb+(1-alpha)*env,depth=z,alpha=alpha)


def loss(package,scale,route,geometry,pseudo_rgb=None,accepted=None):
    """geometry is from support.fuse(). Inputs are native CHW tensors, no display crops.
    accepted must be supplied by an external independent validation stage (per pixel).
    Calling with no trusted pixels aborts rather than silently training on full images.
    """
    alpha=package['alpha'][0]
    def grid(k):
        a=torch.as_tensor(geometry[k],device=alpha.device)
        if a.shape!=alpha.shape:raise ValueError('pixel grid mismatch')
        return a.detach()
    valid=grid('valid')&~grid('forbid')&(alpha.detach()>.8)
    if route=='depth':
        target=grid('z_m').to(alpha.dtype)
        mask=valid&~grid('ground')&torch.isfinite(target)&(target>0)
        if not mask.any():raise ValueError('no valid sparse depth')
        predicted=package['depth'][0]/alpha.clamp_min(1.e-6)/scale
        result=F.smooth_l1_loss(predicted[mask],target[mask],beta=.1)
    elif route=='rgb':
        if accepted is None or accepted.shape!=valid.shape or accepted.dtype!=torch.bool:
            raise ValueError('missing external RGB approval')
        mask=valid&accepted
        if not mask.any():raise ValueError('no accepted RGB pixels')
        if pseudo_rgb is None or pseudo_rgb.shape!=package['render'].shape:
            raise ValueError('RGB grid mismatch')
        result=F.l1_loss(package['render'][:,mask],pseudo_rgb.detach()[:,mask])
    else:
        raise ValueError(route)
    if not torch.isfinite(result):raise ValueError('non-finite loss')
    return result
