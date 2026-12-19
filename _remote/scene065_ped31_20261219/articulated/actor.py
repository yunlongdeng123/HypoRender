"""Scene-065 actor 1031: one canonical Gaussian set, joint skinning and time-conditioned residuals.

Inspired by OmniRe's separate DeformableNodes and SMPLNodes. The default kinematic
prior here is an explicitly dimensioned skeleton, not the licensed SMPL mesh.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

if __package__:
    from . import rig, observed
    ROOT = Path(__file__).resolve().parents[1]
else:
    ROOT = Path(__file__).resolve().parent.parent/'scene065_ped31_20261219_lean'
    sys.path.insert(0,str(ROOT))
    import rig
    from core import person as observed

TAG, CAMS = observed.TAG, observed.CAMS
visible, protect_view, read, update = observed.visible, observed.protect_view, observed.read, observed.update


def body(j):
    """Sample soft rings along the rest bones. Joint weights remain fixed across time."""
    xyz=[]; weights=[]; scales=[]
    def segments(src, dst, length, radius, size, rings=6, start=0., end=1., lateral=1.):
        axis=j[dst]-j[src]
        along=axis/np.linalg.norm(axis)
        u=np.cross(along,[1,0,0] if abs(along[0])<.8 else [0,1,0])
        u/=np.linalg.norm(u)
        v=np.cross(along,u)
        for k,t in enumerate(np.linspace(start,end,length)):
            for theta in (np.arange(rings)+.5*(k%2))*2*np.pi/rings:
                xyz.append(j[src]+t*axis+radius*(lateral*np.cos(theta)*u+np.sin(theta)*v))
                w=np.zeros(24)
                w[dst]=np.clip((t-.68)*1.45,0,.5)
                w[src]=1-w[dst]
                weights.append(w)
                scales.append([size*.91,size,size*1.14])
    segments(0,3,3,.09,.047,9,-.37,.93,1.49)
    segments(3,6,3,.09,.046,10,.2,.95,1.55)
    segments(6,9,3,.092,.046,10,.28,1.1,1.55)
    segments(9,12,2,.06,.037,6,.2,.9)
    for k,rad in enumerate([.044,.075,.082,.071,.043]):
        for th in (np.arange(8)+.5*(k%2))*np.pi/4:
            xyz.append(j[15]+[rad*np.cos(th),.92*rad*np.sin(th),.046*(k-2)])
            w=np.zeros(24);w[15]=1; weights.append(w);scales.append([.031,.032,.034])
    for side in (0,1):
        segments(1+side,4+side,7,.056,.035,6,-.08,.98)
        segments(4+side,7+side,7,.036,.029,5,0.,1.)
        segments(7+side,10+side,4,.032,.029,5,-.12,1.1)
        segments(16+side,18+side,6,.036,.029,5,-.08,1.)
        segments(18+side,20+side,5,.027,.026,4,0.,1.)
        segments(20+side,22+side,3,.025,.024,4,0.,1.)
    return [torch.as_tensor(np.array(x),dtype=torch.float32) for x in (xyz,weights,scales)]


def multiply(a,b):
    real=a[:,:1]*b[:,:1]-(a[:,1:]*b[:,1:]).sum(-1,keepdim=True)
    vec=a[:,:1]*b[:,1:]+b[:,:1]*a[:,1:]+torch.cross(a[:,1:],b[:,1:],dim=-1)
    return torch.cat((real,vec),1)


class Field(nn.Module):
    """Small positional encoding and instance-conditioned deformation in local metres."""
    def __init__(self):
        super().__init__()
        self.identity=nn.Parameter(torch.randn(1,8)*.02)
        self.net=nn.Sequential(nn.Linear(3*7+13+8,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,10))
        nn.init.normal_(self.net[-1].weight,std=.0005)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('freq',torch.pi*2.**torch.arange(6))
    def encode(self,x,n):
        w=(x[...,None]*self.freq[:n]).flatten(-2)
        return torch.cat((x,w.sin(),w.cos()),-1)
    def forward(self,x,t):
        a=self.encode(x.detach()*(2/1.53),3)
        b=self.encode(t.reshape(1,1),6)
        return self.net(torch.cat((a,b.expand(len(x),-1),self.identity.expand(len(x),-1)),1)).tanh()


class Person(observed.Person):
    def __init__(self,transform,device,folder=None,fit=None):
        super().__init__(transform,'cpu',folder)
        # The old per-time observations are only measurement buffers and supervision.
        del self.opt,self.delta,self.palette
        fit=Path(fit or ROOT/'observations/rig.npz')
        self.binding.update(rig=observed.digest(fit),kind='articulated_deformable_v1')
        data=read(fit)
        valid=np.asarray(data['valid'],bool)
        measured=np.asarray(data['measured'],bool)
        assert valid.shape==measured.shape==(199,) and not measured[4::5].any()
        assert np.all(~measured|valid)
        pose=torch.tensor(data['pose'],dtype=torch.float32)
        j=torch.tensor(data['joints'],dtype=torch.float32)
        shift=torch.tensor(data['offset'],dtype=torch.float32)
        assert pose.shape==(199,24,3) and shift.shape==(199,3) and j.shape==(24,3)
        assert torch.isfinite(pose).all() and torch.isfinite(shift).all()
        assert np.allclose(j,rig.rest_joints().numpy(),atol=1e-5)
        xyz,w,scale=body(j.numpy())
        self.support=set(np.where(valid)[0].tolist())&self.active
        self.detected=set(np.where(measured)[0].tolist())
        self.ranges={k:v for k,v in self.ranges.items() if k in self.support}
        if not (self.sensor==CAMS.index('CAM_FRONT')).all():
            raise ValueError('expected camera-specific front evidence')
        self.keys=sorted(self.ranges)
        if not self.keys:raise ValueError('no in-split observations')
        self.temporal={(a,b):v for (a,b),v in self.temporal.items() if a in self.ranges and b in self.ranges}
        joint,rot=rig.fk(pose,j)
        skinned=rig.lbs(xyz,w,j,joint,rot)+shift[:,None,:]
        # The skinning matrices and joint rotations are derived from the frozen pose fit.
        # Use the dominant joint orientation for anisotropy and blend centres linearly.
        blended=(w@rot.reshape(199,24,9)).reshape(199,-1,3,3)
        quat=Rotation.from_matrix(rot.numpy().reshape(-1,3,3)).as_quat()[:,[3,0,1,2]]
        root=Rotation.from_matrix(self.affine_numpy(transform)).as_quat()[:,[3,0,1,2]]
        for name,x in dict(rest=xyz,weights=w,axes=scale,skin=skinned,blend=blended,
                           root_q=torch.tensor(root,dtype=torch.float32),
                           joint_q=torch.tensor(quat.reshape(199,24,4),dtype=torch.float32),
                           owners=w.argmax(1),times=torch.linspace(0,1,199)).items():
            self.register_buffer(name,x)
        initial=self.estimate_rgb()
        self.register_buffer('initial_rgb',initial)
        self.canonical=nn.Parameter(torch.zeros(len(xyz),3))
        self.color=nn.Parameter(torch.zeros_like(initial))
        self.opacity=nn.Parameter(torch.full((len(xyz),1),-.9))
        self.size_delta=nn.Parameter(torch.zeros_like(xyz))
        self.orientation=nn.Parameter(torch.zeros(len(xyz),3))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1031)
            self.field=Field()
        self.to(device)
        self.opt=torch.optim.Adam([dict(params=[self.canonical,self.size_delta,self.orientation],lr=.013),
                                    dict(params=[self.opacity,self.color],lr=.027),
                                    dict(params=self.field.parameters(),lr=.0015)],eps=1.e-8)

    def affine_numpy(self,transform):
        mats=np.tile(np.eye(3),(199,1,1))
        idx=sorted(self.active)
        mats[idx]=np.asarray(transform)[:3,:3]@self.pose.numpy()[idx,:3,:3]/self.scale
        return mats

    def estimate_rgb(self):
        values=[];conf=[]
        for r,(a,b) in self.ranges.items():
            if r%5==4:raise ValueError('holdout')
            measured=self.base[a:b].numpy()
            keep=self.conf[a:b,0].numpy()>=.5
            if not keep.any():continue
            dist,index=cKDTree(measured[keep]).query(self.skin[r].numpy())
            values.append(self.rgb[a:b].numpy()[keep][index])
            conf.append(np.exp(-.5*(dist/.106)**2))
        if not values:
            raise ValueError('no reliable appearance samples')
        colors=np.stack(values);weight=np.stack(conf)[:,:,None]
        rgb=(colors*weight).sum(0)/weight.sum(0).clip(1e-9)
        return torch.tensor(rgb,dtype=torch.float32)

    def sample(self,r):
        warp=self.field(self.rest,self.times[r])
        d=.035*self.canonical.tanh()+.055*warp[:,:3]
        xyz=self.skin[r]+(self.blend[r]@d[:,:,None]).squeeze(-1)
        color=(self.initial_rgb+.28*self.color.tanh()).clamp(0,1)
        scale=self.axes*torch.exp(.32*self.size_delta.tanh()+.19*warp[:,7:10])
        delta=F.normalize(torch.cat((1+.1*warp[:,3:4],.25*warp[:,4:7]+.25*self.orientation.tanh()),1),dim=1)
        local=multiply(self.joint_q[r,self.owners],delta)
        return xyz,color,scale,self.opacity.sigmoid(),local

    def world(self,r):
        if r not in self.active or (self.edit and not self.edit[0]):return None
        src=self.edit[2] if self.edit and self.edit[2] is not None else r
        if src not in self.support:return None
        local,color,scales,alpha,quat=self.sample(src)
        T=self.affine(r)
        x=local@T[:,:3].T+T[:,3]
        if self.edit:
            x=x+(self.transform[:3,:3]@self.transform.new_tensor(self.edit[1])).float()
        q=F.normalize(multiply(self.root_q[r:r+1].expand(len(x),4),quat),dim=1)
        pack=torch.cat((local,color,scales,alpha,q),1)
        return x,pack,'articulated_fit' if src in self.detected else 'articulated_inferred'

    def append(self,cam,d):
        from gaussian_renderer import merge_kwargs
        r=cam.raw
        result=self.world(r)
        if result is None:return d
        x,c,_=result
        z=x@cam.world_view_transform[:3,2:3]+cam.world_view_transform[3,2]
        feat=x.new_zeros(len(x),d['features'].shape[1])
        feat[:,0]=2
        # Only training poses may supply context, even on either side of a held-out raw.
        lo,hi=velocity_context(self.active,r)
        if hi!=lo:feat[:,1:4]=(self.affine(hi)[:,3]-self.affine(lo)[:,3])/(.02*(hi-lo))
        feat[:,-2:-1]=z
        feat[:,-1]=1
        return merge_kwargs(d,dict(means3D=x,features=feat,colors_precomp=c[:,3:6].contiguous(),
            opacities=c[:,9:10].contiguous(),scales=(c[:,6:9]*self.scale).contiguous(),
            rotations=c[:,10:].contiguous(),mask=z[:,0]>.1*self.scale,shs=None,cov3D_precomp=None))

    def objective(self,cam,pkg):
        r=cam.raw
        if r%5==4:raise RuntimeError('heldout')
        if r not in self.ranges or cam.camera_name!='CAM_FRONT':return None
        a,b=self.ranges[r]
        with torch.no_grad():
            T=self.affine(r)
            base=self.base[a:b]@T[:,:3].T+T[:,3]
            clip=torch.cat((base,torch.ones_like(base[:,:1])),1)@cam.full_proj_transform
            xy=((clip[:,:2]/clip[:,3:].clamp_min(1e-7)+1)*base.new_tensor([240,160])-.5).round().long()
            valid=(clip[:,3]>0)&(xy>=0).all(1)&(xy<xy.new_tensor([480,320])).all(1)
            valid&=cam.person_guard[xy[:,1].clamp(0,319),xy[:,0].clamp(0,479)]
            y,x=xy[valid,1],xy[valid,0]
            if not len(y):return None
            target=cam.original_image.to(base.device)[:,y,x]
            confidence=self.conf[a:b,0][valid]
            w=confidence/confidence.sum().clamp_min(1e-6)
        mass=visible(pkg)[0]
        pos=mass[y,x]
        rgb_w=w*(confidence>=.5)
        rgb=((pkg['render'][:,y,x]-target).abs().mean(0)*rgb_w).sum()/rgb_w.sum().clamp_min(.01)
        cover=(-(pos+.02).log()*w).sum()*confidence.mean()
        spill=(mass*(~cam.person_guard)).sum()/max(len(x),8)
        warp=self.field(self.rest,self.times[r])
        prior=warp.square().mean()+self.canonical.tanh().square().mean()+self.size_delta.tanh().square().mean()
        prev=next((k for k in (r-1,r-2) if k in self.ranges),None)
        temporal=(warp-self.field(self.rest,self.times[prev]).detach()).abs().mean() if prev is not None else prior*0
        obj=.08*rgb+.025*cover+.004*spill+.003*prior+.002*temporal
        if not torch.isfinite(obj):raise FloatingPointError('nonfinite person objective')
        return obj,dict(ped_pixels=len(x),ped_rgb_n=int((rgb_w>0).sum()),ped_confidence=float(confidence.mean()),
                        ped_rgb=float(rgb.detach()),ped_cover=float((pos*w).sum().detach()),
                        ped_loss=float(obj.detach()),ped_spill=float(spill.detach()),warp_m=float(.055*warp[:,:3].detach().norm(dim=1).mean()))


def velocity_context(active,r):
    def adjacent(sign):
        return next((t for t in (r+sign,r+2*sign) if t in active and t%5!=4),r)
    return adjacent(-1),adjacent(1)


def isolate(person,cam,pkg):
    item=person.objective(cam,pkg)
    if item is None:return None,{}
    obj,stats=item
    params=list(person.parameters())
    grads=torch.autograd.grad(obj,params,retain_graph=True)
    pkg['viewspace_points'].grad=None
    if not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('ped gradients')
    stats['ped_grad_norm']=float(torch.stack([g.norm() for g in grads]).sum())
    return list(zip(params,grads)),stats
