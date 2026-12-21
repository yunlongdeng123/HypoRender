"""Scene 692 in metric local coordinates. Reuse the exact 065 skin + field implementation."""
from pathlib import Path
import ast, hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F
from pose import rig
from initialize import B, TRAIN, sha

ACTOR = Path('/root/HypoRender/_remote/scene065_ped31_20261219/articulated/actor.py')
if not ACTOR.exists():
    ACTOR=B.parent/'scene065_ped31_20261219/articulated/actor.py'
PIN='06a265888911c9f92e004db27ef4d5291e0492c9a20021ae9a0c6d9b823a1bec'

def reuse():
    # Import only pure definitions, never the scene-specific loader, labels or weights.
    if sha(ACTOR)!=PIN:raise ValueError('Recheck pinned 065 implementation')
    tree=ast.parse(ACTOR.read_bytes())
    names=('body','Field','multiply')
    nodes=[n for n in tree.body if getattr(n,'name',None) in names]
    person,=[n for n in tree.body if getattr(n,'name',None)=='Person']
    nodes.extend(n for n in person.body if getattr(n,'name',None) in ('estimate_rgb','sample'))
    assert len(nodes)==5
    symbols=dict(torch=torch,nn=nn,F=F,np=np,cKDTree=cKDTree)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ACTOR),'exec'),symbols)
    return [symbols[k] for k in (*names,'estimate_rgb','sample')]

body,Field,multiply,estimate_rgb,sample=reuse()
def quat(rot):
    q=Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat()[:,[3,0,1,2]]
    return torch.tensor(q.reshape(*rot.shape[:-2],4),dtype=torch.float32)

class Walker(nn.Module):
    sample=sample
    def __init__(self,h):
        super().__init__()
        f=dict(np.load(B/'pose/rig.npz'))
        assert f['pose'].shape==(198,24,3) and not f['measured'][4::5].any()
        assert f['valid'].all(), 'unresolved pose gap'
        self.supported=set(np.flatnonzero(f['supported']).tolist())
        self.ranges={}
        ids=h[:,7].astype(int)
        assert np.isin(ids,TRAIN).all() and np.all(np.diff(ids)>=0)
        for n in np.unique(ids):
            self.ranges[int(n)]=(int(ids.searchsorted(n)),int(ids.searchsorted(n,'right')))
        self.ranges={r:k for r,k in self.ranges.items() if r in self.supported}
        self.base=torch.tensor(h[:,:3])
        self.rgb=torch.tensor(h[:,3:6])
        self.conf=torch.ones(len(h),1)
        j=torch.tensor(f['joints'],dtype=torch.float32)
        torch.testing.assert_close(j,rig.rest_joints(height=1.7))
        x,w,axes=body(rig.rest_joints().numpy())
        ratio=1.7/1.53
        x*=ratio
        joints,rot=rig.fk(torch.FloatTensor(f['pose']),j)
        skin=rig.lbs(x,w,j,joints,rot)+torch.FloatTensor(f['offset'])[:,None]
        blend=(w@rot.reshape(198,24,9)).reshape(198,-1,3,3)
        for name,tensor in dict(rest=x,weights=w,axes=axes*ratio,skin=skin,blend=blend,
                joint_q=quat(rot.numpy()),owners=w.argmax(1),times=torch.linspace(0,1,198)).items():
            self.register_buffer(name,tensor,persistent=False)
        self.register_buffer('initial_rgb',estimate_rgb(self),persistent=False)
        assert torch.isfinite(self.initial_rgb).all()
        for name in ['canonical','color','size_delta','orientation']:
            setattr(self,name,nn.Parameter(torch.zeros_like(x)))
        self.opacity=nn.Parameter(torch.full((len(x),1),-.9))
        self.field=Field()

    def regularize(self,r):
        f=self.field(self.rest,self.times[r])
        avg=f.square().mean()+self.canonical.tanh().square().mean()+self.size_delta.tanh().square().mean()
        prev=next((i for i in [r-1,r-2] if i in self.ranges),None)
        motion=0 if prev is None else (f-self.field(self.rest,self.times[prev]).detach()).abs().mean()
        return .003*avg+.002*motion

class Bank(nn.Module):
    def __init__(self):
        super().__init__()
        z=np.load(B/'prepared/seed.npz')
        p=torch.tensor(z['cloud'])
        assert (p[:,7].long()%5!=4).all() and (p[:,6]!=0).all()
        ids=p[:,6].long()
        n=int((ids<0).sum())
        assert (ids[:n]==-1).all() and (ids[n:]>0).all()
        extra=torch.tensor(np.load(B/'prepared/facade.npy'))
        assert (extra[:,6]==-1).all() and (extra[:,7].long()%5!=4).all()
        p=torch.cat([extra[:,:8],p])
        n+=len(extra)
        self.n=n
        v=np.load(B/'motion.npz')
        t=v['T']
        for name,val in dict(initial=p[:,:3],color0=p[:,3:6],scale0=torch.cat([extra[:,8],torch.tensor(z['scales'])])[:,None],
                              index=p[n:,6].long(),T=torch.FloatTensor(t),available=torch.tensor(v['avail']),
                              q=quat(t[:,:,:3,:3])).items():
            self.register_buffer(name,val.contiguous(),persistent=False)
        self.delta=nn.Parameter(torch.zeros_like(p[:,:3]))
        self.tint=nn.Parameter(torch.zeros_like(self.delta))
        self.view_color=nn.Parameter(torch.zeros(len(p),3,3))
        self.log_scale=nn.Parameter(torch.zeros_like(self.delta))
        q0=torch.zeros(len(p),4)
        q0[:,0]=1.
        self.orientation=nn.Parameter(q0)
        self.logit=nn.Parameter(torch.full((len(p),1),-.7))
        self.sky=nn.Parameter(torch.zeros(1,3,32,64))
        self.person=Walker(z['human'])

    def optimizer(self):
        w=self.person
        return torch.optim.Adam([dict(params=p,lr=lr) for p,lr in (
            ([self.delta],.007),([self.tint,self.sky],.018),([self.view_color],.004),
            ([self.logit],.021),([self.log_scale],.007),([self.orientation],.002),
            ([w.canonical,w.size_delta,w.orientation],.013),([w.opacity,w.color],.027),
            (list(w.field.parameters()),.0015))],eps=1.e-8,foreach=False)

    def walker(self,n,translation=None,pose_index=None):
        x,c,s,a,q=self.person.sample(n if pose_index is None else pose_index)
        t=self.T[n,0]
        x=x@t[:3,:3].T+t[:3,3]
        if translation is not None:x=x+x.new_tensor(translation)
        return x,c,s,a,multiply(self.q[n,0].expand(len(x),4),q)

    def state(self,n,center,delete=False,translation=None,pose_index=None):
        i=self.n
        idx=self.index
        t=self.T[n,idx]
        s=self.scale0*(self.log_scale.clamp(-1.8,1.45)).exp()
        local=self.initial+self.delta.tanh()*(self.scale0*1.8).clamp(.035,.18)
        xyz=torch.cat([local[:i],(t[:,:3,:3]@local[i:,:,None]).squeeze(-1)+t[:,:3,3]])
        q=F.normalize(self.orientation,dim=1)
        q=torch.cat([q[:i],multiply(self.q[n,idx],q[i:])])
        view=F.normalize(xyz.detach()-center,dim=1)
        rgb=(self.color0+.65*self.tint.tanh()+.18*(self.view_color.tanh()@view[:,:,None]).squeeze(-1)).clamp(0,1)
        a=self.logit.sigmoid()
        data=(xyz,rgb,s,a,q)
        enabled=torch.cat([a.new_ones(i,dtype=torch.bool),self.available[n,idx]])
        if not delete:
            actor=self.walker(n,translation,pose_index)
            data=tuple(torch.cat([u,w]) for u,w in zip(data,actor))
            enabled=torch.cat([enabled,enabled.new_ones(len(actor[0]))])
        return data,enabled

def packet(raw,cam,device='cpu',evaluation=False):
    assert 0<=raw<198 and cam in range(3)
    if raw%5==4 and not evaluation:raise ValueError('validation frame forbidden in training')
    d='holdout' if raw%5==4 else 'train'
    with np.load(B/'prepared'/d/f'{raw:03d}.npz') as a:
        v={k:torch.tensor(a[k][cam],device=device) for k in a.files}
    v['view']=v['view'].float()
    v['K']=v['K'].float()
    v['rgb']=v['rgb'].permute(2,0,1).float()/255.
    for k in ['mask','guard','ignore','valid']:v[k]=v[k].bool()
    return dict(v,raw=raw,cam=cam)

def matrices(view,K):
    # Rasterizer uses NDC limits at pixel edges. K indexes pixel centres.
    p=K.new_zeros((4,4))
    p[0,0]=K[0,0]/240
    p[1,1]=K[1,1]/160
    p[0,2]=(K[0,2]+.5)/240-1
    p[1,2]=(K[1,2]+.5)/160-1
    p[2,2]=200/199.8
    p[2,3]=-40/199.8
    p[3,2]=1.
    return view.T.contiguous(),(p@view).T.contiguous(),-view[:3,:3].T@view[:3,3]

def render(net,cam,**edits):
    from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    k=cam['K']
    v,p,center=matrices(cam['view'],k)
    (x,c,s,a,q),enabled=net.state(cam['raw'],center,**edits)
    z=x@v[:3,2]+v[3,2]
    person=torch.arange(len(x),device=x.device)>=len(net.initial)
    extra=torch.stack([z,torch.ones_like(z),person.to(z.dtype)],1)
    settings=GaussianRasterizationSettings(image_height=320,image_width=480,
        tanfovx=240/float(k[0,0]),tanfovy=160/float(k[1,1]),
        bg=x.new_zeros(3),scale_modifier=1.,viewmatrix=v,projmatrix=p,
        sh_degree=0,campos=center,prefiltered=False,debug=False)
    _,rgb,aux,radii=GaussianRasterizer(raster_settings=settings)(means3D=x.contiguous(),
        means2D=torch.zeros_like(x),colors_precomp=c.contiguous(),features=extra.contiguous(),
        opacities=a.contiguous(),scales=s.contiguous(),rotations=q.contiguous(),mask=enabled&(z>.25))
    y,u=torch.meshgrid(torch.arange(320,device=x.device),torch.arange(480,device=x.device),indexing='ij')
    rays=torch.stack([(u-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],torch.ones_like(y)],2)@cam['view'][:3,:3]
    d=F.normalize(rays,dim=-1)
    grid=torch.stack([torch.atan2(d[...,1],d[...,0])/torch.pi,d[...,2]],-1)
    sky=F.grid_sample(net.sky,grid[None],align_corners=False,padding_mode='border')[0].sigmoid()
    return rgb+(1-aux[1])*sky,aux[0]/aux[1].clamp_min(.01),aux[2],aux[1]

def loss(net,cam,pred):
    r=cam['raw']
    assert r%5!=4
    rgb,z,mass,alpha=pred
    target=cam['rgb']
    stable=cam['valid']&~cam['guard']&~cam['ignore']
    err=(rgb-target).abs().mean(0)
    supervised=stable&(cam['depth']>.3)
    geometry=((z-cam['depth']).abs()/cam['depth'].clamp_min(2)).clamp_max(1)
    background=err[stable].mean()+.08*geometry[supervised].mean()+.02*(1-alpha[supervised]).mean()
    fg=cam['mask']&cam['valid']
    pixels=int(fg.sum())
    person=None
    if pixels and r in net.person.supported:
        cover=-(mass[fg]+.02).log().mean()
        spill=mass[~cam['guard']].sum()/max(pixels,8)
        person=.08*err[fg].mean()+.025*cover+.004*spill+net.person.regularize(r)
    return background,person,pixels

