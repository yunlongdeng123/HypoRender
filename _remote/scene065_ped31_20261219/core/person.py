"""A time-indexed point layer for one independently editable pedestrian.
No pooled human template. Unobserved times use bounded local correspondence.
The S1 raster ABI stays at 24 channels, including the depth second moment.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from core import edge

ROOT = Path(__file__).resolve().parents[1]
TAG = 1031
CAMS = ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')
XYZ_LIMIT = .045

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def correspondence(a,b):
    # Bidirectional agreement discards limb crossings and new occlusions.
    d=np.linalg.norm(a[:,None]-b[None],axis=2)
    j=d.argmin(1)
    i=np.flatnonzero((d.argmin(0)[j]==np.arange(len(a))) & (d.min(1)<.16))
    return i,j[i]

class Person(nn.Module):
    def __init__(self,transform,device,folder=None):
        super().__init__()
        folder=Path(folder or ROOT/'observations')
        self.binding={k:digest(folder/k) for k in ('train.npz','poses.npz')}
        self.binding['edge']=digest(ROOT/'occlusion/extra_train.npz')
        t=edge.add_train(read(folder/'train.npz'))
        p=read(folder/'poses.npz')
        if list(t['raw'])!=[i for i in range(199) if i%5!=4] or list(p['raw'])!=list(range(199)):
            raise ValueError('invalid split')
        if not set(t['sup_raw'].tolist())<=set(t['raw'].tolist()):
            raise ValueError('validation in seeds')
        if set(p)-{'raw','present','T_world_actor','T_source_actor','size','track_id','camera_delta'}:
            raise ValueError(('unexpected pose fields',list(p)))
        o=t['offsets'].astype(int)
        assert len(o)==161 and o[0]==0 and o[-1]==len(t['local']) and (np.diff(o)>=0).all()
        self.scale=float(np.linalg.norm(transform[:3,0]))
        self.ranges={int(r):(o[k],o[k+1]) for k,r in enumerate(t['raw']) if o[k+1]>o[k]}
        self.active=set(np.where(p['present'])[0].tolist())
        if not set(self.ranges)<=self.active or not self.ranges:
            raise ValueError('seed outside annotated time')
        self.keys=sorted(self.ranges)
        self.edit=None
        self.temporal={}
        self.register_buffer('transform',torch.as_tensor(transform,dtype=torch.float64))
        self.register_buffer('pose',torch.from_numpy(p['T_source_actor'].astype(np.float64)))
        self.register_buffer('dims',torch.from_numpy(p['size'].astype(np.float32)))
        self.register_buffer('base',torch.from_numpy(t['local'].astype(np.float32)))
        colors=t['rgb'].astype(np.float32)/255.
        good=t['confidence']>=.5
        bands=np.clip(((t['local'][:,2]/np.repeat(t['size'][:,2],np.diff(o))+.5)*6).astype(int),0,5)
        for band in range(6):
            valid=good&(bands==band)
            if not valid.any():raise ValueError(('no train colors',band))
            colors[(~good)&(bands==band)]=np.median(colors[valid],axis=0)
        self.register_buffer('rgb',torch.from_numpy(colors))
        self.register_buffer('conf',torch.from_numpy(t['confidence'].astype(np.float32).reshape(-1,1)))
        self.register_buffer('sensor',torch.from_numpy(t['camera'].astype(np.int64).reshape(-1)))
        assert len(self.base)==len(self.rgb)==len(self.conf)==len(self.sensor)
        assert torch.isfinite(self.base).all() and torch.all((self.conf>=0)&(self.conf<=1))
        assert torch.isfinite(self.pose[list(self.active)]).all()
        for a,b in zip(self.keys,self.keys[1:]):
            if b-a>2: continue
            la,ha=self.ranges[a]; lb,hb=self.ranges[b]
            i,j=correspondence(t['local'][la:ha],t['local'][lb:hb])
            if len(i):self.temporal[a,b]=(la+i,lb+j)
        # Separate Parameters ensure unobserved frames do not drift with Adam momentum.
        self.delta=nn.ParameterDict({str(k):nn.Parameter(torch.zeros(b-a,8)) for k,(a,b) in self.ranges.items()})
        self.palette=nn.Parameter(torch.zeros(6,3))
        self.to(device)
        self.opt=torch.optim.Adam([dict(params=self.delta.parameters(),lr=.065),
                                  dict(params=[self.palette],lr=.012)],eps=1e-8)

    def capture(self):
        return dict(binding=self.binding,state=self.state_dict(),optimizer=self.opt.state_dict(),tag=TAG)

    def restore(self,s):
        if s['tag']!=TAG or s['binding']!=self.binding:
            raise ValueError('person checkpoint binding')
        for key,x in self.named_buffers():
            if not torch.equal(x,s['state'][key].to(x.device)) and not torch.allclose(x,s['state'][key].to(x.device),rtol=0,atol=0,equal_nan=True):
                raise ValueError('immutable pedestrian data changed: '+key)
        self.load_state_dict(s['state'],strict=True)
        self.opt.load_state_dict(s['optimizer'])

    @contextmanager
    def edited(self,*,active=True,translation_m=(0.,0.,0.),pose_source=None):
        prev=self.edit
        move=np.asarray(translation_m,dtype=float)
        if move.shape!=(3,) or not np.isfinite(move).all():raise ValueError('invalid displacement')
        if pose_source is not None and pose_source not in self.keys:raise ValueError('unknown pose')
        self.edit=(active,move,pose_source)
        try:yield
        finally:self.edit=prev

    def sample(self,raw):
        a,b=self.ranges[raw]
        d=self.delta[str(raw)].tanh()
        xyz=self.base[a:b]+XYZ_LIMIT*d[:,:3]
        # Smooth shared appearance across heights, with a bounded per-point residual.
        u=((self.base[a:b,2]/self.dims[raw,2]+.5)*5).clamp(0,5)
        i=u.long().clamp_max(4)
        grad=torch.lerp(self.palette[i],self.palette[i+1],(u-i)[:,None])
        color=(self.rgb[a:b]+.16*grad.tanh()+.15*d[:,3:6]).clamp(0.,1.)
        radius=.047+.019*d[:,6:7]
        alpha=torch.sigmoid(.8+1.9*d[:,7:8])*self.conf[a:b].sqrt()
        return torch.cat((xyz,color,radius,alpha),1)

    def local(self,raw):
        if raw in self.ranges:return self.sample(raw),'measured'
        # Keep only one support cloud. Warp mutually matched points in its local frame.
        near=min(self.keys,key=lambda k:abs(k-raw))
        if abs(near-raw)>2:return None,'unsupported'
        cur=self.sample(near)
        if (raw-1,raw+1) not in self.temporal:return cur,'nearest'
        a,b=raw-1,raw+1
        i,j=self.temporal[a,b]
        ia=torch.as_tensor(i-self.ranges[a][0],device=cur.device)
        jb=torch.as_tensor(j-self.ranges[b][0],device=cur.device)
        assert near==a
        return cur.index_copy(0,ia,(cur[ia]+self.sample(b)[jb])*.5),'interpolated'

    def affine(self,r):
        return (self.transform@self.pose[r])[:3].float()

    def world(self,r):
        if r not in self.active or (self.edit and not self.edit[0]):return None
        src=self.edit[2] if self.edit and self.edit[2] is not None else r
        cloud,mode=self.local(src)
        if cloud is None:return None
        T=self.affine(r)
        x=cloud[:,:3]@T[:,:3].T+T[:,3]
        if self.edit:
            x=x+(self.transform[:3,:3]@self.transform.new_tensor(self.edit[1])).float()
        return x,cloud,mode

    def append(self,cam,d):
        from gaussian_renderer import merge_kwargs
        r=cam.raw
        result=self.world(r)
        if result is None:return d
        x,c,_=result
        z=(x@cam.world_view_transform[:3,2:3]+cam.world_view_transform[3,2])
        feat=x.new_zeros((len(x),d['features'].shape[1]))
        # Static and all vehicle tags stay zero. Visible human mass is total alpha
        # minus visible static and vehicle mass, after a single common depth sort.
        feat[:,0]=2
        lo=r-1 if r-1 in self.active else r
        hi=r+1 if r+1 in self.active else r
        if hi!=lo:feat[:,1:4]=(self.affine(hi)[:,3]-self.affine(lo)[:,3])/(.02*(hi-lo))
        feat[:,-2:-1]=z
        feat[:,-1]=1
        rot=x.new_zeros((len(x),4));rot[:,0]=1
        ped=dict(means3D=x,features=feat,colors_precomp=c[:,3:6],
                 opacities=c[:,7:8],scales=c[:,6:7].expand(-1,3)*self.scale,
                 rotations=rot,mask=z[:,0]>.1*self.scale,shs=None,cov3D_precomp=None)
        return merge_kwargs(d,ped)

    def objective(self,cam,pkg):
        r=cam.raw
        if r%5==4:raise RuntimeError('validation frame in optimization')
        if r not in self.ranges:return None
        a,b=self.ranges[r]
        valid=self.sensor[a:b]==CAMS.index(cam.camera_name)
        if not valid.any():return None
        with torch.no_grad():
            T=self.affine(r)
            base=self.base[a:b]@T[:,:3].T+T[:,3]
            h=torch.cat((base,torch.ones_like(base[:,:1])),1)
            clip=h@cam.full_proj_transform
            xy=((clip[:,:2]/clip[:,3:].clamp_min(1e-7)+1)*base.new_tensor([240,160])-.5).round().long()
            valid&=(clip[:,3]>0)&(xy>=0).all(1)&(xy<xy.new_tensor([480,320])).all(1)
            valid&=cam.person_guard[xy[:,1].clamp(0,319),xy[:,0].clamp(0,479)]
            y,x=xy[valid,1],xy[valid,0]
            if not len(y):return None
            target=cam.original_image.to(base.device)[:,y,x]
            w=self.conf[a:b,0][valid]
            w=w/w.sum().clamp_min(1e-6)
        mass=visible(pkg)[0]
        pos=mass[y,x]
        rgb_w=w*(self.conf[a:b,0][valid]>=.5)
        rgb=((pkg['render'][:,y,x]-target).abs().mean(0)*rgb_w).sum()/rgb_w.sum().clamp_min(.01)
        cover=(-(pos+.02).log()*w).sum()
        spill=(mass*(~cam.person_guard)).sum()/max(len(x),8)
        d=self.delta[str(r)].tanh()
        prior=d.square().mean()
        temporal=prior*0
        for k in [r-1,r-2]:
            if (k,r) in self.temporal:
                i,j=self.temporal[k,r]
                prev=self.delta[str(k)].detach().tanh()[i-self.ranges[k][0]]
                temporal=(d[j-a,:6]-prev[:,:6]).abs().mean()
                break
        obj=.08*rgb+.025*cover+.004*spill+.003*prior+.002*temporal
        if not torch.isfinite(obj):raise FloatingPointError('nonfinite person objective')
        return obj,dict(ped_pixels=len(x),ped_rgb=float(rgb.detach()),ped_cover=float((pos*w).sum().detach()),
                        ped_loss=float(obj.detach()),ped_spill=float(spill.detach()))

def visible(pkg):
    return (pkg['alpha']-pkg['feature'][4:].sum(0,keepdim=True)).clamp(0.,1.)

def protect_view(cam):
    from initial.guard import protect
    protected=protect(cam.raw,cam)
    edge.allow_evidence(protected,cam)
    assert protected.shape==(320,480)
    cam.person_guard=torch.as_tensor(protected,dtype=torch.bool,device=cam.world_view_transform.device)
    if not protected.any():return
    cam.objects=np.asarray(cam.objects).copy()
    cam.objects.reshape(320,480)[protected]=255
    for key in ['pts_depth','sky_mask','observed_dynamic_mask','valid_pixels']:
        v=getattr(cam,key,None)
        if v is not None:
            setattr(cam,key,v.masked_fill(cam.person_guard.to(v.device),0))

def isolate(person,cam,pkg):
    # No pedestrian labels in the vehicle loss, no human gradients on cars or street.
    item=person.objective(cam,pkg)
    if item is None:return None,{}
    objective,stats=item
    params=[person.delta[str(cam.raw)],person.palette]
    grads=torch.autograd.grad(objective,params,retain_graph=True)
    pkg['viewspace_points'].grad=None
    if not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('person gradients')
    stats['ped_grad_norm']=sum(float(g.norm()) for g in grads)
    return list(zip(params,grads)),stats

def update(person,pairs):
    person.opt.zero_grad(set_to_none=True)
    if pairs:
        for p,g in pairs:p.grad=g.detach()
        person.opt.step()
        person.opt.zero_grad(set_to_none=True)
