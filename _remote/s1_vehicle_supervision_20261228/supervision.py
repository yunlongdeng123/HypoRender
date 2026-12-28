"""A loss-only overlay on Z05. No writes to cameras, confidence, RGB or scene state."""
import inspect,hashlib,json
from pathlib import Path
import numpy as np
import torch
from collections import Counter
B=Path(__file__).resolve().parent
J=Path('/root/autodl-tmp/_wsjob')/B.name
COORD=J.parent/'s1_h35_20261227/coord'
R=COORD/'D/runtime'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
CAM=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
ARMS=('F1','F2','S1','S2','S3')
SCALE=float(np.linalg.norm(np.loadtxt(R/'inputs/transform_matrix.txt')[:3,0]))
assert abs(SCALE*read(R/'config_C.json')['editable_raster_unit_scale']-1)<1e-6
def load():
    data={}
    actors=read(R/'config_C.json')['dynamic_actor_ids']
    for key,cams in [('front',CAM[:1]),('side',CAM[1:])]:
        folder=J/key
        assert sha(folder/'manifest.json')==sha(B/key/'manifest.json')
        files=read(folder/'manifest.json')['files']
        assert len(files)==160*len(cams)
        for raw in range(199):
            if raw%5==4:continue
            for cam in cams:
                name=f'{raw:03d}_{cam}.npz'
                assert sha(folder/name)==files[name]
                with np.load(folder/name,allow_pickle=False) as f:
                    a={k:f[k] for k in f.files}
                p=a['pix']
                assert p.dtype==a['actor'].dtype==np.int64 and np.isin(a['actor'],actors).all()
                assert p.ndim==1 and all(v.shape==p.shape for v in a.values())
                assert len(np.unique(p))==len(p) and ((p>=0)&(p<480*320)).all()
                if key=='front':assert a['anchor'].dtype==bool
                else:
                    z=a['z'];old=a['old']
                    assert np.isfinite(old).all() and np.isfinite(z).all() and ((z>1)&(z<80)).all()
                    assert ((old==0)|(old>z+.15+.025*z)).all() and old.dtype==z.dtype==np.float32
                data[raw,cam]=a
    assert len(data)==480
    return data

def mode(arm,cam,step):
    if arm=='test':
        return ARMS[step%2] if cam==CAM[0] else ARMS[2+step%3]
    assert arm in (*ARMS,'A')
    return arm
def select(d,branch,front):
    if front:
        if branch=='F1':return np.ones(len(d['pix']),bool)
        if branch=='F2':return d['anchor']
    elif branch.startswith('S'):
        if branch=='S1':return d['old']>0
        return np.ones(len(d['pix']),bool)
    return np.zeros(len(d['pix']),bool)
def before_after(a,b):
    return torch.equal(a,b) or torch.allclose(a,b,atol=1.e-7,rtol=1.e-6)
class Overlay:
    def __init__(self,arm,data):
        self.arm=arm
        self.data=data
        self.cached={}
    def start(self,cam,step,device):
        key=(cam.raw,cam.camera_name)
        name=mode(self.arm,key[1],step)
        tag=(*key,name)
        if tag not in self.cached:
            d=self.data[key]
            front=key[1]==CAM[0]
            keep=select(d,name,front)
            tensor=lambda v:torch.as_tensor(v,device=device)
            ix=tensor(d['pix'][keep])
            n=len(ix)
            hits=dict(arm=name,n=n)
            for a in [4,18]:hits['a'+str(a-1)]=int((keep&(d['actor']==a)).sum())
            old=new=ids=None
            if n and not front:
                old=tensor(d['old'][keep]*SCALE)
                ids=tensor(d['actor'][keep])
                z=d['z'][keep]*SCALE
                if name in ('S1','S2'):z[d['old'][keep]>0]=0
                new=tensor(z)
                hits.update(masked=int((d['old'][keep]>0).sum()),filled=int((z>0).sum()))
            self.cached[tag]=(ix,old,new,ids,hits)
        self.ix,self.old,self.new,self.ids,h=self.cached[tag]
        self.h=h.copy()
        self.name=name
        self.cam=cam
    def sparse(self,target,labels):
        if self.old is None:return target
        assert target.shape==(1,320,480) and not target.requires_grad
        flat=target.reshape(-1)
        assert before_after(flat[self.ix],self.old) and torch.equal(labels.reshape(-1)[self.ix],self.ids)
        out=flat.clone()
        out[self.ix]=self.new
        return out.reshape_as(target)
    def alpha(self,state):
        if self.name!='F1' or not len(self.ix):return
        x=state['dynamic_alpha']
        assert x.shape==(1,320,480)
        assert not state['dynamic_mask'].reshape(-1)[self.ix].any()
        state['dynamic_alpha']=x.reshape(-1).index_fill(0,self.ix,0.).view_as(x)
        self.h['removed_opacity_mse_sum']=float(x.detach().reshape(-1)[self.ix].square().sum())
    def anchor(self,weight):
        if self.name!='F2' or not len(self.ix):return weight
        w=weight.reshape(-1)
        assert (w[self.ix]>0).all()
        self.h['removed_weight']=float(w[self.ix].sum())
        return w.index_fill(0,self.ix,0.).view_as(weight)

def compile_variant(f,changes,gate,cpu=False):
    src=inspect.getsource(f)
    for a,b,n in changes:
        assert src.count(a)==n,a
        src=src.replace(a,b)
    if cpu:src=src.replace('.cuda()', '.cpu()').replace("device='cuda'","device='cpu'")
    ns=dict(f.__globals__,gate=gate)
    if cpu:ns['labels_of']=lambda c:torch.as_tensor(c.objects).long().reshape(1,320,480)
    exec(compile(src,f.__code__.co_filename,'exec'),ns)
    return ns[f.__name__]
def variants(tr,gate,cpu=False,enabled=True):
    pair=[('cam.pts_depth.cuda()', 'gate.sparse(cam.pts_depth.cuda(),labels)',1),
          ('    result=compose_hybrid_loss','    gate.alpha(state)\n    result=compose_hybrid_loss',1)]
    stat=[('weight.sum().clamp_min(1)','original_sum',2),
          ('    tolerance =','    original_sum = weight.sum().clamp_min(1)\n    weight = gate.anchor(weight)\n    tolerance =',1)]
    return tuple(compile_variant(f,changes if enabled else [],gate,cpu)
                 for f,changes in [(tr.base_loss,pair),(tr.static_geometry_loss,stat)])
def install(tr,arm):
    if arm=='A':return
    gate=Overlay(arm,load())
    base,static=variants(tr,gate)
    def apply(cam,pkg,args,step):
        gate.start(cam,step,pkg['alpha'].device)
        return base(cam,pkg,args,step)
    def geom(camera,*a,**kw):
        assert camera is gate.cam
        loss,stats=static(camera,*a,**kw)
        stats['supervision']=gate.h
        return loss,stats
    tr.base_loss=apply
    tr.static_geometry_loss=geom
