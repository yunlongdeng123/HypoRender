"""Canonical 3D geometry on a small, immutable, cold-start vehicle proxy."""
from pathlib import Path
import sys,os,ctypes as ct,functools,time,hashlib,json,shutil
CPUS=sorted(os.sched_getaffinity(0))
HERE=Path(__file__).resolve().parent
V=HERE.parent/'s1_visibility_20270101'
sys.path[:0]=[str(HERE),str(V)]
saved=sys.argv
try:
    sys.argv=[str(V/'trial.py'),'--limited']
    os.environ['REPLAY']='2'
    import trial as ref
finally:sys.argv=saved
from prepare import X,G,N,CAMS,I,load,sha,read,blob,np,cv2
Y=X.parent/HERE.name
sys.path[:0]=[str(G),str(HERE.parent/'s1_identity_20261230')]
import refine_projection as rp
import seed_common as seeds
from refine_projection import test,torch
torch.set_num_threads(1)
os.sched_setaffinity(0,CPUS)
cv2.setNumThreads(1)

def space():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and (N/'scale25/PAUSE_AFTER_STAGE').is_file()
    free=min(shutil.disk_usage(x).free for x in ('/',Y,N,HERE))
    assert free>10_100_000_000
    return free
space()
source=read(V/'evidence.json')
assert sha(X/'fixed.json')==source['seed_contract']
assert sha(ref.dest/'results.json')==source['receipts']['limited']
assert sha(X/'contour/manifest.json')==source['cpu']['manifest']
fixed=read(X/'fixed.json')['actors']
views=read(N/'runtime/views.json')
lasers=N.parent/'s1_mask_roster_20261230/laser'
lfiles=read(lasers/'index.json')['files']
shifts={v['actor']:v['offsets_world_m'] for v in read(G.parent/'s1_robust_20261230/edit_plan.json')['requests']}
prior=read(ref.dest/'results.json')
assert all(sha(V/k)==v for k,v in prior['code'].items())
assert sha(G.parent/'s1_robust_20261230/edit_plan.json')==ref.cfg['edit_protocol']

lib=ct.CDLL(str(Y/'spatial.so')).differentiate
lib.restype=ct.c_double
lib.argtypes=[ct.c_int]*3+[ct.c_void_p]*9

def derivatives(p,x,terms,limit,vote=False):
    g=np.zeros((len(p),3,8),'d')
    v=np.zeros((len(p),2,4),'d') if vote else None
    seq=[p,x,*terms,limit,g,v]
    assert p.shape==(len(x),6) and x.shape==(len(p),2)
    assert all(y.flags.c_contiguous for y in seq if y is not None)
    assert all(y.dtype==np.float32 for y in [p,*terms,limit]) and x.dtype==np.float64
    assert all(y.shape==limit.shape for y in terms)
    val=lib(len(p),limit.shape[1],limit.shape[0],*[y.ctypes.data if y is not None else None for y in seq])
    assert np.isfinite(g).all() and np.isfinite(val)
    return val,g,v
def check():
    p=np.array([[21.,19.,4.,4.6,.5,6.],[22.,21.,20.,4.2,.8,3.2]],'f')
    x=np.array([[-.5,.2],[-1.,-.1]],'d')
    tag,w,a,r,z=[np.zeros((320,480),'f') for i in range(5)]
    tag[19,21]=1;w[19,21]=.31;r[19,21]=.25;w[18,23]=.37
    tag[20,22]=-1;a[20,22]=.36;z[20,22]=10.
    tag[21,21]=-3;a[21,21]=.21
    terms=tag,w,a,r
    val,g,v=derivatives(p,x,terms,z,True)
    base,gb=ref.run(p,x,z,tag,w);neg,gn=ref.run(p,x,z,tag,a)
    _,gr=ref.run(p,x,z,np.full_like(tag,3.),r)
    assert abs(val-base-neg)<1.e-9
    np.testing.assert_allclose(g[:,:,:2],np.stack([gb,gn,gr],1),atol=1.e-9)
    errs=[]
    for j in range(2):
        for k in (0,1,3,4,5):
            d=np.zeros_like(p);d[j,k]=.001
            x1,x2=p+d,p-d
            numeric=(derivatives(x1,x,terms,z)[0]-derivatives(x2,x,terms,z)[0])/(x1[j,k]-x2[j,k])
            errs.append(abs(float(numeric)-g[j,:2,k+2].sum()))
    assert max(errs)<1.e-5
    a[21,21]=0
    _,g,_=derivatives(p,x,terms,z)
    assert not g[1,1].any() and g[0,1].any()
    return max(errs)

@functools.lru_cache(None)
def model():
    b,m,_=test.load()
    assert not b.bank.enabled_residual and abs(b.scale-seeds.scale)<1.e-9
    return b,m

class Projection:
    def __init__(self,name,key,delta):
        b,m=model()
        self.m=m
        i,k=key;s=b.rolling.rows[i,CAMS[k]]
        cam=test.view(i,CAMS[k],np.asarray(s['c2w']),s['t'],False)
        j=b.bank.index[int(name[1:])+1]
        P,Q,av=b.bank.pose_for(cam)
        assert av[j]
        self.s=s; self.scale=b.scale; self.K=rp.cal[i,CAMS[k]].copy();self.K[:2]*=.5
        self.A=torch.tensor(rp.rotation(Q[j].numpy()).T.copy())
        self.spin=m.angular(b.bank,cam,Q)[j]
        self.shift=P[j]+torch.tensor((seeds.T[:3,:3]@np.array(delta)).astype('f'))-s['centre']
        self.vel=.2*b.bank.velocity_for(cam)[j]
    def __call__(self,local,sigma):
        rel=(local*self.scale)@self.A
        vel=self.vel+torch.linalg.cross(self.spin.expand_as(rel),rel)
        Q,_=self.m.solve((rel+self.shift)@self.s['axes'],vel@self.s['axes'],self.s,self.scale,False)
        xx,yy,z=(Q/self.scale).unbind(1)
        k=self.K;d=z.clamp_min(.2);x=xx/d;y=yy/d
        u=x*k[0,0]+k[0,2]-.5;v=y*k[1,1]+k[1,2]-.5
        a=sigma*k[0,0]/d;b=sigma*k[1,1]/d
        return torch.stack((u,v,z,(1+x*x)*a*a,x*y*a*b,(1+y*y)*b*b),1)
def inputs(name):
    root=X/name; cfg=fixed[name];folder=ref.dest/name
    doc=read(folder/'report.json')
    assert cfg==read(root/'meta.json') and doc==next(q for q in prior['actors'] if q['actor']==name)
    xfile=folder/'limited.npy'
    assert sha(xfile)==doc['arms']['limited']['sha']
    x=np.load(xfile);held={v['i'] for v in cfg['views'] if not v['fit']}
    with np.load(root/'seeds.npz') as q:
        pos=torch.tensor(q['local_m'],dtype=torch.float32);sig=torch.tensor(q['sigma'],dtype=torch.float32)
        assert min(abs(int(j)-t) for j in q['raw'] for t in held)>2
    fit=[];testset=[];maxdev=0.
    code=int(name[1:])+1
    for row in cfg['views']:
        f=row['file'];i,k=row['i'],row['k'];d=load(root/f,row['sha'])
        d['key']=(i,k)
        if row['fit']:assert min(abs(i-t) for t in held)>2
        aux=load(ref.evidence/f,ref.receipt['files'][f]['sha'])
        assert np.array_equal((aux['ids']==code)&aux['valid'],d['body'])
        b=ref.bucket(np,aux['z']);d.update(typ=aux['typ'],weight=aux['weight'],
             stop=np.where(b>=0,np.asarray(ref.BINS,'f')[b],0.).astype('f'))
        d['terms']=ref.objective(d,'limited')
        if row['edit']:
            lf=load(lasers/f,lfiles[f]);frame=views[3*i+k]
            assert sha(frame['depth'])==frame['input_sha256']['depth']
            with np.load(frame['depth']) as src:z=src['depth'].astype('f')
            z=np.where(z>0,z,np.inf)
            other=lf['ev_track']!=code
            np.minimum.at(z,(lf['ev_y'][other],lf['ev_x'][other]),lf['ev_z'][other])
            d['block_depth']=np.where(np.isfinite(z),z,0.).astype('f')
        d['cameras']={}
        for key in ('proj','left','right'):
            if key not in d:continue
            c=Projection(name,(i,k),[0.,0.,0.] if key=='proj' else shifts[name][key])
            q=c(pos,sig).numpy()
            ids=(q[:,2]>.2)&(np.abs(q[:,0])<900)&(np.abs(q[:,1])<700)
            diff=np.max(np.abs(q[ids,:2]-d[key][ids,:2]),initial=0.)
            maxdev=max(maxdev,float(diff))
            assert diff<.003,(name,f,key,diff)
            d['cameras'][key]=c
        (fit if row['fit'] else testset).append(d)
    assert len(fit)==24 and len(testset)==len(doc['check'])
    return fit,testset,(pos,sig,x),maxdev
def project(data,d):
    pos,sig,x=data
    return dict(d,**{k:c(pos,sig).detach().numpy() for k,c in d['cameras'].items()})
def score(data,ds):
    return ref.merge([ref.score(project(data,d),data[2]) for d in ds])[0]
if __name__=='__main__':
    print('gradient error',check())
    f,t,seed,dev=inputs('a17')
    print(dev,score(seed,t),space())
