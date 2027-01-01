"""CPU joint and leave-target-out projection on two frozen image windows. No training."""
import os,sys,ctypes as ct,subprocess,time,gzip,math,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
D=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231/review20/edges20')
A=Path('/root/HypoRender/_remote/s1_review20_20270101')
sys.path.insert(0,str(A))
from geometry20 import N,p,c,read,sha,rp,torch,np,free,tr
from scipy.special import expit
receipt=read(N/'review20/done.json')
names=('xyz','base','coeff','log_sigma','rotation','logit')
def load():
    path=N/'fit1/20000/complete_020000.pt'
    assert sha(path)==receipt['checkpoint']==read(path.with_suffix('.pt.json'))['sha256']
    stores={};fields={}
    with gzip.open(path,'rb') as fi:
        def one():
            u=tr.Inert(fi);u.stores=stores;return u.load()
        magic,version,head,state,order=[one() for j in range(5)]
        assert magic==0x1950a86a20f9469cfc6c and version==1001 and head['little_endian']
        assert state['step']==state['counters']['optimizer_updates']==20000 and state['handoff'] is None
        assert state['protocol_sha256']==sha(N/'runtime/protocol.json')
        for tag in ('static','dynamic'):
            assert state[tag][0]==3
            for j,k in enumerate(names,1):fields[tag,k]=state[tag][j]
        fields['dynamic','owner']=state['dynamic'][-1]
        for k in ('base_positions','base_quaternions','residual'):fields['bank',k]=state['bank'][k]
        refs={v.key:(k,v) for k,v in fields.items()}
        data={t:{} for t in ('bank','static','dynamic')}
        for k in order:
            kind,n=stores[k]
            assert int.from_bytes(fi.read(8),'little')==n
            size=n*np.dtype(kind).itemsize
            if k not in refs:
                while size:
                    length=min(size,1<<20)
                    assert len(fi.read(length))==length
                    size-=length
                continue
            (t,key),v=refs.pop(k)
            assert v.offset==0 and math.prod(v.shape)==n and size<300e6
            val=np.frombuffer(fi.read(size),kind).reshape(v.shape)
            assert tuple(x//val.itemsize for x in val.strides)==tuple(v.strides) and np.isfinite(val).all()
            data[t][key]=val
            if not refs:break
        assert not refs
    return data

def prepare(pack,take):
    return (torch.tensor(pack['xyz'][take]),rp.rotation(pack['rotation'][take])*np.exp(pack['log_sigma'][take])[:,None,:],
        expit(pack['logit'][take,0]),torch.tensor(np.concatenate([pack['base'][take],pack['coeff'][take]],1)).transpose(1,2))

@torch.no_grad()
def project(model,key,target,crop,lab):
    b,m,parts=model
    x0,y0,w,h=crop
    s=b.rolling.rows[key]
    cam=c.test.view(*key,np.asarray(s['c2w']),s['t'],False)
    K=rp.cal[key]
    positions,q,av=b.bank.pose_for(cam)
    omega=m.angular(b.bank,cam,q)
    velocity=b.bank.velocity_for(cam)
    out=[]
    for actor,(pos,cov,opacity,feat) in parts.items():
        if actor:
            j=b.bank.index[actor]
            if not av[j]:continue
            rot=rp.rotation(q[j].numpy())
            world=pos@torch.tensor(rot.T)
            rel=world+positions[j]-s['centre']
            vel=.2*velocity[j]+torch.linalg.cross(omega[j].expand_as(world),world)
            motion=vel@s['axes']
        else:
            rot=np.eye(3,dtype='f')
            rel=pos-s['centre']
            motion=None
        cpos,_=m.solve(rel@s['axes'],motion,s,b.scale,False)
        good=np.flatnonzero((cpos[:,2].numpy()>.2*b.scale)&(opacity>=1./255))
        if not len(good):continue
        x,y,z=cpos.numpy()[good].T
        x=x/z;y=y/z
        u=x*K[0,0]+K[0,2]-.5;v=y*K[1,1]+K[1,2]-.5
        L=(s['axes'].numpy().T@rot).astype('d')
        # Clamp perspective derivatives for off-frustum centers as in the Gaussian rasterizer.
        x=x.clip(-1.3*480/K[0,0],1.3*480/K[0,0])
        y=y.clip(-1.3*320/K[1,1],1.3*320/K[1,1])
        aa=(L[0]-x[:,None]*L[2])*(K[0,0]/z)[:,None]
        bb=(L[1]-y[:,None]*L[2])*(K[1,1]/z)[:,None]
        aa=np.einsum('ij,ijk->ik',aa,cov[good]);bb=np.einsum('ij,ijk->ik',bb,cov[good])
        a=(aa*aa).sum(1)+.3;d=(aa*bb).sum(1);f=(bb*bb).sum(1)+.3
        keep=(u+3.4*np.sqrt(a)>=x0)&(v+3.4*np.sqrt(f)>=y0)&(u-3.4*np.sqrt(a)<x0+w)&(v-3.4*np.sqrt(f)<y0+h)
        if not keep.any():continue
        ids=good[keep]
        a,d,f,u,v,z=[t[keep] for t in (a,d,f,u,v,z)]
        det=a*f-d*d
        assert det.min()>0
        direction=torch.nn.functional.normalize(rel[ids],dim=1)@torch.tensor(rot)
        rgb=(c.fn(3,feat[ids],direction)+.5).clamp_min(0).numpy()
        inside=(u>=-.5)&(u<959.5)&(v>=-.5)&(v<639.5)
        outside=np.ones(len(u),'f')
        outside[inside]=lab[np.rint(v[inside]).astype(int),np.rint(u[inside]).astype(int)]!=target
        ax=np.sqrt((a+f+np.hypot(a-f,2*d))*.5)
        kind=1 if actor==target else (2 if actor else 0)
        part=np.column_stack((u-x0,v-y0,z/b.scale,opacity[ids],np.sqrt(a),np.sqrt(f),f/det,-d/det,a/det,
            np.full_like(a,kind),outside,rgb,ax,np.sqrt(det)/ax))
        out.append(part)
    cloud=np.concatenate(out)
    cloud=np.ascontiguousarray(cloud[cloud[:,2].argsort(kind='stable')],dtype='f')
    assert cloud.shape[1]==16 and np.isfinite(cloud).all()
    return cloud

def tasks():
    rows=read(D.parent/'gray20/cases.json')['cases']
    for r,target,cam in [(rows[1],2,1),(rows[2],18,2)]:
        i=r['raw'];x,y,w,h=r['xywh']
        for off in ([0,-1,1,-2,-3,-4,-5] if cam==1 else [0,-1,1,-2,2,-3,3]):
            j=i+off
            with np.load(N/f'masks/{j:03}_{cam}.npz') as z:lab=np.repeat(np.repeat(z['physical'],2,0),2,1)
            yy,xx=np.where(lab==target)
            if cam==1:l,t=max(int(xx.min())-8,0),y+int(yy.min())-320
            else:l,t=min(960-w,max(0,x+off*83)),min(640-h,y+int(yy.min())-478)
            if not off:assert (l,t)==(x,y)
            yield (j,r['cam']),target,cam,(l,t,w,h),lab

def main():
    free()
    subprocess.run(['g++','-O3','-shared','-fPIC',str(H/'edge.cpp'),'-o',str(D/'edge.so')],check=True)
    fn=ct.CDLL(str(D/'edge.so')).trace
    fn.restype=None;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    start=time.time()
    b,m,_=c.test.load()
    print('loading',flush=True)
    data=load()
    with torch.no_grad():
        for k,v in data['bank'].items():getattr(b.bank,k).copy_(torch.tensor(v))
    b.bank.enabled_residual=True
    parts={0:prepare(data['static'],slice(None))}
    for k in np.unique(data['dynamic']['owner']):parts[int(k)]=prepare(data['dynamic'],data['dynamic']['owner']==k)
    del data
    print('loaded',time.time()-start,flush=True)
    for key,target,cam,crop,lab in tasks():
        free()
        cloud=project((b,m,parts),key,target,crop,lab)
        l,t,w,h=crop
        out=np.zeros((h,w,20),'f');out[:,:,[0,7]]=1
        fn(len(cloud),w,h,cloud.ctypes.data,out.ctypes.data)
        out[:,:,[0,7]]=np.abs(out[:,:,[0,7]])
        assert np.isfinite(out).all() and np.abs(out[:,:,:4].sum(2)-1).max()<.0003
        f=D/f'edge_{key[0]:03}_{cam}.npz'
        np.savez_compressed(f,layers=out,rect=crop,checkpoint=receipt['checkpoint'],source=sha(Path(__file__)),cpp=sha(H/'edge.cpp'))
        print(key,crop,len(cloud),time.time()-start,flush=True)
if __name__=='__main__':main()
