"""Paired frozen-render ablation, no checkpoint updates. CPU only.
Each actor and camera cohort is independent. Fit even and odd frames separately,
predict ONLY on the opposite fold. No target-interval information in the basis.
"""
import sys,ctypes as ct
import resource
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import refine_projection as rp
from refine_projection import N,np,torch,read,sha,rotation,test
from build_runtime import R,save,space
def budget():
    space()
    used=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert used<6_500_000_000
    return used
from scipy.sparse import csr_matrix,vstack
import score_scan as sc
from score_scan import e,photo
out=N/'color'
steps=16
ridge=1.
lr=.45
scope={}
exec((R/'engine/utils/sh_utils.py').read_text(),scope)
fn=scope['eval_sh']
kernel=ct.CDLL(str(out/'kernel.so')).splat
kernel.restype=ct.c_long
kernel.argtypes=[ct.c_int]*4+[ct.c_void_p]*8+[ct.c_long]

@torch.no_grad()
def project(cache,b,m,key,actor,xyxy):
    x,cov,alpha,long,roots,feat,idx=cache
    i,c=key
    s=b.rolling.rows[i,c];j=b.bank.index[actor]
    cam=test.view(i,c,np.asarray(s['c2w']),s['t'],False)
    p,q,av=b.bank.pose_for(cam)
    assert av[j]
    rot=rotation(q[j].numpy())
    world=x@torch.tensor(rot.T)
    rel=world+p[j]-s['centre']
    direction=torch.nn.functional.normalize(rel,dim=1)@torch.tensor(rot)
    rgb=(fn(3,feat,direction)+.5).clamp_min(0).numpy()
    spin=m.angular(b.bank,cam,q)[j]
    vel=.2*b.bank.velocity_for(cam)[j]+torch.linalg.cross(spin.expand_as(world),world)
    rel,_=m.solve(rel@s['axes'],vel@s['axes'],s,b.scale,False)
    K=rp.cal[i,c]
    x,y,z=rel.numpy().T
    assert z.min()>b.scale*.2
    x=x/z;y=y/z
    u=x*K[0,0]+K[0,2]-.5-xyxy[0];v=y*K[1,1]+K[1,2]-.5-xyxy[1]
    L=s['axes'].numpy().T@rot
    A=(L[0]-x[:,None]*L[2])*(K[0,0]/z)[:,None]
    B=(L[1]-y[:,None]*L[2])*(K[1,1]/z)[:,None]
    A=np.einsum('ij,ijk->ik',A,cov);B=np.einsum('ij,ijk->ik',B,cov)
    a=(A*A).sum(1)+.3;d=(A*B).sum(1);f=(B*B).sum(1)+.3
    det=a*f-d*d
    assert det.min()>0
    ii=np.arange(len(z));gx=A[ii,idx];gy=B[ii,idx]
    cx=(gx*f-gy*d)/det;cy=(gy*a-gx*d)/det
    den=np.sqrt(2*np.maximum(1-gx*cx-gy*cy,1e-6))
    cloud=np.ascontiguousarray(np.column_stack((u,v,z/b.scale,alpha,a,f,f/det,-d/det,a/det,cx/den,cy/den,rgb,z*0)),dtype='f')
    assert np.isfinite(cloud).all() and cloud.shape==(len(z),15)
    return cloud

def sparse(cloud,body):
    n=len(cloud);h,w=body.shape;t=int(body.sum())
    pixel=np.full(body.shape,-1,'i');pixel[body]=np.arange(t)
    trans=np.empty(t,'f');replay=np.empty((t,3),'f')
    slots=32*t
    while True:
        row,idx,alpha,contrast=[np.empty(slots,kind) for kind in 'iiff']
        ptr=[a.ctypes.data for a in (pixel,cloud,trans,replay,row,idx,alpha,contrast)]
        k=kernel(n,w,h,t,*ptr,slots)
        if k<=slots:break
        slots=k
    assert 0<k and np.abs(contrast[:k]).max()<=1 and (np.abs(contrast[:k])<=alpha[:k]+1e-6).all()
    def mat(data):return csr_matrix((data[:k],(row[:k],idx[:k])),shape=(t,n))
    return mat(alpha),mat(contrast),trans,replay

def fit(frames,parity):
    ids=[i for i,f in enumerate(frames) if f[0]['raw']%2==parity]
    test_ids=sorted(set(range(len(frames)))-set(ids))
    assert ids and test_ids
    A,B=[vstack([frames[i][k] for i in ids],format='csr') for k in (1,2)]
    Y=np.concatenate([frames[i][3] for i in ids])
    denom=lr/(np.asarray(A.sum(0)).T+ridge)
    for split in [False,True]:
        a=np.zeros((A.shape[1],3),'f');b=np.zeros_like(a)
        for _ in range(steps):
            r=Y-A@a
            if split:r-=B@b
            a+=denom*(A.T@r-ridge*a)
            if split:b+=denom*(B.T@r-ridge*b)
            # Bound each virtual child's RGB delta by 1/4 of the intensity range.
            scale=np.maximum(1.,(np.abs(a)+np.abs(b))/63.75)
            a/=scale;b/=scale
        for i in test_ids:
            record,C,D,y,pred=frames[i][:5]
            delta=C@a
            if split:delta+=D@b
            assert np.isfinite(delta).all() and abs(delta).max()<64
            frames[i].append(np.rint(pred+delta).clip(0,255).astype('B'))

def run():
    space()
    keys=N/'cohort/keys.json'
    assert sha(keys)=='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
    a,meta=rp.load('G10')
    info=read(out/'color.json')
    assert meta['checkpoint']==info['checkpoint'] and info['degree']==3
    app=[]
    for name in ['base','coeff']:
        f=out/(name+'.bin');v=info['files'][name]
        assert sha(f)==v['hash']
        app.append(np.memmap(f,'f','r',shape=tuple(v['shape'])))
    b,m,_=test.load()
    with torch.no_grad():
        for k in ['base_positions','base_quaternions','residual']:
            getattr(b.bank,k).copy_(torch.tensor(a[k]))
    b.bank.enabled_residual=True
    scene=photo.check_inputs()
    root=N/'F10'
    man=read(root/'manifest.json')
    assert man['checkpoint']==meta['checkpoint']
    rows=[]
    for group in ('left_only','left_paired'):
        subset=[r for r in read(keys) if r['group']==group]
        assert len(subset)==75
        for tag in sorted({r['actor'] for r in subset}):
            frames=[]
            actor=1+int(tag[1:])
            take=a['owner']==actor
            feat=torch.tensor(np.concatenate([u[take] for u in app],axis=1)).transpose(1,2)
            cache=(*rp.prepare(a,actor),feat,a['log_sigma'][take].argmax(1))
            for r in subset:
                if r['actor']!=tag:continue
                key=r['raw'],r['camera'];name=e.filename(key)
                pred=e.image(root/name,man['files'][name]['native'])
                gt=e.gt_at(scene,key)
                (record,cut,body,core),=[u for u in photo.regions(scene,key) if u[0]['actor']==tag]
                assert record['pixels_480']==r['pixels_480']
                cloud=project(cache,b,m,key,actor,record['xyxy'])
                A,B,trans,replay=sparse(cloud,body)
                masked=pred[cut][body]
                valid=(trans<.02)&core[body]
                err=np.abs(masked[valid]-replay[valid]*255)
                record.update(group=group,retained=float(A.data.sum(dtype='d')/(1-trans).sum(dtype='d')),
                    core_replay_n=int(valid.sum()),core_replay_mae=float(err.mean()) if valid.any() else None)
                frames.append([record,A,B,gt[cut][body].astype('f')-masked,masked])
            print('projected',tag,group,len(frames),frames[-1][0],budget())
            for parity in (0,1):fit(frames,parity)
            for record,A,B,y,pred,parent,split in frames:
                dest=out/(tag+'_%03d.npy'%record['raw'])
                values=np.stack([parent,split])
                if dest.exists():assert np.array_equal(np.load(dest),values)
                else:np.save(dest,values)
                rows.append(dict(**record,file=dest.name,hash=sha(dest)))
            print('done',tag,group,budget())
            del frames,cache
    assert len(rows)==len(set(v['file'] for v in rows))==150
    save(out/'predictions.json',dict(steps=steps,ridge=ridge,learning_rate=lr,keys=sha(keys),checkpoint=meta['checkpoint'],
        kernel=sha(HERE/'color_weights.cpp'),projection=sha(HERE/'refine_projection.py'),source=sha(Path(__file__)),views=rows))
if __name__=='__main__':run()
