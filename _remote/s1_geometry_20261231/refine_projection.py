"""CPU self-occlusion approximation, at the frozen physical sensor/times and 960 pixel width.
Integrate a quadrature lattice at one ray per labelled 480 pixel, with the same alpha cutoff.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refine_extract import *
import rolling_test as test
from scipy.spatial.transform import Rotation
import ctypes as ct,subprocess
import torch
from collections import Counter
cpp=r"""
#include <cmath>
#include <algorithm>
using namespace std;
extern "C" void mass(int n,float *in, unsigned char* mask, float* T, float *out){
for(int i=0;i<n;++i){
 float *p=in+6*i;float u=p[0],v=p[1],a=p[2],b=p[3],c=p[4],o=p[5];
 if(o<=1.f/255) continue;
 float det=a*c-b*b,cut=2*logf(o*255);
 if(!(det>0)) continue;
 float radius=sqrtf(c*cut);
 int y0=max(0,(int)ceilf((v-radius)*.5f)),y1=min(319,(int)floorf((v+radius)*.5f));
 float accum=0;
 for(int y=y0;y<=y1;y++){
  float dy=y*2-v,r=dy*dy/c;
  float xmid=u+dy*b/c,xx=sqrtf(max(0.f,det/c*(cut-r)));
  int x0=max(0,(int)ceilf((xmid-xx)*.5f)),x1=min(479,(int)floorf((xmid+xx)*.5f));
  for(int x=x0;x<=x1;x++){
   int k=x+y*480;if(!mask[k]||T[k]<1e-4)continue;
   float dx=x*2-xmid;
   float w=min(.99f,o*expf(-.5f*(r+dx*dx*c/det)));
   accum+=T[k]*w;T[k]*=1-w;
  }
 }
 out[i]=accum;
}
}
"""
def compile_kernel():
    import tempfile
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        file=Path(tmp)/'mask.so'
        subprocess.run(['g++','-x','c++','-O3','-shared','-fPIC','-o',str(file),'-'],input=cpp.encode(),check=True)
        lib=ct.CDLL(str(file));mass=lib.mass
        mass.argtypes=[ct.c_int]+[ct.c_void_p]*4;mass.restype=None
    return mass
def quant(x,w):
    ids=x.argsort()
    return x[ids][np.searchsorted(np.cumsum(w[ids],dtype='d'),w.sum(dtype='d')*np.array([.5,.9]))]
def rotation(q):
    return Rotation.from_quat(q[..., [1,2,3,0]]).as_matrix().astype('f')
def prepare(a,actor):
    take=a['owner']==actor
    x=torch.tensor(a['xyz'][take]);sig=np.exp(a['log_sigma'][take])
    cov=rotation(a['rotation'][take])*sig[:,None,:]
    alpha=1/(1+np.exp(-a['logit'][take,0]))
    return x,cov,alpha,sig.max(1),a['lineage'][take]
@torch.no_grad()
def evaluate(cache,mass,b,m,key,row):
    i,c=row['raw'],row['camera'];actor=int(row['actor'][1:])+1
    x,cov,alpha,long,roots=cache
    s=b.rolling.rows[i,c];j=b.bank.index[actor]
    cam=test.view(i,c,np.asarray(s['c2w']),s['t'],False)
    p,q,av=b.bank.pose_for(cam)
    assert av[j]
    rot=rotation(q[j].numpy())
    world=x@torch.tensor(rot.T)
    rel=(world+p[j]-s['centre'])@s['axes']
    if key=='G10':
        spin=m.angular(b.bank,cam,q)[j]
        vel=.2*b.bank.velocity_for(cam)[j]+torch.linalg.cross(spin.expand_as(world),world)
        rel,_=m.solve(rel,vel@s['axes'],s,b.scale,False)
    K=cal[i,c]
    ids=np.flatnonzero(rel[:,2].numpy()>.05*b.scale)
    x,y,z=rel.numpy()[ids].T
    x=x/z;y=y/z
    u=x*K[0,0]+K[0,2]-.5;v=y*K[1,1]+K[1,2]-.5
    L=s['axes'].numpy().T@rot
    A=(L[0]-x[:,None]*L[2])*(K[0,0]/z)[:,None]
    B=(L[1]-y[:,None]*L[2])*(K[1,1]/z)[:,None]
    A=np.einsum('ij,ijk->ik',A,cov[ids]);B=np.einsum('ij,ijk->ik',B,cov[ids])
    a=(A*A).sum(1)+.3;d=(A*B).sum(1);e=(B*B).sum(1)+.3
    long_px=np.sqrt((a+e+np.hypot(a-e,2*d))*.5)
    area=np.pi*np.sqrt(np.maximum(a*e-d*d,0))
    order=z.argsort()
    packed=np.ascontiguousarray(np.stack([u,v,a,d,e,alpha[ids]],1)[order],dtype='f')
    mk=mask(i,c,actor)
    assert mk.sum()==row['pixels_480']
    T=np.ones(mk.shape,'f')
    weights=np.zeros(len(order),'f')
    mass(len(order),*[v.ctypes.data for v in [packed,mk,T,weights]])
    weight=weights[np.argsort(order)]
    total=weight.sum(dtype='d')
    assert abs(total-(1-T).sum(dtype='d'))<.001*total
    med,p90=quant(long_px,weight)
    broad=long_px>4
    big=long[ids]>.01
    record=dict(raw=i,camera=c,actor=row['actor'],group=row['group'],pixels=int(mk.sum()),
            self_alpha=total/mk.sum(),median=float(med),p90=float(p90),area_median=float(quant(area,weight)[0]),
            broad=float(weight[broad].sum()/total),spatial=float(weight[big].sum()/total),
            broad_subthreshold=float(weight[broad&~big].sum()/total),effective_rows=float(total**2/(weight**2).sum()),
            effective_origins=float(total**2/(np.bincount(roots[ids],weights=weight)**2).sum()))
    return record
from functools import lru_cache
@lru_cache(16)
def mask(i,c,actor):
    k=tr.CAMS.index(c)
    with np.load(N/f'masks/{i:03}_{k}.npz',allow_pickle=False) as z:
        return (z['physical']==actor).astype('B')
cal={(v['raw'],v['camera']):np.diag([2.,2.,1.])@np.array(v['K']) for v in read(N/'runtime/views.json')}
def run(key,rows):
    mass=compile_kernel()
    a,meta=load(key)
    b,m,_=test.load()
    for k in ['base_positions','base_quaternions','residual']:
        with torch.no_grad():getattr(b.bank,k).copy_(torch.tensor(a[k]))
    b.bank.enabled_residual=True
    out=[]
    for actor in sorted({v['actor'] for v in rows}):
        cache=prepare(a,int(actor[1:])+1)
        for row in rows:
            if row['actor']==actor:out.append(evaluate(cache,mass,b,m,key,row))
        print(key,actor,len(out),budget(),flush=True)
    return out
if __name__=='__main__':
    p=N/'cohort/keys.json'
    assert sha(p)=='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
    keys=read(p)
    rows=[x for x in keys if x['group'] in ['left_only','left_paired']]
    assert len(rows)==150
    pairs={(x['raw'],x['actor']) for x in rows if x['group']=='left_paired'}
    rows.extend([x for x in keys if x['group']=='front' and (x['raw'],x['actor']) in pairs])
    assert len(rows)==225
    for actor in sorted({x['actor'] for x in keys}):
        images=[x for x in keys if x['actor']==actor and x['camera']=='CAM_FRONT']
        for j in np.unique(np.linspace(0,len(images)-1,5).astype(int)):
            if images[j] not in rows:rows.append(images[j])
    for key in ['G10','S10']:
        data=run(key,rows)
        save(D/f'projection_{key}.json',dict(source=sha(Path(__file__)),checkpoint=checkpoint(key)[1],views=sha(p),rows=data))
