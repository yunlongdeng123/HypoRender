"""Pair only surviving original primitives by immutable uid. Raw state stays on server."""
from pathlib import Path
import os,sys,gzip,hashlib,json
import numpy as np
import torch
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from run import D,J,sha,read,ARMS,STOP,free
torch.set_num_threads(1)
def load(tag,n):
    p=D/tag/'smoke'/f'complete_{STOP:06}.pt'
    h=sha(p)
    assert h==read(p.with_suffix('.pt.json'))['sha256']
    with gzip.open(p,'rb') as f:
        c=torch.load(f,map_location='cpu',weights_only=False)
    assert c['step']==STOP and c['counters']['smoke']
    a=c['dynamic']
    u=c['unique_rows']['dynamic']['uid'].numpy()
    xyz=a[1].detach().numpy()
    own=a[-1].detach().numpy().ravel()
    assert xyz.shape==(len(u),3) and len(own)==len(u)==len(np.unique(u)) and u.min()>=0
    keep=u<n
    return h,u[keep],own[keep],xyz[keep]
def main():
    assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_initialized()
    free()
    T=np.loadtxt(J/'runtime/inputs/transform_matrix.txt')
    scale=np.linalg.norm(T[:3,0])
    n=672078
    a,x,i,p=load(ARMS[0],n)
    b,y,j,q=load(ARMS[1],n)
    ids,l,r=np.intersect1d(x,y,assume_unique=True,return_indices=True)
    assert np.array_equal(i[l],j[r]) and len(ids)>n/2
    item=np.linalg.norm(p[l].astype('d')-q[r],axis=1)*1000/scale
    assert np.isfinite(item).all()
    names=read(J.parent/'s1_visibility_20270101/fixed.json')['actors']
    def summary(z):
        lo,mid,hi=np.quantile(z,[.25,.5,.95])
        return dict(n=len(z),mm25=lo,median_mm=mid,mm95=hi,over10mm=int((z>10).sum()),over50mm=int((z>50).sum()))
    doc=dict(shape=a,center=b,initial=n,retained=[len(x),len(y)],common=summary(item),
        matched={k:summary(item[i[l]==int(k[1:])+1]) for k in names},code=sha(H/'centers.py'))
    assert not torch.cuda.is_initialized()
    print(doc['common'],doc['matched']['a1'],doc['matched']['a17'],free())
    with (D/'centers.json').open('xb') as f:f.write((json.dumps(doc,sort_keys=True,allow_nan=False)+'\n').encode())
if __name__=='__main__':main()
