"""Independent co-visible LiDAR points and real-image masks for quality assessment."""
from pathlib import Path
import hashlib,os,json,time
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
HI=HERE.parent/'hires'
INDEX=json.loads((HI/'data.json').read_bytes())['samples']
W,H=960,640


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):
            h.update(buf)
    return h.hexdigest()


def write(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+str(time.time_ns()))
    with tmp.open('xb') as f:
        f.write((json.dumps(data,indent=2,allow_nan=False)+'\n').encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def packet(n):
    s=INDEX[n]
    assert s['n']==n and s['split']==('holdout' if n%5==4 else 'train')
    p=HI/'prepared'/s['split']/f'{n:03}.npz'
    assert sha(p)==s['packet']
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def matches(z,c):
    # Project the central front camera depth to the adjacent camera. Compare
    # only independently depth-supported, mutually visible sample pairs.
    depth=z['depth']
    valid=z['valid']
    front=(depth[0]>.4)&valid[0]
    y,x=np.nonzero(front)
    rays=np.stack([x,y,np.ones_like(x)],1)@np.linalg.inv(z['K'][0]).T
    T=z['view'][c]@np.linalg.inv(z['view'][0])
    xyz=(rays*depth[0,y,x,None])@T[:3,:3].T+T[:3,3]
    h=xyz@z['K'][c].T
    u,v=(h[:,:2]/np.maximum(h[:,2:],1.e-6)).T
    j=np.flatnonzero((u>=1)&(u<W-2)&(v>=1)&(v<H-2)&(h[:,2]>.4))
    q=np.rint(u[j]).astype(int)
    r=np.rint(v[j]).astype(int)
    by,bx=np.mgrid[-1:2,-1:2].reshape(2,-1)
    U=q[:,None]+bx
    V=r[:,None]+by
    err=np.abs(depth[c,V,U]-h[j,2,None])
    d2=(U-u[j,None])**2+(V-v[j,None])**2
    ok=(err<(.20+.015*h[j,2,None]))&valid[c,V,U]&(depth[c,V,U]>.4)&(d2<=1.5**2)
    ix=np.argmin(np.where(ok,d2+err**2,np.inf),axis=1)
    a=np.flatnonzero(ok.any(1))
    b=ix[a]
    # Use each measured side pixel at most once, retaining the closest correspondence.
    order=np.argsort(d2[a,b],kind='stable')
    _,i=np.unique((U[a,b]+W*V[a,b])[order],return_index=True)
    a=a[order[i]]
    b=ix[a]
    return (y[j[a]],x[j[a]]),(V[a,b],U[a,b])


def check(n):
    z=packet(n)
    record=dict(raw=n,person=[int(k.sum()) for k in z['mask']],matches=[])
    assert record['person']==INDEX[n]['hits']
    for c in (1,2):
        f,s=matches(z,c)
        record['matches'].append(len(f[0]))
    return record


if __name__=='__main__':
    import concurrent.futures as cf
    cv2.setNumThreads(1)
    with cf.ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(check,range(198)))
    counts=np.asarray([r['matches']for r in rows])
    result=dict(source=sha(HI/'data.json'),script=sha(__file__),frames=len(rows),
        pairs=counts.sum(0).tolist(),min_pairs=counts.min(0).tolist(),
        timestamps=(counts>0).sum(0).tolist(),people=sum(sum(x['person']) for x in rows),
        rows=rows)
    print({k:v for k,v in result.items() if k!='rows'})
    write(HERE/'geometry692.json',result)
