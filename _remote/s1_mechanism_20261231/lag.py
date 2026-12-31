"""One source frame at a time. Identical target, anchor, direction and transfer support."""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe import *
from scipy.sparse import csr_matrix
def solve(A,B,Y):
    mass=np.asarray(A.sum(0)).ravel()
    mu=np.asarray(B.sum(0)).ravel()/np.maximum(mass,1e-8)
    z=B.data-A.data*mu[A.indices]
    D=csr_matrix((z,A.indices,A.indptr),shape=A.shape)
    support=np.bincount(A.indices,weights=z*z/A.data,minlength=A.shape[1]).astype('f')
    def fit(C,w,res,bound):
        u=np.zeros((A.shape[1],3),'f')
        lr=.45/(w[:,None]+1)
        for k in range(16):
            u+=lr*(C.T@(res-C@u)-u)
            np.clip(u,-bound,bound,out=u)
        return u
    a=fit(A,mass,Y,63.75)
    v=fit(D,support,Y-A@a,(63.75-np.abs(a))/(1+np.abs(mu[:,None])))
    return a,v,mu,support
def run(tag):
    group='left_only'
    b,m,actor,cache,data=context(tag,group)
    frames={};fits={}
    for rec,key,body,native,gt in data:
        t=key[0]
        cloud=project(cache,b,m,key,actor,rec['xyxy'])
        A,B,T,R=c.sparse(cloud,body)
        assert np.array_equal(A.indices,B.indices) and np.array_equal(A.indptr,B.indptr)
        B.indices=A.indices;B.indptr=A.indptr
        Y=gt.astype('f')-native
        fits[t]=solve(A,B,Y)
        frames[t]=(A,B,Y,native)
    log(tag,'single',len(fits))
    rows=[]
    for t,(A,B,Y,native) in frames.items():
        for s in (-1,1):
            ids=[t,t+s,t+5*s]
            if ids[-1] not in frames:continue
            ok=np.logical_and.reduce([fits[j][3]>=.1 for j in ids])
            assert ok.any()
            # Common support selection uses only render weights, not colors.
            coverage=float(fits[t][3][ok].sum(dtype='d')/fits[t][3].sum(dtype='d'))
            images=[];stats=[]
            for j in ids:
                a,v,mu,w=fits[j]
                v=v*ok[:,None]
                dc=A@a
                delta=B@v-A@(mu[:,None]*v)
                r=Y-dc
                images.extend([image(native+dc),image(native+dc+delta)])
                stats.append(dict(source=j,dot=float(np.sum(r*delta,dtype='d')),
                    norm=float(np.sum(delta*delta,dtype='d')),base=float(np.sum(r*r,dtype='d'))))
            file=OUT/f'lag_{tag}_{t}_{s}.npy'
            arr=np.stack(images)
            if file.exists():assert np.array_equal(arr,np.load(file,allow_pickle=False))
            else:np.save(file,arr)
            rows.append(dict(raw=t,sign=s,file=file.name,sha=sha(file),support=coverage,
                  parents=int(ok.sum()),stats=stats))
    assert len(rows)==2*(len(data)-5)
    save(OUT/f'lag_{tag}.json',dict(source=sha(Path(__file__)),probe=sha(HERE/'probe.py'),
             checkpoint=CHECK,keys=K,actor=tag,rows=rows))
    log(tag,'lag done',len(rows))
if __name__=='__main__':
    os.sched_setaffinity(0,{cores[int(sys.argv[2])%len(cores)]})
    run(sys.argv[1])
