"""Frozen original weights, no point motion. Contrast probes are diagnostics only."""
from pathlib import Path
import sys, os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe import *
import consistency as con
from scipy.sparse import csr_matrix
def folds(raw,mode):
    assert list(raw)==list(range(min(raw),max(raw)+1))
    for side in (0,1):
        a=(np.arange(len(raw))%2==0 if mode=='inter' else np.arange(len(raw))<(len(raw)+1)//2)
        train=np.flatnonzero(a==side)
        test=np.flatnonzero(a!=side)
        assert set(train).isdisjoint(test) and len(train)>=4
        yield train,test
def fit(frames,train,test,mode,values,size):
    # Same DC update as color_split.fit, shared across all selectors.
    n=len(size)
    a=np.zeros((n,3),'f')
    def key(i):return frames[i][0]
    mass=np.zeros(n,'f')
    for i in train:mass+=np.asarray(frames[i][1].sum(0)).ravel()
    denom=c.lr/(mass[:,None]+c.ridge)
    for _ in range(16):
        grad=np.zeros_like(a)
        for i in train:
            _,A,B,Y,native=frames[i]
            grad+=A.T@(Y-A@a)
        a+=denom*(grad-a*c.ridge)
        a.clip(-63.75,63.75,out=a)
    report=list(test)+([] if mode!='inter' else list(train))
    def out(i,name,delta):
        raw,A,B,Y,native=frames[i]
        label=('seen' if i in train else mode)+'_'+name
        assert label not in values[raw]
        values[raw][label]=image(native+delta)
    for i in report:out(i,'dc',frames[i][1]@a)
    # Center the contrast coordinate on TRAIN observations only. Same
    # normalization, same starting RGB, same per-child limit for every arm.
    mu=np.zeros(n,'f')
    for i in train:mu+=np.asarray(frames[i][2].sum(0)).ravel()
    mu/=np.maximum(mass,1.e-8)
    assert np.max(np.abs(mu))<=1.001
    res={}
    grads=[]
    support=np.zeros(n,'f')
    D={}
    for i in train:
        raw,A,B,Y,native=frames[i]
        res[i]=Y-A@a
        z=B.data-A.data*mu[A.indices]
        D[i]=csr_matrix((z,A.indices,A.indptr),shape=A.shape,copy=False)
        support+=np.bincount(A.indices,weights=z*z/A.data,minlength=n).astype('f')
        grads.append(D[i].T@res[i])
    grad=np.stack(grads).astype('d')
    # Paired cross-products exclude the self term: one large frame cannot
    # count as cross-time agreement. All rankings use training frames only.
    energy=(grad**2).sum((0,2))
    cross=(grad.sum(0)**2).sum(1)-energy
    eligible=np.flatnonzero(support>=.1)
    k=len(eligible)//4
    assert k>0
    def top(score):return eligible[np.argsort(-score[eligible],kind='stable')[:k]]
    selectors={'large':top(size),'energy':top(energy/(support+1)),
        'cross':top(cross/(support+1)), 'all':np.arange(n)}
    # Compute a common full contrast update, then measure the effect of
    # retaining each budget-matched subset. No refit of subsets.
    u=np.zeros_like(a)
    bound=(63.75-np.abs(a))/(1+np.abs(mu[:,None]))
    for _ in range(16):
        delta=np.zeros_like(a)
        for i in train:delta+=D[i].T@(res[i]-D[i]@u)
        u+=.45/(support[:,None]+1)*(delta-u)
        np.clip(u,-bound,bound,out=u)
    for sn,ids in selectors.items():
        v=np.zeros_like(u);v[ids]=u[ids]
        p=a-mu[:,None]*v
        assert np.max(np.abs(p)+np.abs(v))<63.751
        for i in report:
            _,A,B,Y,native=frames[i]
            out(i,sn,A@p+B@v)
    # Evaluate directional transfer of the full detail update separately
    # from its magnitude. Computed in float before rounding/clipping.
    record=[]
    for i in test:
        raw,A,B,Y,native=frames[i]
        r=Y-A@a
        detail=B@u-A@(mu[:,None]*u)
        prod=float(np.sum(r*detail,dtype='d'))
        mag=float(np.sum(detail*detail,dtype='d'))
        record.append(dict(raw=raw,nearest=int(min(abs(raw-key(j)) for j in train)),
            dc_sse=float(np.sum(r*r,dtype='d')),alignment=prod,squared_norm=mag,
            delta_sse=mag-2*prod,channels=int(r.size),
            covered=float(np.bincount(A.indices,weights=A.data,minlength=n)[mass>=1].sum()/A.data.sum(dtype='d'))))
    return dict(mode=mode,train=[key(i) for i in train],test=record,eligible=len(eligible),budget=k,
        overlap=len(np.intersect1d(selectors['energy'],selectors['cross']))/k)
def main(tag,group):
    b,m,actor,cache,data=context(tag,group)
    frames=[]
    for rec,key,body,native,gt in data:
        cloud=project(cache,b,m,key,actor,rec['xyxy'])
        A,B,T,R=c.sparse(cloud,body)
        # Both matrices have identical sparsity, share their indexing.
        assert np.array_equal(A.indptr,B.indptr) and np.array_equal(A.indices,B.indices)
        B.indices=A.indices;B.indptr=A.indptr
        frames.append((key[0],A,B,gt.astype('f')-native,native))
    log('project',tag,group,sum(f[1].nnz for f in frames))
    consistency=con.evaluate(tag,group,[f[:4] for f in frames])
    log('consistency',tag,group)
    raw=[f[0] for f in frames]
    values={i:{} for i in raw};splits=[]
    for mode in ('inter','block'):
        for train,test in folds(raw,mode):
            splits.append(fit(frames,train,test,mode,values,cache[2]*cache[3]))
            log('fit',tag,mode,len(train))
    diff=[]
    for i in raw:
        prev=np.load(N/'color'/f'{tag}_{i:03d}.npy',allow_pickle=False)[0]
        diff.append(np.abs(prev.astype(int)-values[i]['inter_dc']))
    assert max(d.max() for d in diff)<=1
    put(tag,'temporal',group,values,dict(temporal=sha(Path(__file__)),consistency=sha(HERE/'consistency.py'),
        angles=consistency,splits=splits,dc_max_u8=int(max(d.max() for d in diff)),
        dc_disagreements=sum(int(np.count_nonzero(d)) for d in diff)))
if __name__=='__main__':
    os.sched_setaffinity(0,{cores[int(sys.argv[2])%len(cores)]})
    main(sys.argv[1],sys.argv[3])
