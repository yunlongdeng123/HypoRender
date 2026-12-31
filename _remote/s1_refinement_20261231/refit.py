"""Equal-budget prospective selection, with separate re-fitting for every subset."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_probe import *
from temporal import folds
import rank
def select_fold(frames,train,test,mode,values,size):
    raw=[f[0] for f in frames]
    n=len(size)
    a=np.zeros((n,3),'f')
    mass=sum(np.asarray(frames[i][1].sum(0)).ravel() for i in train)
    coef=.45/(mass[:,None]+1)
    for _ in range(16):
        g=np.zeros_like(a)
        for i in train:
            _,A,B,Y,_=frames[i]
            g+=A.T@(Y-A@a)
        a+=coef*(g-a)
        np.clip(a,-63.75,63.75,out=a)
    mu=sum(np.asarray(frames[i][2].sum(0)).ravel() for i in train)/np.maximum(mass,1.e-8)
    assert np.max(np.abs(mu))<=1.001
    grads=[];sup=[];res={};baseline={}
    for i in train:
        _,A,B,Y,_=frames[i]
        res[i]=Y-A@a
        z=B.data-A.data*mu[A.indices]
        D=csr_matrix((z,A.indices,A.indptr),shape=A.shape,copy=False)
        grads.append(D.T@res[i])
        sup.append(np.bincount(A.indices,weights=z*z/A.data,minlength=n))
        del z,D
    grad=np.stack(grads).astype('d');weight=np.stack(sup)
    selectors=rank.choose([raw[i] for i in train],grad,weight,size)
    budget=len(selectors['large'])
    assert all(len(k)==budget>0 for k in selectors.values())
    mid=(len(train)+1)//2
    total=weight.sum(0)
    ga=grad[:mid].sum(0)/(1+weight[:mid].sum(0))[:,None]
    gb=grad[mid:].sum(0)/(1+weight[mid:].sum(0))[:,None]
    reliability=np.clip(2*(ga*gb).sum(1)/np.maximum(1.e-12,((ga**2+gb**2).sum(1))),0,1).astype('f')
    for i in test:
        t,A,B,Y,native=frames[i]
        baseline[i]=native+A@a
        values[t][mode+'_dc']=image(baseline[i])
    for arm,ids in selectors.items():
        # Use only the selected columns during fitting. Unselected contrast
        # coefficients remain exactly zero. Per-point DC is common and frozen.
        s=np.sort(ids)
        assert len(np.unique(s))==budget and total[s].min()>=.1
        blocks=[]
        for i in train:
            A,B=frames[i][1:3]
            U=A[:,s];V=B[:,s]
            assert U.nnz==V.nnz
            V.data-=U.data*mu[s][V.indices]
            blocks.append(V)
        u=np.zeros((len(s),3),'f')
        bound=(63.75-np.abs(a[s]))/(1+np.abs(mu[s,None]))
        rate=(.45/(1+total[s,None])).astype('f')
        for _ in range(16):
            gradstep=np.zeros_like(u)
            for i,F in zip(train,blocks):gradstep+=F.T@(res[i]-F@u)
            u+=rate*(gradstep-u)
            np.clip(u,-bound,bound,out=u)
        del blocks,U,V,F
        for i in test:
            t,A,B,Y,native=frames[i]
            U=A[:,s];V=B[:,s]
            V.data-=U.data*mu[s][V.indices]
            values[t][mode+'_'+arm]=image(baseline[i]+V@u)
            if arm=='robust':
                values[t][mode+'_gated']=image(baseline[i]+V@(u*reliability[s,None]))
    return dict(mode=mode,train=[raw[i] for i in train],test=[raw[i] for i in test],budget=budget,
        candidates=int((total>=.1).sum()),robust_weight=float(reliability[selectors['robust']].mean()),
        overlap={k:len(np.intersect1d(v,selectors['robust']))/budget for k,v in selectors.items()})
def main(tag,group):
    b,m,actor,cache,data=context(tag,group)
    frames=[]
    for rec,key,body,native,gt in data:
        cloud=project(cache,b,m,key,actor,rec['xyxy'])
        A,B,T,R=c.sparse(cloud,body)
        assert np.array_equal(A.indices,B.indices) and np.array_equal(A.indptr,B.indptr)
        B.indices=A.indices;B.indptr=A.indptr
        frames.append((key[0],A,B,gt.astype('f')-native,native))
    log('project',tag,group)
    dates=[r[0] for r in frames]
    values={t:{} for t in dates};stats=[]
    for mode in ('inter','block'):
        for train,test in folds(dates,mode):
            stats.append(select_fold(frames,train,test,mode,values,cache[2]*cache[3]))
            log('fitted',tag,group,mode,len(train))
    # The older compact scoring JSON includes a native column, unlike its npy.
    old=read(BASE/f'temporal_{group}_{tag}.json')
    assert old['order'][0]=='native'
    for t,v in values.items():
        oldim=np.load(p.OUT/f'temporal_{group}_{tag}_{t}.npy',mmap_mode='r')
        for mode in ('inter','block'):
            key=mode+'_dc'
            assert np.array_equal(oldim[old['order'][1:].index(key)],v[key])
    emit(tag,group,'refit',values,stats,[Path(__file__),H/'rank.py',BASE/'temporal.py'])
if __name__=='__main__':start(sys.argv[2]);main(sys.argv[1],sys.argv[3])
