"""CPU-only control suite for the sealed 10K vehicle data."""
from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent
BASE=H.parent/'s1_mechanism_20261231'
sys.path[:0]=[str(H),str(BASE)]
import probe as p
from probe import np,c,sp,space,log,sha,read,save,project,context,image,N,cores,CHECK,K
from scipy.sparse import csr_matrix
OUT=N/'probe_v2'
def start(core):
    os.sched_setaffinity(0,{cores[int(core)%len(cores)]})
    space()
    assert sha(N/'cohort/keys.json')==K
    assert read(N/'STOP_AT_10000.json')['checkpoint']==CHECK and (N/'PAUSE_AFTER_STAGE').exists()
    OUT.mkdir(exist_ok=True)
def emit(tag,group,kind,values,stats,files):
    names=sorted(next(iter(values.values())))
    rows=[]
    for raw,v in sorted(values.items()):
        assert sorted(v)==names
        f=OUT/f'{kind}_{group}_{tag}_{raw}.npy'
        imgs=np.stack([v[k] for k in names])
        assert imgs.dtype==np.uint8
        if f.exists():assert np.array_equal(np.load(f,allow_pickle=False),imgs)
        else:np.save(f,imgs)
        rows.append(dict(raw=raw,file=f.name,hash=sha(f)))
    src=[H/'common_probe.py',BASE/'probe.py',p.G/'color_split.py',p.G/'spatial_split.py',p.G/'color_weights.cpp']+files
    doc=dict(actor=tag,group=group,kind=kind,keys=K,checkpoint=CHECK,
        source={str(f.relative_to(H.parent)):sha(f) for f in src},order=names,rows=rows,stats=stats)
    save(OUT/f'{kind}_{group}_{tag}.json',doc)
    log(tag,kind,group,'complete',len(rows),len(names))
def fit(frames,parity,theta,steps,values):
    # All arms share the previous CPU solver and per-column ridge.
    train=[f for f in frames if f[0]%2==parity]
    test=[f for f in frames if f[0]%2!=parity]
    mass=sum(np.asarray(A.sum(0)).T for _,A,_,_ in train)
    coef=.45/(1+mass)
    if theta is None:theta=np.zeros((len(mass),3),'f')
    theta=theta.copy()
    for k in range(1,max(steps)+1):
        g=np.zeros_like(theta)
        for _,A,y,_ in train:g+=A.T@(y-A@theta)
        theta+=coef*(g-theta)
        np.clip(theta,-63.75,63.75,out=theta)
        if k in steps:
            for t,A,_,x in test:values[t][steps[k]]=image(x+A@theta)
    return theta
