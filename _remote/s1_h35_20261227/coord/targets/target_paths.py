"""Shared paths for CPU-only generation in isolated coordinate version."""
import os,sys,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
B9=HERE.parents[1]
OLDER=B9.parent
W=Path('/root/autodl-tmp/_wsjob')
D=W/'s1_surface_20261226/D/runtime'
COORD=W/B9.name/'coord'
S=COORD/'scene'
O=COORD/'targets'
TRAIN=[i for i in range(199) if i%5!=4]
OFF='22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627'
VIEWS='e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(4<<20),b''):h.update(v)
    return h.hexdigest()
def check(p,h):
    assert sha(p)==h,p
    return p
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    data=(json.dumps(x,indent=1,allow_nan=False)+'\n').encode()
    if p.exists():
        assert p.read_bytes()==data,p
        return
    temp=p.with_name(p.name+'.tmp'+str(os.getpid()))
    with temp.open('xb') as f:f.write(data)
    os.replace(temp,p)
def cpu():
    sys.dont_write_bytecode=True
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    assert len(os.sched_getaffinity(0))==1
def offsets():
    import numpy as np
    d=read(check(S/'offsets.json',OFF))
    assert d['reference_raw']==30 and d['train_raw']==TRAIN
    source=read(check(B9/'clone/space.json',d['source']))
    compare=-np.interp(np.arange(199),TRAIN,[source['offset_m'][str(i)] for i in TRAIN])
    dz=np.array(d['dz_m'])
    np.testing.assert_allclose(dz,compare,atol=1.e-10,rtol=0.)
    assert abs(dz[30])<1.e-10
    return dz

