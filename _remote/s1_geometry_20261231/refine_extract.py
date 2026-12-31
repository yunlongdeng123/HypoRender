"""Stream only tensors needed for a read-only dynamic Gaussian audit. No optimizer restore."""
import os,sys,math,hashlib,resource,shutil,gzip,json
from pathlib import Path
if not __debug__ or os.getenv('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('assertions and CPU only')
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'s1_robust_20261230')]
import trajectory as tr
from trajectory import np,read,sha,W
N=W/HERE.name;D=N/'refine'
ROOTS=dict(S10=W/'s1_scan_20261230',G10=N)
def budget():
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    free=min(shutil.disk_usage(p).free for p in ('/',D))
    assert peak<3_000_000_000 and free>10_000_000_000
    return dict(peak=peak,free=free)
def put(p,b):
    assert p.resolve()==p and D in p.parents
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def save(p,d):put(p,(json.dumps(d,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode())
def checkpoint(key):
    r=ROOTS[key]
    gold=read(r/'STOP_AT_10000.json')
    path=Path(gold['fit'])/'10000/complete_010000.pt'
    assert path.parent.parent==r/'fit1' and gold['step']==10000
    h=gold['checkpoint']
    assert h==read(r/'F10/manifest.json')['checkpoint']==read(path.with_suffix('.pt.json'))['sha256']
    return path,h
def extract(key):
    path,h=checkpoint(key)
    assert sha(path)==h
    stores={}
    with gzip.open(path,'rb') as f:
        def one():
            u=tr.Inert(f);u.stores=stores;return u.load()
        magic,version,head,state,order=[one() for _ in range(5)]
        assert magic==0x1950a86a20f9469cfc6c and version==1001 and head['little_endian']
        assert state['step']==10000==state['counters']['optimizer_updates'] and state['method']=='SH'
        assert state['protocol_sha256']==sha(ROOTS[key]/'runtime/protocol.json')
        dyn=state['dynamic'];local=state['local']['dynamic'];uid=state['unique_rows']['dynamic']
        names={k:dyn[i] for i,k in [(1,'xyz'),(4,'log_sigma'),(5,'rotation'),(6,'logit'),(10,'max_radii'),(11,'grad'),(13,'denom'),(-1,'owner')]}
        names.update(uid=uid['uid'],lineage=dyn[14]['sgcm_lineage_v1']['lineage_ids'],
                     confidence=local['confidence'],birth=local['birth'],error=local['error'])
        names.update(state['bank'])
        refs={v.key:(k,v) for k,v in names.items()}
        assert len(refs)==len(names)
        paths={}
        for k in order:
            kind,n=stores[k]
            assert int.from_bytes(f.read(8),'little')==n
            size=n*np.dtype(kind).itemsize
            if k not in refs:
                while size:
                    w=min(size,2**20)
                    assert len(f.read(w))==w
                    size-=w
                continue
            name,ref=refs[k]
            assert ref.offset==0 and size<32e6 and math.prod(ref.shape)==n
            buf=f.read(size)
            assert len(buf)==size
            a=np.frombuffer(buf,kind).reshape(ref.shape)
            assert tuple(x//a.itemsize for x in a.strides)==tuple(ref.strides)
            assert np.isfinite(a).all()
            p=D/f'{key}_{name}.bin'
            put(p,buf);paths[name]=dict(hash=sha(p),shape=list(a.shape),dtype=kind)
            if len(paths)==len(refs):break
        assert len(paths)==len(names)
    save(D/f'{key}.json',dict(files=paths,checkpoint=h,next_uid=uid['next_uid'],rejected=local['rejected_births'],script=sha(Path(__file__))))
def load(key):
    p,h=checkpoint(key)
    meta=read(D/f'{key}.json')
    assert h==meta['checkpoint'] and meta['script']==sha(Path(__file__))
    a={}
    for name,desc in meta['files'].items():
        file=D/f'{key}_{name}.bin'
        assert sha(file)==desc['hash']
        a[name]=np.memmap(file,mode='r',dtype=desc['dtype'],shape=tuple(desc['shape']))
    return a,meta
if __name__=='__main__':
    print('begin',budget())
    for k in ROOTS:
        extract(k);a,m=load(k)
        print(k,m['next_uid'],m['rejected'],[(name,x.shape,x.min(),x.max()) for name,x in a.items()],budget())
