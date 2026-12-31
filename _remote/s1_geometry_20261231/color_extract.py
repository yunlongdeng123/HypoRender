"""Stream only appearance fields needed for an independent render replay."""
import os,sys,gzip,shutil,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import refine_extract as r
from refine_extract import tr,np,N,sha
ROOT=N/'color'
if __name__=='__main__':
    assert min(shutil.disk_usage(p).free for p in ('/',N))>12e9
    ROOT.mkdir(exist_ok=True)
    path,h=r.checkpoint('G10')
    assert sha(path)==h
    stores={}
    with gzip.open(path,'rb') as f:
        def one():
            u=tr.Inert(f);u.stores=stores;return u.load()
        magic,ver,head,state,order=[one() for _ in range(5)]
        assert magic==0x1950a86a20f9469cfc6c and ver==1001 and state['step']==10000
        dyn=state['dynamic'];names={'base':dyn[2],'coeff':dyn[3]}
        refs={ref.key:(name,ref) for name,ref in names.items()}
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
            assert ref.offset==0 and math.prod(ref.shape)==n and kind=='<f4'
            arr=np.frombuffer(f.read(size),kind).reshape(ref.shape)
            assert tuple(x//arr.itemsize for x in arr.strides)==tuple(ref.strides) and np.isfinite(arr).all()
            p=ROOT/(name+'.bin')
            if not p.exists():arr.tofile(p)
            assert sha(p)==tr.hashlib.sha256(arr).hexdigest()
            paths[name]=dict(hash=sha(p),shape=list(arr.shape))
            if len(paths)==2:break
        assert len(paths)==2
        meta=dict(files=paths,degree=dyn[0],checkpoint=h)
        p=ROOT/'color.json'
        if p.exists():assert tr.read(p)==meta
        else:p.write_text(json.dumps(meta))
        print(meta)
