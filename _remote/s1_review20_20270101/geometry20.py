"""Re-measure the frozen hard views after scaling. No interventions or updates."""
import sys,os,shutil,math,gzip
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parent/'s1_surface_20261231'
sys.path.insert(0,str(B))
import project as v
from project import p,N,read,sha,seal,np,torch,rp,c,binary_erosion
from refine_extract import tr
def free():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and min(shutil.disk_usage(f).free for f in ('/',N))>10**10

def load(step,h):
    path=N/f'fit1/{step}/complete_{step:06d}.pt'
    assert sha(path)==h==read(path.with_suffix('.pt.json'))['sha256']
    stores={};out={}
    with gzip.open(path,'rb') as fi:
        def unpack():
            u=tr.Inert(fi);u.stores=stores;return u.load()
        magic,version,head,state,order=[unpack() for _ in range(5)]
        assert magic==0x1950a86a20f9469cfc6c and version==1001 and head['little_endian']
        assert state['step']==step==state['counters']['optimizer_updates'] and state['method']=='SH'
        assert state['protocol_sha256']==sha(N/'runtime/protocol.json')
        dyn=state['dynamic']
        assert dyn[0]==3
        fields={k:dyn[j] for j,k in [(1,'xyz'),(2,'base'),(3,'coeff'),(4,'log_sigma'),(5,'rotation'),(6,'logit'),(-1,'owner')]}
        for k in ('base_positions','base_quaternions','residual'):fields[k]=state['bank'][k]
        refs={v.key:(key,v) for key,v in fields.items()}
        for k in order:
            kind,n=stores[k]
            assert int.from_bytes(fi.read(8),'little')==n
            size=n*np.dtype(kind).itemsize
            if k not in refs:
                while size:
                    length=min(size,1<<20)
                    assert len(fi.read(length))==length
                    size-=length
                continue
            key,t=refs[k]
            assert t.offset==0 and math.prod(t.shape)==n and size<220e6
            val=np.frombuffer(fi.read(size),kind).reshape(t.shape)
            assert tuple(x//val.itemsize for x in val.strides)==tuple(t.strides) and np.isfinite(val).all()
            out[key]=val
            if len(out)==len(fields):break
    assert len(out)==len(fields)
    out['lineage']=np.arange(len(out['owner']))
    return out

def model(pack,idx):
    take=pack['owner']==idx
    sh=torch.tensor(np.concatenate([pack[k][take] for k in ('base','coeff')],1)).transpose(1,2)
    cache=(*rp.prepare(pack,idx),sh,pack['log_sigma'][take].argmax(1))
    b,m,_=c.test.load()
    with torch.no_grad():
        for k in ('base_positions','base_quaternions','residual'):getattr(b.bank,k).copy_(torch.tensor(pack[k]))
    b.bank.enabled_residual=True
    return b,m,idx,cache

def main():
    free()
    assert __debug__ and sys.argv[1:] in ([],['--verify'])
    os.sched_setaffinity(0,{p.cores[-1]})
    v.all_weights()
    receipt=read(N/'review20/done.json');new=receipt['checkpoint']
    assert receipt['hardware']['parent']==p.CHECK and receipt['step']==20000
    packs={'G10':load(10000,p.CHECK),'F20':load(20000,new)}
    scene=p.photo.check_inputs()
    man=read(N/'F20/manifest.json')
    assert man['checkpoint']==new and receipt['manifest']==sha(N/'F20/manifest.json')
    rows=[]
    keys=['neff','peak','major_px','minor_px','short_cm','depth_cm','within_cm','layer_cm']
    for tag in ['a10','a1','a19','a23']:
        idx=1+int(tag[1:])
        models={k:model(x,idx) for k,x in packs.items()}
        a=v.omni_prepare(tag)
        for r in read(B/f'z_left_only_{tag}.json')['rows']:
            free()
            raw=r['raw'];key=raw,'CAM_FRONT_LEFT'
            (rec,cut,body,core),=[z for z in p.photo.regions(scene,key) if z[0]['actor']==tag]
            camera,K=v.calibration(key,rec['xyxy'])
            good=binary_erosion(body,structure=np.ones((9,9),bool))[body]
            fields={}
            for k in ('Omni40','G10','F20'):
                cloud,L=v.omni(a,key,camera,K) if k=='Omni40' else v.ours(*models[k],key,rec['xyxy'])
                f,m,rgb,_,_=v.evaluate(cloud,L,K,body)
                if k=='F20':
                    name=p.e.filename(key)
                    native=p.e.image(N/'F20'/name,man['files'][name]['native'])[cut][body]
                    before=good.copy()
                    assert int(before.sum())==r['n']
                    for u in ('G10','Omni40'):
                        for j in keys:assert abs(float(np.median(fields[u][j][before]))-r[u][j])<1e-4
                fields[k]=f
                good&=m>.98
            assert good.any()
            entry=dict(actor=tag,raw=raw,n=int(good.sum()),mae=float(np.abs(native[good]-np.clip(rgb[good]*255,0,255)).mean()))
            for k,f in fields.items():entry[k]={j:float(np.median(f[j][good])) for j in keys}
            rows.append(entry)
            if len(rows)%5==0:print(tag,raw,entry['n'],entry['mae'],flush=True)
    assert len(rows)==75
    def avg(rr):
        return {k:{j:float(np.mean([r[k][j] for r in rr])) for j in keys} for k in fields}
    count=sum(r['n'] for r in rows)
    doc=dict(views=len(rows),pixels=count,mae=math.fsum(r['mae']*r['n'] for r in rows)/count,rows=rows,avg=avg(rows),
        checkpoint=new,project=sha(B/'project.py'),source=sha(Path(__file__)),optics=sha(B/'optics.py'))
    doc['vehicles']={a:avg([r for r in rows if r['actor']==a]) for a in sorted({r['actor'] for r in rows})}
    f=H/'geometry20.json'
    if '--verify' in sys.argv:assert f.exists()
    seal(f,doc)
    print(count,doc['avg'],doc['mae'])
if __name__=='__main__':main()
