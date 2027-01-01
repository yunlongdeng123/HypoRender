"""Trace the frozen sensor-only edit protocol immediately before its RGB gate."""
import sys,os,inspect,json,hashlib,time,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
G=H.parent/'s1_geometry_20261231'
sys.path.insert(0,str(G))
import editgeo_support as m
from editgeo_support import s,e,np
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert e.sha(m.SRC)=='c35c78310133d157748821f1fa69c5541f9e632a022edc4385c30624f6e7705c'
assert e.sha(m.MASK/'manifest.json')=='194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee'
D=m.OUT.parent/'joint01'
def space():
    n=min(shutil.disk_usage(x).free for x in ('/',D,H))
    assert n>10**10
    return n
def main():
    start=time.monotonic()
    print('begin',space(),flush=True)
    data=s.load_setup()
    get=m.donors(data)
    ref=e.read(m.MASK/'manifest.json')
    index={s.viewkey(r):r for r in ref['rows']}
    assert len(index)==83
    findings=[];seen=[]
    # Preserve native selection and arithmetic. The tap only counts the two
    # disjoint subsets of the same depth-qualified rays, before the color gate.
    def observe(ok,spread):
        seen.append((int(ok.sum()),int((ok&(spread>32)).sum())))
    source=inspect.getsource(m.witnesses)
    key='    ok&=(hi-lo).max(1)<=32'
    assert source.count(key)==1
    scope=dict(vars(m),observe=observe)
    exec(compile(source.replace(key,'    observe(ok,(hi-lo).max(1))\n'+key),str(m.SRC),'exec'),scope)
    m.witnesses=scope['witnesses']
    for req in data['plan']['requests']:
        for v in req['keys']:
            k=req['actor'],v['raw'],v['camera']
            if k not in index:continue
            expected=index[k];seen.clear()
            row,a=m.plan(data,get,req,v)
            assert s.viewkey(row)==k and row['samples']==expected['samples']
            f=m.MASK/expected['file']
            assert e.sha(f)==expected['sha256']
            with np.load(f) as frozen:
                assert all(np.array_equal(frozen[q],a[q]) for q in ('core','reveal','ref_z','ref_rgb'))
            n,reject=seen[0] if seen else (0,0)
            assert len(seen)<=1 and n-reject==len(a['reveal'])
            findings.append(dict(actor=k[0],raw=k[1],camera=k[2],core=len(a['core']),depth=n,color=n-reject,discordant=reject))
        print(req['actor'],len(findings),round(time.monotonic()-start,2),space(),flush=True)
    assert len(findings)==83
    summary={k:sum(x[k] for x in findings) for k in ('core','depth','color','discordant')}
    assert summary['color']==ref['samples']['reveal']['pixels']
    print('PASS',summary,flush=True)
    doc=dict(source=e.sha(m.SRC),support=e.sha(m.MASK/'manifest.json'),code=e.sha(Path(__file__)),
             rows=findings,totals=summary)
    (D/'hidden.json').write_text(json.dumps(doc,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
