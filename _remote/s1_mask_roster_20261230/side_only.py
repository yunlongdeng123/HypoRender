"""Conservative ablation. Freeze the original front. Apply temporal support on sides only.
For positive side pixels allow reassignment only on repeated votes. Preserve all other
trusted pixels. Ignore competing hypotheses. Never reassign a supervised static pixel.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate import *
def mask(a,k):
    train=a['rectified']
    if k==0:return train.copy()
    z=train.copy()
    z[a['conflict']&(z!=0)]=255
    sure=a['anchored']&np.isin(a['fusion'],ACT)&(z!=0)
    z[sure]=a['fusion'][sure]
    assert np.array_equal(z==0,train==0)
    return z
def run_side():
    base=M/'fusion'
    f=base/'manifest.json'
    files=read(f)['files']; hashes={}
    d=M/'sides';d.mkdir(exist_ok=True)
    cases=['sides','sides_core','train_core_aligned']
    states={s:new() for s in cases}
    changes={name:Counter() for name in CAMS}
    for i in range(199):
        active={s:[] for s in cases}
        for k,cam in enumerate(CAMS):
            file=f'{i:03}_{cam}.npz'
            p=base/file
            assert sha(p)==files[file]
            with np.load(p,allow_pickle=False) as h:a=dict(h.items())
            t=a['rectified'];z=mask(a,k)
            changed=z!=t
            tc=tl.positive_core(t)
            if not k:assert not changed.any()
            changes[cam].update(total=int(changed.sum()),new=int((changed&(t==255)).sum()),
              ignored=int((changed&(z==255)).sum()),swapped=int((changed&(z!=255)&(t!=255)).sum()),
              core_swapped=int((changed&(tc!=0)&(z!=255)).sum()))
            dest=d/file
            if not dest.exists():
                with dest.with_suffix('.part').open('xb') as stream:np.savez_compressed(stream,sides=z)
                dest.with_suffix('.part').replace(dest)
            with np.load(dest,allow_pickle=False) as h:assert np.array_equal(z,h['sides'])
            hashes[file]=sha(dest)
            with np.load(path(i,k),allow_pickle=False) as h:
                lidar={key:h[key] for key in h.files if key.startswith('ev_')}
            for name,v in zip(cases,[z,tl.positive_core(z),tc]):
                active[name].append(ingest(states[name],name,i,k,v,lidar,'ev'))
        for name in cases:paired(states[name],active[name])
    summary={name:summarize(r) for name,r in states.items()}
    save(d/'manifest.json',dict(status='CPU_CANDIDATE_ONLY',source=sha(Path(__file__)),parent=sha(f),views=597,files=hashes))
    print(changes,flush=True)
    for name in cases:
        print(name,*[sum(x[q] for x in summary[name]['all'].values()) for q in ('hit','fp','n')],flush=True)
        save(M/'quality'/(name+'_views.json'),states[name]['views'])
    check=tl.check_candidate(d,key='sides')
    print(check['strict']['total'],check['grouped']['total'],flush=True)
    src=dict(manifest=sha(d/'manifest.json'),source=sha(Path(__file__)),changes=changes,summary=summary,anchors=check)
    save(M/'quality/sides.json',src)
if __name__=='__main__':run_side()
