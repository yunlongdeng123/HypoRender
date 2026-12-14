"""10 Hz CPU sequences. Only reuse decoded outputs at an identical world query."""
from capture import *
from cpu_backend import Backend

def run(k):
    cv2.setNumThreads(1)
    p=read(ROOT/'plan.json')
    world=World(p['source'])
    path=ROOT/'cpu'/CAMS[k]
    dest=ROOT/'motion'/CAMS[k]
    dest.mkdir(exist_ok=True,parents=True)
    b=Backend(k)
    binding={n:sha(ROOT/n) for n in ('scene.py','plan.json','cpu_backend.py','capture.py','motion.py')}
    if (dest/'binding.json').exists():assert read(dest/'binding.json')==binding
    save(dest/'binding.json',binding)
    start=time.monotonic()
    idx={r['key']:r for r in p['records']}
    records=[]
    # Retain the start, acceleration and first stop in the front view.
    for case,last in [('E4',80 if k==1 else 48),('E5',48)]:
        for t in range(30,last+1):
            key=case+'_%03d'%t
            q=world.compile(**idx[key]['request'])
            assert q['timestamp']==t/10
            target=dest/(key+'.npz')
            marker=target.with_suffix('.json')
            if marker.exists() and target.exists() and read(marker)['sha']==sha(target):
                records.append(read(marker))
                continue
            if (path/(key+'.npz')).exists():
                data=dict(np.load(path/(key+'.npz')))
                if t==36:
                    replay=query(b,q)
                    assert all(np.array_equal(x,replay[n]) for n,x in data.items())
                kind='probe'
            else:
                data=query(b,q)
                kind='new'
            with target.with_suffix('.part').open('wb') as f:np.savez(f,**data)
            target.with_suffix('.part').replace(target)
            meta=dict(key=key,sha=sha(target),source=kind,cold_replayed=bool(t==36))
            records.append(meta)
            save(marker,meta)
            if t%6==0:print(CAMS[k],key,round(time.monotonic()-start,1),flush=True)
    save(dest/'done.json',dict(rows=records,binding=binding,seconds=time.monotonic()-start))
if __name__=='__main__':run(int(sys.argv[1]))
