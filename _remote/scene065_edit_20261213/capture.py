"""Cache only scene-query outputs on the remote host, independently restartable by view."""
import sys, resource, time, gc
import cv2
from scene import *

def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def query(backend,q):
    result=backend.render(q['delta'],q['motions'],q['removed'])
    for key in ('depth','owner','alpha','rgb'):
        arr=result[key]
        assert arr.shape==((320,480,3) if key=='rgb' else (320,480)) and np.isfinite(arr).all(),key
    assert result['rgb'].dtype==result['owner'].dtype==np.uint8
    assert not np.isin(result['owner'],list(q['removed'])).any()
    return result

def capture(k):
    from cpu_backend import Backend,SOURCE
    cv2.setNumThreads(1)
    started=time.monotonic()
    plan=read(ROOT/'plan.json')
    world=World(plan['source'])
    dest=ROOT/'cpu'/CAMS[k]
    dest.mkdir(exist_ok=True,parents=True)
    binding={n:sha(ROOT/n) for n in ['scene.py','cpu_backend.py','capture.py','plan.json']}
    if (dest/'binding.json').exists():assert binding==read(dest/'binding.json')
    else:save(dest/'binding.json',binding)
    b=Backend(k)
    reference=cv2.imread(str(SOURCE))[:,480*k:480*(k+1),::-1]
    rows=[]
    probes=[r for r in plan['records'] if r['probe']]
    for r in probes:
        key=r['key']
        path=dest/(key+'.npz')
        meta=path.with_suffix('.json')
        if key!='base' and meta.is_file() and path.is_file() and read(meta)['sha']==sha(path):
            rows.append(read(meta))
            continue
        q=world.compile(**r['request'])
        result=query(b,q)
        if key=='base':
            ref=result
            shadow=b.last_shadow.copy()
            d=np.abs(reference.astype(float)-ref['rgb'])
            cal=dict(mae=float(d.mean()),p999=float(np.percentile(d,99.9)),maximum=int(d.max()))
            assert cal['mae']<.01 and cal['p999']<=1,cal
        temp=path.with_suffix('.part')
        with temp.open('wb') as handle:np.savez(handle,**result)
        temp.replace(path)
        row=dict(key=key,camera=CAMS[k],sha=sha(path),hashes={n:fingerprint(v) for n,v in result.items()},
                 owner_pixels={name:int((result['owner']==NAMES[name]).sum()) for name in P0},
                 max_shadow_delta=float(abs(b.last_shadow-shadow).max()),
                 changed=int((result['rgb']!=ref['rgb']).any(axis=2).sum()),shadow_sha=fingerprint(b.last_shadow))
        save(meta,row)
        rows.append(row)
        print(CAMS[k],key,row['owner_pixels'],row['changed'],round(time.monotonic()-started,1),flush=True)
    restored=query(b,world.compile(0))
    assert all(np.array_equal(ref[n],v) for n,v in restored.items()) and np.array_equal(shadow,b.last_shadow)
    save(dest/'done.json',dict(binding=binding,rows=rows,restored=True,calibration=cal,K=b.K.tolist(),T=b.T.tolist(),
            seconds=time.monotonic()-started,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    capture(int(sys.argv[1]))
