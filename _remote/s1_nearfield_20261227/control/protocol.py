"""Small reversible diagnostic. Reuse a restored model only after an exact replay of all fields."""
from capture import *
import capture as c
import hashlib
def gate(stage):
    proof=read(JOB/stage/'manifest.json')
    assert proof['restored_exact'] and proof['optimizer_updates']==0
    rows=[]
    for key,r in proof['files'].items():
        path=JOB/stage/key
        assert sha(path)==r['sha256']
        with np.load(path) as f:
            own=f['a11'];depth=f['z'];s=f['static'];alpha=f['alpha']
            assert np.isfinite(own).all()
            lost=int(((alpha[0]>.9)&(alpha[1]<.5)).sum())
            row=dict(key=key,loss=lost,vis=own.sum((1,2)).tolist())
            if key=='044_CAM_FRONT_LEFT.npz':
                with np.load(W/'s1_registration_20261227/ref/044_LF_a11_2.npz') as q:
                    x,y=np.floor(q['uv'][q['valid']]+.5).astype(int).T
                    mae=abs(depth[:,y,x]-q['z'][q['valid']]).mean(1)
                row.update(owner=own[:,y,x].mean(1).tolist(),static=s[:,y,x].mean(1).tolist(),mae=mae.tolist())
                print('CHECK_044',row,flush=True)
            rows.append(row)
    t=next(r for r in rows if 'owner' in r)
    ok=t['owner'][1]>t['owner'][0] and t['mae'][1]<t['mae'][0] and max(r['loss'] for r in rows)==0
    save(JOB/(stage+'_quick.json'),dict(ok=ok,rows=rows))
    print('SHORT_TEST',stage,ok,flush=True)
    return ok
def main():
    assert sha(JOB/'mask.npz')==read(HERE.parent/'records/trace.json')['mask']
    # Keep only the setup in memory, never the render outputs.
    original=c.init_gpu
    cache=[]
    def setup(work):
        if not cache:cache.append(original(work))
        return cache[0]
    c.init_gpu=setup
    def take(stage):
        path=JOB/stage
        if not (path/'manifest.json').is_file():run(stage,JOB/'mask.npz',path)
        r=read(path/'manifest.json')
        assert r['restored_exact'] and r['source']==sha(c.__file__) and r['mask_sha256']==sha(JOB/'mask.npz')
        assert all(r['files'][k]['restored_replay_exact'] for k in r['files'])
    take('probe')
    take('road')
    if gate('probe'):
        take('clip')
        gate('clip')
    print('SAFE_END')
if __name__=='__main__':main()
