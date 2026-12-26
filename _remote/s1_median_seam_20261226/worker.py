"""The formal run never consumes an engineering checkpoint. Exit after saving trial images."""
from isolate import *
import fcntl,collections,time,datetime
def summary(trace,pr):
    cams=collections.Counter(v['camera_name'] for v in trace)
    return dict(n=len(trace),cameras=cams,views=len({v['observation_id'] for v in trace}),last=pr['step'],
                peak=max(v['memory_peak_mib'] for v in trace),seconds=pr['training_cuda_event_seconds'],
                loss_last=float(sum(v['loss'] for v in trace[-100:])/min(100,len(trace))),
                counters=pr['counters'],points=[trace[-1][x] for x in ('static_points','dynamic_points')])
def render(name,job,p,test):
    tag='preview' if test else 'holdout'
    out=job/tag
    if not (out/'manifest.json').exists():
        L.call(job/(tag+'.log'),[PY,'-Bu',A/'render.py',name,p,out,'smoke' if test else 'formal'])
    from source_transform import reset
    reset(name,tag)
    result=read(out/'manifest.json')
    assert result['checkpoint']==sha(p) and result['smoke']==test
    keys=set()
    for row in result['views']:
        i,c=row['raw'],row['camera']
        assert i%5==4 and c in CAMS
        keys.add((i,c))
        for tag,folder in [('output','pred')]:
            assert sha(out/folder/f'{i:03d}_{c}.png')==row[tag]['sha256']
    assert len(keys)==len(result['views'])==(18 if test else 117)
    return dict(views=len(keys),psnr=result['mean_valid_psnr'],sha256=sha(out/'manifest.json'),
        probe=[v for v in result['views'] if 'delete_a9' in v][0])
def trace(rows):
    data=[[v['step'],v['raw'],v['camera_name'],v['time_shift']] for v in rows]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()
def run(name):
    root,r=setup(name)
    seal=verify(name)
    with L.LOCK.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bind=dict(build=seal,**L.hardware())
        job=root/'job'
        job.mkdir(exist_ok=True)
        if (job/'identity.json').exists():assert read(job/'identity.json')==bind
        else:save(job/'identity.json',bind)
        sys.path.insert(0,str(B/'ops'))
        from run_front3 import equal_saved_state
        a,t,s=L.train(job,'test_R','R','smoke',2000)
        cut=a.parent/'complete_000600.pt'
        rp,again,rep=L.train(job,'replay','R','replay',611,cut)
        full=equal_saved_state(cut,rp.parent/'restore_probe_complete.pt')
        assert full['tensors']>0 and trace(again)==trace(t[600:611])
        import ctypes,gc
        gc.collect();ctypes.CDLL("libc.so.6").malloc_trim(0)
        drift=[abs(v['loss']-w['loss']) for v,w in zip(t[600:611],again)]
        assert len(drift)==11 and max(drift)<=.002,drift
        extra=max(0,601.-s['training_cuda_event_seconds'])
        sh,more,mr=L.train(job,'test_SH','SH','replay',2001,a,True,extra)
        assert more[-1]['shadow_active'] and mr['origin']['shared_updates']==2000
        cuda=s['training_cuda_event_seconds']+mr['training_cuda_event_seconds']
        assert cuda>=600 and len(set(v['camera_name'] for v in t))==3 and s['counters']['deletion_forwards']>0
        assert sum(v['stats'].get('median_depth',0)>0 for v in t)>25
        assert not any(v['camera_name']!=CAMS[2] and 'median_target' in v['stats'] for v in t)
        gate=dict(hardware=bind,full_restore=full,max_drift=max(drift),updates=len(t)+len(more)+11,cuda=cuda,
            replay_cuda=rep['training_cuda_event_seconds'],peak=max(x['memory_peak_mib'] for x in t+more+again),
            first=summary(t,s),transition=summary(more,mr),evaluation=render(name,job,sh,True))
        save(job/'passed.json',gate)
        print('PASS smoke',cuda,full,max(drift),flush=True)
        assert read(job/'passed.json')['hardware']==bind and verify(name)==seal
        first,tr,pr=L.train(job,'formal_R','R','warmup',2000)
        assert trace(tr)==trace(t) and not pr['counters']['smoke']
        p,nexts,final=L.train(job,'formal_SH','SH','formal',5000,first,True)
        assert final['origin']['sha256']==sha(first) and final['counters']['optimizer_updates']==5000 and not final['counters']['smoke']
        assert next(x['step'] for x in nexts if x['shadow_active'])==4000
        fulltrace=tr+nexts
        assert len(fulltrace)==5000 and len({x['observation_id'] for x in fulltrace})==480
        assert trace(fulltrace)==read(W/'s1_ablate_20261223/fov/job/complete.json')['draws']
        assert all(('road_added_pixels' in v['stats'])==(v['camera_name']!=CAMS[0]) for v in fulltrace)
        assert any(v['stats'].get('road_added_l1',0)>0 for v in fulltrace)
        evals=render(name,job,p,False)
        assert all(('median_target' in v['stats'])==(v['camera_name']==CAMS[2]) for v in fulltrace)
        assert sum(v['stats'].get('median_depth',0)>0 for v in fulltrace)>100
        assert read(root/'audit/complete.json')['checkpoint']==sha(p)
        receipt=dict(name=name,hardware=bind,smoke=gate,sha256=sha(p),checkpoint=str(p),
            first=summary(tr,pr),second=summary(nexts,final),draws=trace(fulltrace),evaluation=evals,
            training_updates=5000,formal_cuda=pr['training_cuda_event_seconds']+final['training_cuda_event_seconds'],
            finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save(job/'complete.json',receipt)
        print('PASS',name,receipt['sha256'],flush=True)
if __name__=='__main__':run(sys.argv[1])
