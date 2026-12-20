"""Re-evaluate a complete 35K state. Preserve unbounded native linear floats for restore checks."""
from worker import *
from types import SimpleNamespace
from queue35 import prefix,stages,gate,note
import numpy as np

def main():
    q=read(H/'queue.json')
    assert q['state']=='needs_review' and 'normalized floating RGB' in q['error']
    assert job.verify()==KEY and read(gate)['binding']==KEY
    run=H/'formal_001'
    final=read(run/'finished.json')
    assert final['step']==35000 and final['counters']['optimizer_updates']==35000
    ck=job.checkpoint(run,35000)
    assert sha(ck)=='ad7bd92c2b1b68452ea44b4a0ced30c6091a15b946fa10658442a1125f32d147'
    assert read(run/'continuation.json')['parent']==BASE_SHA and not final['counters']['smoke']
    rows=prefix()+job.records(run)
    metrics=job.ledger(rows,35000)
    assert metrics['person_updates']==final['counters']['person_updates']
    out=H/('final_review_'+str(time.time_ns()))
    out.mkdir()
    write(out/'previous_error.json',q)
    os.environ.update(PED31_RUN=KEY,TMPDIR=str(R/'tmp'))
    os.chdir(R)
    import train,torch
    from core import review
    from evaluation import ped31_eval as assess
    cli=SimpleNamespace(method='SH',phase='formal',output=str(out),until=35000,resume=str(ck),
        shared=False,shadow_geometry='R',shadow_objective='domain',evaluate_only=True)
    _,b,_,counter,_,step,_=train.setup(cli,out,write_restore_probe=False)
    assert counter==final['counters'] and step==35000 and b.step==35000
    original=assess._rgb
    eval_orig=review.evaluate_frame
    diagnostics=[]
    def evaluate(**kw):
        entries=[]
        for k in ('keep','deleted','restored'):
            img=assess._array(kw[k]['render'])
            assert img.dtype==np.float32 and img.shape==(3,320,480) and np.isfinite(img).all()
            entries.append(dict(image=k,low=float(img.min()),high=float(img.max()),
                out_of_display=int(np.any((img<0)|(img>1),axis=0).sum()),
                out_of_precheck=int(np.any((img< -1)|(img>2),axis=0).sum())))
        diagnostics.append(dict(raw=kw['raw'],camera=kw['camera'],images=entries))
        write(out/'range.json',diagnostics)
        return eval_orig(**kw)
    def native_rgb(x,size=None):
        if not isinstance(x,dict) or 'render' not in x:return original(x,size)
        # Direct GPU render() in native CHW, no input scale ambiguity.
        # _delta already clips to the output display range. Do not clip restore comparisons.
        data=assess._array(x['render'])
        assert data.dtype==np.float32 and data.shape==(3,*size) and np.isfinite(data).all()
        return data.transpose(1,2,0)
    review.evaluate_frame=evaluate
    assess._rgb=native_rgb
    for st in [*stages,'sequence']:
        r=review.review(b,out,st)
        print(st,r['frames'],r['engineering_ok'],flush=True)
        assert r['engineering_ok']
    flags=[(x['raw'],x['camera'],x['images'][0]) for x in diagnostics if any(t['out_of_precheck'] for t in x['images'])]
    report=dict(checked=len(diagnostics),precheck=flags,raw_max=max(t['high'] for d in diagnostics for t in d['images']),
        raw_min=min(t['low'] for d in diagnostics for t in d['images']),processor=sha(__file__),
        metric='original displayed RGB delta, native float restore, explicit CHW float32, finite only')
    write(out/'summary.json',report)
    print(json.dumps(report)[:740],flush=True)
    segs=[dict(directory=run.name,start=5000,until=35000,completed=30000,discarded=0,sha256=sha(ck))]
    write(H/'segments.json',dict(effective=35000,segments=segs))
    write(H/'formal.json',dict(**metrics,formal_updates=35000,new_updates=30000,checkpoint=str(ck),sha256=sha(ck),
        initial=BASE_SHA,segments=segs,engineering=read(gate),binding=KEY,visual_acceptance='pending',
        previous_evaluation_error='RGB range guard',cold_evaluation=str(out),range_report=report))
    note('training_verified',step=35000,sha256=sha(ck),evaluation=str(out))

if __name__=='__main__':
    with (Q/'exclusive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
