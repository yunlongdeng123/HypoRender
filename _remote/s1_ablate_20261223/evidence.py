"""Validate sealed runs, paired samples, stopped instances, and cloud copies. No checkpoint exports."""
from isolate import *
from finish import check_mount
from datetime import datetime
from collections import Counter
import ast
import time

def gather():
    assert __debug__ and not Path('/dev/nvidia0').exists()
    rec=A/'records'
    rec.mkdir(exist_ok=True)
    def emit(p,name):
        assert p.is_file() and p.suffix=='.json' and p.stat().st_size<100000
        target=rec/(name+'.json')
        if not target.exists():shutil.copyfile(p,target)
        assert sha(target)==sha(p)
        return read(target)
    def samples(folder):
        return [json.loads(s) for stage in ('formal_R','formal_SH')
            for s in (folder/'job'/stage/'steps.jsonl').read_text().splitlines()]
    proof=emit(O/'gpu/paired/proof.json','legacy')
    assert proof['gt_canvas_exact']==117 and proof['psnr_max_abs']==0
    emit(D/'operators.json','operators')
    emit(D/'prior/depth_audit.json','depth_audit')
    review=emit(D/'review/review.json','review')
    assert review['source']==sha(A/'review.py')
    assert len(review['samples'])==4
    for q in review['samples']:
        assert q['sha256']==sha(D/'review'/q['file'])
    names=['fov','camera','clock','prior']
    totals=Counter()
    arms={}
    base=None
    for name in names:
        root,r=setup(name)
        assert int((root/'worker.exit').read_text())==int((root/'finish.exit').read_text())==0
        res=emit(root/'result.json',name+'-result')
        pret=emit(root/'preflight.json',name+'-preflight')
        seal=verify(name)
        build=emit(root/'build.json',name+'-build')
        assert build['old5k_sha']==proof['old_weights']
        run=res['run']
        assert seal==pret['build']==run['hardware']['build']
        assert run['training_updates']==5000 and run['evaluation']['views']==117
        assert run['smoke']['updates']==2012 and run['smoke']['cuda']>=600
        assert run['smoke']['evaluation']['views']==18
        assert res['release']['active']==[]
        assert all(run['evaluation']['probe'][x]>0 for x in ['delete_a9'])
        assert run['evaluation']['probe']['composition_mae']<1.e-5
        if name!='fov':emit(root/'intervention.json',name+'-intervention')
        for k,h in res['scores'].items():
            q=emit(root/('score_'+k)/'summary.json',name+'-'+k)
            assert sha(rec/(name+'-'+k+'.json'))==h and q['views']==117 and q['times']==39
        stop=read(rec/(name+'-stop.json'))
        assert stop['State']=='Stopped' and stop['Boot']==res['release']['boot']==run['hardware']['boot']
        assert stop['Gate']=='OK '+stop['Boot']+' '+run['sha256']
        latency=datetime.fromisoformat(stop['StoppedUTC'].split('.')[0]+'+00:00').timestamp()-datetime.fromisoformat(run['finished_utc']).timestamp()
        assert 0<latency<600
        assert res['cpu_boot']!=res['release']['boot']
        dest=check_mount()/D.name/name/run['sha256']
        assert dest==Path(res['archive']['dir'])
        for k,h in res['archive']['files'].items():
            assert (dest/k).stat().st_size==h['bytes']==(root/k).stat().st_size
            assert sha(dest/k)==sha(root/k)==h['sha256']
            totals.update(files=1,archive_bytes=h['bytes'])
        assert sha(Path(run['checkpoint']))==run['sha256']
        stages=samples(root)
        assert [x['step'] for x in stages]==list(range(1,5001))
        assert len({row['observation_id'] for row in stages})==480
        assert all(x['raw']%5!=4 and math.isfinite(x['loss']) for x in stages)
        trace=[(x['step'],x['raw'],x['camera_name'],x['time_shift']) for x in stages]
        if base is None:base=trace
        assert trace==base
        assert run['draws']==hashlib.sha256(json.dumps(trace).encode()).hexdigest()
        transforms=[read(x) for x in (root/'loader').glob('*.json')]
        assert len(transforms)==7 and all(x['float32_equal'] and x['max_abs']<1.e-9 for x in transforms)
        arms[name]=dict(max_loader_transform_delta=max(x['max_abs'] for x in transforms),boot=stop['Boot'],stopped_utc=stop['StoppedUTC'],stop_latency_s_approx=round(latency,2),
            draws=run['draws'],peak=max(x['memory_peak_mib'] for x in stages),observations=480,held_out_observations_in_training=0,
            static_points=[x['static_points'] for x in stages if x['step'] in (1000,2000,3000,4000,5000)],
            samples=dict(Counter(x['camera_name'] for x in stages)),config=build['changed_config'],source=build['changed_source'])
        totals.update(formal=run['training_updates'],engineering=run['smoke']['updates'])
        print(name,'valid',run['sha256'][:10],arms[name]['stop_latency_s_approx'],flush=True)
    assert len({r['boot'] for r in arms.values()})==4
    assert totals['formal']==20000 and totals['engineering']==8048
    save(rec/'validation.json',dict(arms=arms,totals=totals,scripts={p.name:sha(p) for p in sorted(A.glob('*.py'))}))
    print(totals,flush=True)
if __name__=='__main__':gather()
