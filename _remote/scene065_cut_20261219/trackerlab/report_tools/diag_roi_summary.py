"""Summarize completed ROI controls. Pure CPU, standard library only.

$J/uniad/venv/bin/python -B $J/tmp/diag_roi_summary.py --selftest
$J/uniad/venv/bin/python -B $J/tmp/diag_roi_summary.py roi1
"""
from pathlib import Path
import hashlib,json,math,statistics,sys

SELF=Path(__file__).resolve()
J=SELF.parents[1]
D=J/'trackerlab/diag'
ROOT=SELF.parent/'roi_control'
MODELS=('sd','vad','uniad')
NAMES=('actual','detail','sham','local0','local1','local2')
TIMES=(60,70,75,85)
assert __debug__ and SELF.parent==J/'tmp'

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def avg(x):
    return round(statistics.mean(x),7)

def dose(prep):
    rows=prep['rows']
    assert [(r['raw'],r['name']) for r in rows]==[(i,k) for i in TIMES for k in NAMES]
    rms={}; roi={}; errors=[]; local=[]
    for r in rows:
        i=r['raw']; k=r['name']
        m=rms.setdefault(i,{})
        m[k]=r['rms']['resized']['inside']
        assert roi.setdefault(i,r['roi_half_open'])==r['roi_half_open']
        if k.startswith('local'):
            target=next(q for q in rows if q['raw']==i and q['name']=='detail')
            for scale in ('source','resized'):
                for zone in ('inside','outside','full'):
                    err=r['rms'][scale][zone]/target['rms'][scale][zone]-1
                    assert err==r['relative_rms_error'][scale][zone]
                    errors.append(abs(err))
            local.append(abs(m[k]/m['detail']-1))
    assert len(errors)==72 and max(errors)==prep['max_relative_rms_error']<.03
    return dict(rms=rms,roi_half_open=roi,max_relative_rms_error=max(errors),
        max_inside_resized_relative_rms_error=max(local),rms_resolution=[1600,900],
        rms_reference='actual',dose_reference='detail',roi_usage='evaluation_only')

def describe(r):
    a=r['a17']
    c=a.get('query',a)
    assert a['raw']==r['raw'] and c['raw']==r['raw']
    assert a['local']==(c['score'] if c['within'] else 0.)
    assert 0<=a['local']<=1 and math.isfinite(a['forward_05s'])
    assert not a['hit'] or a['within']
    return dict(local=a['local'],hit=a['hit'],within=a['within'],hit_3m=a['hit_3m'],
        error_m=a['error_m'] if a['within'] else None,id=a['id'],
        emitted_score=a['score'] if a['within'] else None,
        candidate_id=c['candidate_id'],candidate_within=c['within'],
        candidate_error_m=c['error_m'] if c['within'] else None,
        forward_05s=a['forward_05s'])

def frame(group):
    assert tuple(group)==NAMES
    out={k:describe(v) for k,v in group.items()}
    for x in out.values():
        for ref in NAMES[:3]:
            x['d_'+ref]=round(x['local']-out[ref]['local'],7)
    ys=[out[k] for k in NAMES[3:]]
    out['pooled']=dict(n=len(ys),hits=sum(y['hit'] for y in ys),
        within=sum(y['within'] for y in ys),candidate_within=sum(y['candidate_within'] for y in ys),
        mean_local=avg(y['local'] for y in ys),min_local=min(y['local'] for y in ys),
        max_local=max(y['local'] for y in ys),
        mean_abs_d_actual=avg(abs(y['d_actual']) for y in ys),
        **{'mean_d_'+ref:avg(y['d_'+ref] for y in ys) for ref in NAMES[:3]})
    return out

def paired(frames,k):
    pairs=[(g['actual'],g[k]) for g in frames.values()]
    both=[b['error_m']-a['error_m'] for a,b in pairs if a['within'] and b['within']]
    cboth=[b['candidate_error_m']-a['candidate_error_m'] for a,b in pairs
           if a['candidate_within'] and b['candidate_within']]
    return dict(n=len(pairs),hits=sum(b['hit'] for _,b in pairs),
        lost=sum(a['hit'] and not b['hit'] for a,b in pairs),
        recovered=sum(not a['hit'] and b['hit'] for a,b in pairs),
        mean_local=avg(b['local'] for _,b in pairs),
        mean_abs_d_actual=avg(abs(b['d_actual']) for _,b in pairs),
        paired_centers=len(both),mean_error_delta_m=avg(both) if both else None,
        paired_candidates=len(cboth),mean_candidate_error_delta_m=avg(cboth) if cboth else None,
        **{'mean_d_'+ref:avg(b['d_'+ref] for _,b in pairs) for ref in NAMES[:3]})

def model(root,n,prep):
    p=root/n/'complete.json'
    data=read(p)
    assert data['model']==n and data['phase']=='roi' and data['baseline']=='same_process_warm_actual'
    assert not data['closed_loop'] and data['forwards']==46 and data['receipt']==sha(ROOT/'controls.json')
    prior=D/'gpu'/data['source']/'image'/n/'complete.json'
    q=read(prior)
    assert sha(prior)==data['image'] and q['weight']==data['weight'] and q['boot']==data['boot']
    assert [(r['raw'],r['bgr']) for r in data['history']]==[(r['raw'],r['bgr']) for r in q['history']]
    assert [r['raw'] for r in data['history']]==list(range(0,86,5))
    images={(v['raw'],v['name']):v['variant']['bgr'] for v in prep['rows']}
    frames={}; controls=[]
    assert len(data['observations'])==28
    for j,i in enumerate(TIMES):
        batch=data['observations'][7*j:7*(j+1)]
        assert [r['name'] for r in batch]==[*NAMES,'actual']
        assert [r['mode'] for r in batch]==['warm']*6+['restore']
        for r in batch:
            assert r['raw']==i and r['bgr']==images[i,r['name']] and r['prefix_steps']==i//5
            assert r['a17']['xy_m']==batch[0]['a17']['xy_m']
            if n!='sd':assert r['prev_bev'] and r['temporal']['history'] and not r['temporal']['split']
        frames[i]=frame({r['name']:r for r in batch[:-1]})
        original=batch[0]; a=describe(original)
        for other in (batch[-1],data['history'][i//5]):
            b=describe(other)
            assert other['bgr']==original['bgr']
            assert all(a[k]==b[k] for k in ['id','within','hit','candidate_id','candidate_within'])
            for k in ('error_m','candidate_error_m'):
                if a[k]!=None:assert abs(a[k]-b[k])<=.05
            peak=max(abs(x-y) for u,v in zip(original['plan'],other['plan']) for x,y in zip(u,v))
            delta=abs(a['local']-b['local'])
            assert peak<=.05 and delta<=.005
            controls.append(dict(raw=i,max_plan_m=peak,local_abs=delta))
    assert data['controls']==controls and len(controls)==8
    pairs=data['paired']
    assert len(pairs)==data['cross_process']['n']==30
    drift=data['cross_process'].copy()
    drift['outliers']=[dict(raw=t['raw'],branch=t['branch'],changed=t['assignment_changed'],
        local_delta=t['local_delta'],max_plan_m=t['max_plan_m'],paired_abs_error_m=t['paired_abs_error_m'],
        candidate_id=t['candidate_id'],hit=t['hit']) for t in pairs if not t['within_snapshot_tolerance']]
    assert len(drift['outliers'])==drift['failed_snapshot_tolerance']
    assert sum(r['assignment_changed'] for r in pairs)==drift['assignment_changed']
    return dict(frames=frames,paired={k:paired(frames,k) for k in NAMES},
        same_process=dict(n=len(controls),max_plan_m=max(t['max_plan_m'] for t in controls),
                          max_local_abs=max(t['local_abs'] for t in controls)),
        cross_process=drift,boot=data['boot'],source=data['source'],seconds=data['seconds'],
        peak_mib=data['peak_mib'],forwards=data['forwards'],weight=data['weight'],
        evidence_sha256=sha(p),image_sha256=data['image'])

def summarize(run_id):
    assert run_id.replace('-','').replace('_','').isalnum()
    root=ROOT/'gpu'/run_id
    assert root.resolve().parent==ROOT/'gpu'
    prep=read(ROOT/'controls.json')
    assert prep['pins']['script']==sha(SELF.parent/'diag_roi_control.py')
    assert prep['pins']['seal']==sha(D/'precheck.json')
    models={n:model(root,n,prep) for n in MODELS}
    assert len({(m['source'],m['boot']) for m in models.values()})==1
    out=dict(models=models,controls_sha256=sha(ROOT/'controls.json'),scorer_sha256=sha(SELF),
        protocol='fixed_history_current_front_only',closed_loop=False,actions_applied=0,forwards=138,
        raw=list(TIMES),baseline='same_process_warm_actual',
        local='near_candidate_score_or_zero; UniAD pre-emission query; VAD/SparseDrive decoded',
        hit='emitted_near_car_at_0.30',**dose(prep))
    payload=(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n').encode()
    target=root/'summary.json'
    if target.exists():assert target.read_bytes()==payload
    else:
        tmp=target.with_suffix('.json.new')
        with tmp.open('xb') as f:f.write(payload)
        tmp.replace(target)
    print(target,sha(target),len(payload))
    for n,m in models.items():
        print(n, m['same_process'],m['cross_process']['failed_snapshot_tolerance'],m['frames'][75]['pooled'])

def selftest():
    prep=read(ROOT/'controls.json')
    info=dose(prep)
    print('dose',info['max_relative_rms_error'],info['max_inside_resized_relative_rms_error'])
    for n in ('sd','vad'):
        history=read(D/('history_'+n+'.json'))
        assert history['source']==prep['pins']['pixels']
        traces={r['name']:r for r in history['trace'][3:]}
        assert describe(traces['actual'])==describe(traces['restore'])
        # Synthetic aliases only for testing the arithmetic. Never written to results.
        trial=frame({k:traces[k if k in traces else 'sham'] for k in NAMES})
        z=paired({75:trial},'local0')
        assert z['mean_d_sham']==0. and z['recovered']==int(trial['sham']['hit'] and not trial['actual']['hit'])
        assert trial['pooled']['mean_local']==trial['sham']['local']
        print('CPU fixture',n,trial['actual']['local'],trial['detail']['local'],trial['sham']['local'])
    print('CPU checks passed; no model calls or result writes')

if __name__=='__main__':
    assert len(sys.argv)==2
    if sys.argv[1]=='--selftest':selftest()
    else:summarize(sys.argv[1])
