"""CPU post-step checks on B6. Requires only NumPy, plus the bound Python source files."""
from pathlib import Path
import hashlib,io,json,math
import numpy as np
import staged
B=Path(__file__).resolve().parent
E=B.parent/'s1_vehicle_timing_20261229'/'early'
assert __debug__ and Path(staged.__file__).resolve()==B/'staged.py'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def ledger(root,r,event,topo):
    s=r['stats']
    g=s['dynamic_grid_window']
    z=s['vehicle_lineage']
    i=r['step']
    assert z['step']==i and z['arm']=='B6' and z['source']==digest(E/'lineage.py')
    assert z['uid_after']==event['uid_after'] and z['uid_before']==event['uid_before']
    assert z['before']==event['before'] and z['after']==event['after']==r['dynamic_points']
    assert z['next_before']==event['next_uid_before'] and z['next_after']==event['next_uid']
    assert z['confidence_rejected']==event['confidence_rejected']
    a=s['growth_policy']
    assert a['method']=='B6-guarded' and a['last']==i and a['first']==(500 if i==600 else max(500,i-99))
    if not g['partial_after_restore']:
        pre=s['pre_budget_rgb']
        for n, lo, gain, lost in zip(a['raw_qualified'], pre['no_rgb'], pre['gained'], pre['lost']):
            assert n==lo+gain-lost and 0<=gain<=n and 0<=lost<=lo
    assert a['actors']==g['actors'] and a['selected']==g['qualified']
    assert a['room']==event['cap']-event['before'] and sum(a['selected'])<=a['room']
    assert a['split']==topo['split'] and event['after']<=event['before']+sum(a['selected'])
    assert z['retired'][2]==0
    for j, n in enumerate(a['selected']):
        assert a['raw_qualified'][j]>=a['repeated'][j]>=a['eligible'][j]>=n
        assert a['distinct_raw'][j]>=2 or n==0
        assert a['split'][j]<=max(0,topo['before'][j]-8)
    assert g['qualified']==event['qualified']==topo['qualified']
    assert g['actors']==event['actors']==topo['actors']
    assert sum(g['denominator'])==event['denominator']
    assert 0<=sum(g['observed_hr_denominator'])<=event['denominator']
    assert all(math.isfinite(v) for k in ('lo_norm','hi_norm','sum_norm') for v in g[k])
    assert z['hr_observed_from']==g['hr_observed_from']
    assert z['partial_after_restore']==g['partial_after_restore']
    if not g['partial_after_restore']:
        assert z['gained_parents']==sum(g['gained']) and z['lost_parents']==sum(g['lost'])
    if i==600:
        assert g['hr_observed_from']==500 and not g['partial_after_restore']
        assert 0<sum(g['observed_hr_denominator'])==event['denominator']
        assert sum(g['hi_norm'])>0 and sum(g['sum_norm'])>0
    retired=[sum(sum(t) for t in event['pruned'][k].values()) for k in ('split_parent','native_prune','capacity_prune')]
    assert z['retired']==retired and z['children']==sum(topo['clone'])+2*sum(topo['split'])
    assert ('prune_proxy' in event)==bool(retired[2])
    if retired[2]:
        proxy=event['prune_proxy']
        assert proxy['step']==i and proxy['cap']==event['cap']
        assert proxy['old']['cut']+proxy['new']['cut']==retired[2]
    assert z['file']==f'lineage/B6_{i:06d}.npz'
    blob=(root/z['file']).read_bytes()
    assert len(blob)==z['bytes'] and hashlib.sha256(blob).hexdigest()==z['sha256']
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:
        assert json.loads(str(f['meta']))=={k:v for k,v in z.items() if k not in ('file','bytes','sha256')}
        ids=f['child_uid']
        assert np.array_equal(ids,np.arange(z['next_before'],z['next_after']))
        assert len(f['parent_uid'])==len(ids)==z['children']
        assert (f['parent_uid']<z['next_before']).all()
        assert int((f['outcome']==0).sum())==event['surviving_new']
        if i==600:
            assert (f['denominator']>=2).all()
            assert (f['denominator']<=101).all() and (f['observed_hr']<=101).all()
    return dict(step=i,log=z['sha256'],proposed=z['children'],kept=event['surviving_new'],
        gained=z['gained_parents'],lost=z['lost_parents'],gained_kept=z['gained_kept'],
        from_step=z['hr_observed_from'],partial=z['partial_after_restore'],retired=retired,
        all_samples=event['denominator'],samples_960=sum(g['observed_hr_denominator']))

def verify_leg(path):
    p=Path(path)
    from growth import source_pins
    bind=read(p/'growth_binding.json')
    assert bind['method']=='B6-guarded' and bind['sources']==source_pins()
    cap={r['step']:r for r in rows(p/'capacity.jsonl')}
    top={r['step']:r for r in rows(p/'topology.jsonl')} if (p/'topology.jsonl').is_file() else {}
    first=read(p/'effective_protocol.json')['start_step']+1
    last=read(p/'finished.json')['step']
    logged={first,*range(((first+99)//100)*100,min(15000,last)+1,100),
            *(j for j in staged.STARTS if first<=j<=last)}
    assert set(cap)==logged
    count=cap[first]['before']
    events=[]
    high=0
    checked={}
    active=0
    n=0
    with (p/'steps.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            i=row['step']
            assert i==first+n and 0<=row['raw']<=198 and row['raw']%5!=4
            n+=1
            a=row['stats']
            assert a['grid_arm']=='B6' and a['rgb_first_960']==500
            assert a['rgb_phase']==('R' if i<=2000 else 'SH')
            assert [a['geometry_width'],a['geometry_height']]==[480,320]
            assert [a['rgb_width'],a['rgb_height']]==([480,320] if i<500 else [960,640])
            assert a['rgb_target']==('legacy_front' if row['camera_name']=='CAM_FRONT' else 'rectified_side')
            if i>=500:
                high+=1
                assert all(math.isfinite(a[k]) for k in ('rgb_loss','rgb_static','rgb_env','screen_combined',
                    'screen_dynamic_hr','screen_static_lr','screen_static_hr'))
                active+=int(a['screen_dynamic_hr']>0)
                if i<15000:assert a['dynamic_collecting']==staged.is_open(i,count)
            else:
                assert 'screen_combined' not in a
            if i in (first,last,1,499,500,501,599,600,601,2000,2001,4000,5001,5100,10000,10001,10100,12501,12600,14900):
                checked[str(i)]=[a['rgb_width'],a['geometry_width'],a['rgb_phase'],a['rgb_target'],
                    a.get('screen_dynamic_hr'),row['camera_name'],row['raw']]
            event=staged.event_due(i,count)
            assert event==('vehicle_lineage' in a)==('dynamic_grid_window' in a)==(i in top)
            if i in cap:
                e=cap[i]
                assert e['before']==count and e['cap']==staged.cap(i)
                assert e['event']==event and e['collecting']==staged.is_open(i,count)
                if event:
                    events.append(ledger(p,row,e,top[i]))
                count=e['after']
            assert row['dynamic_points']==count<=staged.cap(i)
    assert n==last-first+1 and high==max(0,last-max(499,first-1))
    if high>=101:assert active>0
    assert sorted(top)==[e['step'] for e in events]
    assert len(list((p/'lineage').glob('*.npz')))==len(events)
    return dict(first=first,last=last,low=n-high,high=high,active_hr=active,checked=checked,events=events,
        steps_sha=digest(p/'steps.jsonl'),cap_sha=digest(p/'capacity.jsonl'),observer=digest(Path(__file__)))

def verify_grids(root,stages):
    out={}
    for name in stages:
        p=root/name
        marker=read(p/'intervention.json')
        assert marker['arm']=='B6-guarded' and not marker['actor_knn'] and marker['first_960']==500
        for key,src in [('early_sha','early_rgb.py'),('lineage_sha','lineage.py'),('prune_proxy_sha','prune_proxy.py')]:
            assert marker[key]==digest(E/src)
        assert marker['staged_sha']==digest(B/'staged.py')
        out[name]=verify_leg(p)
    if 'formal_R' in out:
        assert out['formal_R']['high']==1501 and out['formal_SH']['high']==3000
    if 'test_R' in out:
        assert out['test_R']['high']==1501 and out['test_SH']['high']>=1 and out['replay']['high']==11
    return out
