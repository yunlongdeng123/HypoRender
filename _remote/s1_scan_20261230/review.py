"""Join frozen raw receipts after GPU shutdown, before any decision on continuation."""
from pathlib import Path
import sys,os,shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import *
import numpy as np
from check_steps import check
def stable():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and min(shutil.disk_usage(p).free for p in [J,'/'])>10**10
    assert (J/'PAUSE_AFTER_STAGE').is_file()
    q=J/read(J/'READY_FOR_CPU.json')['queue']
    plan=read(q/'plan.json')
    assert read(q/'done.exit')==0
    p=Path(plan['pilot']);f=Path(plan['fit'])
    assert f==Path(read(J/'STOP_AT_10000.json')['fit'])
    assert all(d.parent==J and not d.is_symlink() for d in (q,p,f))
    assert not any((f/v).exists() for v in ['15000','20000','25000'])
    smoke=check(p,'test_SH',kind='pilot',verify_sha=True)
    formal=check(f,'10000',kind='fit',verify_sha=True)
    for a,b in ((smoke,read(p/'pass.json')['verification']),(formal,read(q/'10000_verified.json'))):
        assert a['status']=='PASS' and dict(a,checkpoint_check=b['checkpoint_check'])==b
    # The shared verifier's complete flag refers to its full 25K schedule.
    assert smoke['complete'] and not formal['complete'] and formal['through']=='10000'
    assert set(formal['stages'])=={'R','5000','10000'} and formal['updates']==10000
    assert read(J/'bound.json')['steps']==10000 and read(J/'bound.json')['diagnostic_only']
    assert formal['sample_sha256']==read(I/'q1/10000_verified.json')['sample_sha256']
    audit=read(f/'F10.json')
    assert audit['status']=='PASS' and audit['updates']==0 and audit['views']==597
    assert audit['checkpoint']==read(J/'handoff_verified.json')['checkpoint']==read(J/'STOP_AT_10000.json')['checkpoint']
    assert audit['dense']==sha(J/'F10_contributions.json')
    assert audit['manifest']==sha(J/'F10/manifest.json')
    from identity_gate import pins,decide
    assert pins()==read(J/'bound.json') and decide()==read(J/'admission.json')
    r=read(f/'10000/status.json')
    return dict(smoke=smoke,formal=formal,checkpoint=audit['checkpoint'],pin=sha(J/'bound.json'),
       actors=audit['actors'],counts={k:r[k] for k in ['static_points','dynamic_points']},
       steps=r['step'],completed_10k=True,completed_25k=False,updates_after_export=audit['updates'],input_schedule_matches_control=True,
       same_initialization=read(I/'data_verified.json')['seed']==read(J/'data_verified.json')['seed'],
       preview=read(p/'preview.json')['views'],gpu=plan['hardware']['device'])
def core(rows):
    if not rows:return None
    n=sum(r['pixels'] for r in rows)
    d=dict(views=len(rows),pixels=n)
    for k in ('own','static','other','environment','majority'):
        d[k]=sum(r[k]*r['pixels'] for r in rows)/n
    d['view_median_own']=float(np.median([r['own'] for r in rows]))
    d['views_own_below_half']=sum(r['own']<.5 for r in rows)
    assert abs(sum(d[k] for k in ('own','static','other','environment'))-1)<1.e-4
    return d
def layer_summary(rows):
    out={}
    for part in ['outside','gray']:
        v=[x['outside'][part] for x in rows]
        n=sum(x['n'] for x in v)
        out[part]={'pixels':n}
        if n:
            for k in ('static','dynamic','environment','static_alone','mostly_env','static_hole'):
                out[part][k]=sum(x[k] for x in v)/n
    return out
def contributions():
    d={}
    for tag,path in [('I10',I),('S10',J)]:
        doc=read(path/'F10_contributions.json')
        rows=doc['rows']
        assert doc['updates']==0 and doc['checkpoint']==read(path/'STOP_AT_10000.json')['checkpoint']
        assert set(rows)=={f'{i:03}_{c}' for i in range(199) for c in range(3)}
        entries=read(path/'delete_10k.json')
        assert entries['checkpoint']==doc['checkpoint'] and entries['updates']==0
        probes=entries['rows']
        assert set(x['code'] for x in probes)==set(ACT) and all(x['owner_channel_zero'] for x in probes)
        actors={}
        for code in ACT:
            a=str(code-1)
            v={k:x['actors'][a] for k,x in rows.items() if a in x['actors']}
            actors['a'+a]=dict(all=core(list(v.values())),cameras={c:core([r for k,r in v.items() if k.endswith('_'+str(j))]) for j,c in enumerate(CAMS)})
        d[tag]=dict(sha256=sha(path/'F10_contributions.json'),actors=actors,
          delete_sha=sha(path/'delete_10k.json'),probes=probes,
          a3_raw79=[rows['079_'+k]['actors'].get('3') for k in ['0','2']],max_closure=max(x['error'] for x in rows.values()))
    assert all(d['S10']['actors'][a]['all']['pixels']==v['all']['pixels'] for a,v in d['I10']['actors'].items())
    d['outside']=dict(all=layer_summary(rows.values()),a7_raw154=layer_summary([rows['154_0']]),
          cameras={c:layer_summary([v for k,v in rows.items() if k.endswith('_'+str(j))]) for j,c in enumerate(CAMS)})
    return d
def interventions():
    out={}
    for tag in ['I10','S10','Omni40']:
        src=J/'edits'/tag/'manifest.json'
        d=read(src)
        assert d['status']=='PASS' and len(d['rows'])==210
        r=out[tag]=dict(manifest=sha(src),checkpoint=d['checkpoint'],views=len(d['rows']),outputs=840)
        if tag=='Omni40':
            r['fixed_render']=d['summary']
            continue
        samples=d['rows'];assert all(v['metrics']['delete']['owner_mass']==0 for v in samples)
        r.update(max_drift=max(v['replay']['maximum'] for v in samples),all_deleted_zero=True,shadow_probes=630)
        def detail(v):
            # Same fitted geometry, render with and without the single caster.
            vals=[x['metrics']['identity']['shadow'] for x in v]
            return dict(n=len(v),darkened=sum(x['pixels_ge_1_255']>0 for x in vals),
                     median_area=float(np.median([x['pixels_ge_1_255'] for x in vals])),
                     median_peak255=float(np.median([x['peak']*255 for x in vals])),
                     peak_alpha_drift=max(x['alpha_max_delta'] for x in vals))
        r['individual']={k:detail([v for v in samples if v['actor']==k]) for k in sorted(set(v['actor'] for v in samples))}
        r['caster_effect']=detail(samples)
    return out
def main():
    if sys.argv[1:]==['--base']:
        print('I10',core([v['actors']['3'] for v in read(I/'F10_contributions.json')['rows'].values() if '3' in v['actors']]))
        return
    assert sys.argv[1:] in [[],['--verify']]
    train=stable()
    stats=contributions()
    obj=dict(status='10K_DIAGNOSTIC_COMPLETE',continuation=False,release=False,
        inherited_gate=sha(CONTROL/'background_gate.json'),method='camera-dependent vehicle scan time',
        training=train,contributions=stats,edits=interventions(),code=sha(HERE/'review.py'))
    assert train['same_initialization'] and train['steps']==10000
    p=HERE/'review.json'
    if not sys.argv[1:]:save(p,obj)
    assert read(p)==obj
    print('MATCHED',sha(p),train['counts'],stats['outside']['all'])
if __name__=='__main__':main()
