"""Preserve the rationale for selecting the B6 control for this scene."""
from pathlib import Path
import json,hashlib,os
B=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())
def summarize():
    audit=read(B/'audit_10k.json')
    assert audit['formal_steps']=={'U':10000,'V':10000}
    assert audit['comparison']['same_step_set'] and audit['comparison']['shared_draws']==10000
    assert audit['script']==sha(B/'guarded_audit.py')
    matched=read(B/'guarded_10.json')
    assert matched['status']=='PASS' and matched['tags']==['U10','V10']
    assert matched['code']['compare_guarded.py']==sha(B/'compare_guarded.py')
    evidence={}
    for i,arm in enumerate('UV'):
        t=arm+'10'
        branch='s1_vehicle_'+('b6_20261229' if arm=='U' else 'guarded_20261230')
        rec=read(B.parent/branch/'records'/(t+'.json'))
        score=read(B/'benchmark'/(t+'.json'))
        log=audit['milestones'][arm]['10000']
        assert log['complete'] and rec['matched_draws']==rec['B2_matched_draws']==10000
        assert log['checkpoint_sha256']==matched['checkpoints'][i]==rec['checkpoints'][t]['sha']==score['evidence']['checkpoint']
        tail=read(B.parent/branch/f'tail_actor_{t}.json')
        assert tail['status']=='PASS' and tail['checkpoint']==log['checkpoint_sha256']
        rows=[e for s in audit['stages'][arm] if s['mode']=='formal' for e in s['events']]
        assert rows and not any(e['lost'] for e in rows)
        ev=dict(events=len(rows),capacity_old=sum(e['capacity']['old'] for e in rows),
            native_old=sum(e['native']['old'] for e in rows),
            split_double_rejection=sum(e['double_rejected'] for e in rows),
            a18_points=tail['gaussians'],a18_max_delta=tail['totals']['full_max_delta'])
        assert ev['a18_points']>0 and ev['a18_max_delta']>0
        ev['costs']={}
        for kind in ('formal','smoke','replay'):
            legs=[r for r in rec['billing'] if r['kind']==kind]
            ev['costs'][kind]={k:sum(r[k] for r in legs) for k in ('updates','training_cuda_s')}
        assert ev['costs']['formal']['updates']==10000
        evidence[t]=dict(checkpoint=log['checkpoint_sha256'],**ev)
    assert not evidence['V10']['capacity_old']
    m=matched['metrics']
    assert all(m[k][0]<m[k][1] for k in ('lpips_actor','lpips')) and all(m[k][0]>m[k][1] for k in ('psnr','good'))
    assert matched['intervals']['lpips_actor']['ci95'][1]<0
    assert m['a3_079'][0]<m['a3_079'][1] and m['deleted_good'][0]<m['deleted_good'][1]
    return dict(selected='U10',target='U25',selected_method='B6',deferred=['B5','B7'],
        reference='B2',control='U10',variant='V10',scene='065',first_rgb_960=500,geometry=[480,320],
        priority='15 车等权 LPIPS 优先，同时核对原色全图、共视几何、删车路面和弱观测车辆。',
        conclusion='B6 的车辆与全图外观更好，双目深度达标更多，尾段车辆仍有成像贡献。只将 B6 放大到 25K。',
        tradeoff='逐车保护版消除了容量超额裁减，改善了黑色轿车关键帧、独立车层深度和删车路面，保留其记录作为后续诊断依据。',
        evidence=evidence,inputs={k:sha(B/k) for k in ('audit_10k.json','guarded_5.json','guarded_10.json','benchmark/V10_vs_U10.json','benchmark/U10_vs_P10.json')})
if __name__=='__main__':
    r=summarize()
    p=B/'decision_10k.json'
    if p.exists():assert read(p)==r
    else:
        with p.open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(r['selected'],r['target'],sha(p))
