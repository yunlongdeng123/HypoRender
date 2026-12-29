"""Audit scene-065 capacity pruning without touching training, checkpoints or GPU.
Run with hyporender-cpu/bin/python -B prune_rules.py. Only the closed prefix through step 5300 is read.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from itertools import takewhile

assert __debug__
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
A=Path(__file__).resolve().parent
T=A.parent
W=Path('/root/autodl-tmp/_wsjob')
D=W/'s1_h35_20261227/coord/D/runtime'
PINS={}
sys.path.insert(0,str(T/'early'))
import prune_proxy

def digest(b):
    return hashlib.sha256(b).hexdigest()

def load(p,limit=None):
    if limit is None:
        b=p.read_bytes()
        name=str(p)
    else:
        with p.open('rb') as f:
            b=b''.join(takewhile(lambda row:json.loads(row)['step']<=limit,f))
        name=str(p)+'#through-'+str(limit)
    PINS[name]=digest(b)
    return b

def lines(p,limit):
    return [json.loads(row) for row in load(p,limit).splitlines()]

def code():
    expected={
        'base_code/train_pair.py': {160:'len(model.get_xyz)<cap',164:'.5 if dynamic else 1.',
            165:'step>args.opacity_reset_interval',167:'model.densify_and_prune',171:'grad_score=model.get_opacity',
            173:'grad_score.argsort(stable=True)',176:'if not dynamic'},
        'base_code/confidence.py':{223:'confidence < self.abc_args.ablation_densify_confidence',
            226:'[reject] = -30',232:'self.abc_confidence >='},
        'code/train.py': {37:'1000000-2048',208:'c=native.densify(dynamic'},
        'engine/scene/gaussian_model.py':{577:'self.max_radii2D = torch.zeros',618:'new_opacity = self._opacity',
             690:'new_opacities = self._opacity',718:'self.densify_and_clone',719:'self.densify_and_split',
             721:'self.get_opacity < min_opacity',730:'self.max_radii2D > max_screen_size',
             732:'self.big_point_threshold',752:'class Dynamic_GaussianModel(GaussianModel)',883:'0.01 * torch.ones'},
        'engine/scene/__init__.py':{95:'self.dynamic_gaussians.initialize'},
        'code/models.py':{21:'self.research_uid=torch.cat',24:'self.research_uid=self.research_uid[keep]'},
    }
    for rel,terms in expected.items():
        source=load(D/rel).decode().splitlines()
        for line,token in terms.items():
            assert token in source[line-1],(rel,line,source[line-1])
    cfg=json.loads(load(D/'config_C.json'))
    params={k:cfg[k] for k in ('densify_from_iter','densification_interval','dynamic_densify_until_iter','densify_grad_threshold',
            'percent_dense','ablation_spatial','ablation_densify_confidence','ablation_birth_confidence','thresh_opa_prune',
            'opacity_reset_interval','prune_big_point','size_threshold','resolution_scales','big_point_threshold')}
    params.update(dynamic_gradient_threshold=cfg['densify_grad_threshold']*.5,
                  nominal_screen_size=cfg['size_threshold']//cfg['resolution_scales'][0],
                  dynamic_initial_alpha=.01,dynamic_reset=False)
    assert params['thresh_opa_prune']==.005 and params['opacity_reset_interval']==3000
    return dict(source_checks=expected,params=params,sequence=[
        "Dynamic densification and native pruning are both gated on count below cap.",
        "Gradient qualification uses visible samples passing the confidence gate. Density births inherit parent opacity except for confidence rejects.",
        "Split parents leave first. Native pruning follows. A confidence-rejected birth receives logit -30 and is included in native cuts.",
        "After 3000 the nominal screen and world size rules are enabled. Append zeroes max_radii2D before the screen test. World-size filtering remains possible.",
        "Excess is removed globally by ascending sigmoid opacity. At an exact boundary tie the earlier row goes first. UIDs increase by construction.",
        "Every 3000-step opacity reset applies only to static points. Dynamic seeds start at 0.01."
    ])

def extract(tag,sub):
    J=W/('s1_vehicle_'+sub+'_20261229')
    B=T.parent/J.name
    base=J/(tag+'05/job')
    begin=base/'formal_R'
    cont=J/'scale_z/10000/run'
    assert json.loads(load(cont/'request_z.json'))['kind']=='formal'
    assert json.loads(load(begin/'effective_protocol.json'))['phase']=='warmup'
    initial=json.loads(load(begin/'loaded_protocol.json'))
    screen=json.loads(load(B/('tail_actor_'+tag+'05.json')))
    assert screen['status']=='PASS' and screen['training_only'] and len(screen['rows'])==6
    assert screen['checkpoint']==json.loads(load(base/'complete.json'))['sha256']
    masks={(r['raw'],r['camera']):r['actor_mask_480'] for r in screen['rows']}
    draws=[dict(step=x['step'],raw=x['raw'],camera=x['camera_name'],proxy_480=masks[(x['raw'],x['camera_name'])])
           for x in lines(begin/'steps.jsonl',1000) if (x['raw'],x['camera_name']) in masks]
    positive=[x for x in draws if x['proxy_480']]
    assert [(x['step'],x['proxy_480']) for x in positive]==[(207,54),(459,68),(718,68),(934,54)]
    events={}
    counts={'a'+str(int(t)-1):n for t,n in initial['actor_seed_counts'].items()}
    for phase,limit in [(begin,2000),(base/'formal_SH',5000),(cont,5300)]:
        records=lines(phase/'capacity.jsonl',limit)
        assert records[-1]['step']==limit
        source=phase/'topology.jsonl'
        tops=lines(source,limit) if source.exists() else []
        assert [x['step'] for x in tops]==[r['step'] for r in records if r['event']]
        for x,r in zip(tops,[row for row in records if row['event']]):
            step=x['step']
            assert x['actors']==r['actors'] and x['before']==[counts[k] for k in r['actors']]
            split,native,capped=[r['pruned'][key] for key in ('split_parent','native_prune','capacity_prune')]
            def kids(group,i):return group['clone'][i]+group['split_children'][i]
            rows={}
            for i,key in enumerate(r['actors']):
                old=x['before'][i]-split['old'][i]-native['old'][i]
                new=kids(r['proposed'],i)-kids(native,i)
                assert old+new==x['before_cap'][i]
                assert old-capped['old'][i]==r['retained']['old'][i]
                assert new-kids(capped,i)==kids(r['retained'],i)
                assert old+new-capped['old'][i]-kids(capped,i)==x['after'][i]
                rows[key]=dict(old=old,new=new,old_cut=capped['old'][i],new_cut=kids(capped,i),
                              old_native=native['old'][i],new_native=kids(native,i),split_parent=split['old'][i],
                              qualified=r['qualified'][i],after=x['after'][i])
                counts[key]=x['after'][i]
            total={k:sum(t[k] for t in rows.values()) for k in rows['a18']}
            assert total['new_native']==r['confidence_rejected']
            assert total['after']==r['after'] and r['denom_after']==0
            assert total['old_cut']+total['new_cut']==max(0,total['old']+total['new']-r['cap'])
            a=rows['a7'];b=rows['a9']
            total.update(old_cut_rate=total['old_cut']/total['old'],new_cut_rate=total['new_cut']/total['new'],
                         a7_a9_old_cut=a['old_cut']+b['old_cut'],a7_a9_old_before=a['old']+b['old'])
            events[step]=dict(total=total,per_actor=rows,confidence_rejected=r['confidence_rejected'])
    assert list(events)==([600,700,5100,5200] if tag=='P' else [600,5100,5200])
    assert events[600]['per_actor']['a18']['old']==7 and events[600]['per_actor']['a18']['qualified']==0
    assert events[600]['per_actor']['a18']['old_cut']==(7 if tag=='Q' else 0)
    return dict(events=events,a18_proxy_windows=draws,a18_at_5000=screen['totals'],a18_points_5000=screen['gaussians'])

def proxy_controls():
    load(Path(prune_proxy.__file__))
    # Candidate order matches the native order: 7 earlier a18 seeds, 9 a3 seeds and 8 new a3 children.
    trials={}
    for label,tail in [('lower',.006),('equal',.01),('higher',.018)]:
        ids=np.arange(24)
        actors=np.where(ids<7,19,4)
        born=np.where(ids<16,0,600)
        alpha=np.where(ids<7,tail,.01).astype(np.float32)
        mask=np.zeros(24,dtype=bool)
        mask[np.argsort(alpha,kind='stable')[:7]]=True
        z=prune_proxy.summarize(dict(step=600,cap=17),ids,actors,born,alpha,mask,[4,19],16)
        assert sum(v['reserve_after'] for v in z['by_actor'].values())==17
        row=z['by_actor']['a18']
        assert row['reserve_after']==7
        assert row['reverse_tie_after']==(0 if label=='lower' else 7)
        trials[label]=dict(a18_kept=row['before']-row['cut'],a18_reverse_kept=row['reverse_tie_after'],
              a18_reserve_kept=row['reserve_after'],reserve_swaps=z['reserve_swaps'],tie_crosses=z['tie_crosses'])
    return trials

if __name__=='__main__':
    result=dict(code=code(),source=digest(Path(__file__).read_bytes()),
                B2=extract('P','staged'),joint=extract('Q','joint'),sources=PINS,through=5300,
                synthetic_controls=proxy_controls(),limitations=[
        "Old and new are defined per event after native filtering. Rates have different selected populations.",
        "The first 1000 draws of raw197/198 are training views. Positive mask counts are opportunities, not observed gradients.",
        "Historical capacity logs do not contain cutoff-level alpha counts. Stable sorting alone cannot identify a tie-driven failure.",
        "Synthetic proxy controls exercise order and fixed-budget accounting only. They do not measure training or rendering gains."
    ])
    raw=(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode()
    out=A/'prune_rules.json'
    if out.exists():assert out.read_bytes()==raw
    else:
        with out.open('xb') as f:f.write(raw)
    print(digest(raw),len(raw),result['synthetic_controls'])
    for k in ('B2','joint'):print(k,result[k]['events'][5200]['total'])
