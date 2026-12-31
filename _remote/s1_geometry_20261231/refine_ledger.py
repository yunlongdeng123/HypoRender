"""Replay observed parent decisions and all lifetime retirements. No extrapolation to quality."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refine_extract import *
from collections import Counter
def quant(x):
    return None if not len(x) else np.quantile(x,[.1,.5,.9]).tolist()
def uid_hash(x):return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()
def analyze(key):
    a,m=load(key)
    r=ROOTS[key]
    cfg=read(r/'runtime/config_C.json')
    scale=np.linalg.norm(np.loadtxt(r/'runtime/inputs/transform_matrix.txt')[:3,0])
    labels=cfg['dynamic_actor_ids']
    actors=['a%d'%(x-1) for x in labels]
    assert cfg['contract'] and cfg['percent_dense']==.01
    assert np.max(np.linalg.norm(a['xyz'],axis=1))<1.
    assert '0.9108505321772661' in (r/'runtime/engine/scene/waymo_loader2.py').read_text()
    n=m['next_uid']
    living=np.ones(n,bool)
    source=np.arange(n)
    owner=np.zeros(n,dtype='i4')
    kind=np.zeros(n,dtype='i4')
    birth=np.zeros(n,dtype='i4')
    depth=np.zeros(n,dtype='i4')
    reason=np.zeros(n,dtype='i4')
    # Trace only qualified parent decisions; two children of a split count once.
    proposed=[];timing=[];groups={x:Counter() for x in labels};event=[];opened=0;current=672078
    pins={}
    for part in ['R','5000','10000']:
        f=r/'fit1'/part
        cap={x['step']:x for x in map(json.loads,(f/'capacity.jsonl').read_text().splitlines())}
        for p in (f/'capacity.jsonl',f/'steps.jsonl'):pins[str(p.relative_to(r))]=sha(p)
        for x in map(json.loads,(f/'steps.jsonl').read_text().splitlines()):
            k=x['step'];s=x['stats']
            if k>500:
                opened+=int(s['dynamic_collecting'])
            if 'vehicle_lineage' not in s:continue
            e=s['vehicle_lineage'];window=s['dynamic_grid_window']
            assert cap[k]['event'] and cap[k]['actors']==actors and not e['partial_after_restore']
            assert e['threshold']==.5*cfg['densify_grad_threshold']
            assert e['uid_before']==uid_hash(np.flatnonzero(living[:current]))
            assert e['next_before']==current
            p=f/e['file'];assert sha(p)==e['sha256']
            with np.load(p,allow_pickle=False) as z:d={i:z[i] for i in z.files if i!='meta'}
            u=d['child_uid'];parent=d['parent_uid'];ret=d['retired_uid']
            assert np.array_equal(u,np.arange(current,e['next_after']))
            source[u]=source[parent]
            depth[u]=depth[parent]+1
            kind[u]=1+d['split'].astype('i4')
            birth[u]=k
            owner[u]=d['actor_id'];owner[ret]=d['retired_actor_id']
            reason[ret]=d['retired_reason'];living[ret]=False
            current=e['next_after']
            assert e['uid_after']==uid_hash(np.flatnonzero(living[:current]))
            q=np.unique(parent,return_index=True)[1]
            assert len(q)==e['clones']+e['split_parents']
            assert (d['avg'][q]>=np.float32(e['threshold'])).all()
            proposed.append(np.column_stack([d[name][q] for name in ('actor_id','avg','avg_without_hr','denominator','gained','split')]))
            event.append(k)
            for j,who in enumerate(labels):
                groups[who].update({field:window[field][j] for field in ('qualified','gained','lost','denominator','observed_hr_denominator','opposed','hi_norm','lo_norm')})
    uid=a['uid']
    assert current==n and np.array_equal(uid,np.flatnonzero(living))
    assert np.array_equal(a['lineage'],source[uid]) and np.array_equal(a['birth'],birth[uid])
    owner[uid]=a['owner']
    assert np.array_equal(owner[source],owner)
    assert np.all(a['denom']==0) and np.all(a['grad']==0)
    assert not (owner==0).any()
    p=np.concatenate(proposed)
    rows={}
    for j,x in enumerate(labels):
        name=actors[j]
        use=owner==x;alive=a['owner']==x
        z=p[p[:,0]==x]
        step=groups[x]
        count=int(alive.sum())
        assert len(z)==step['qualified']
        scale_m=np.exp(a['log_sigma'][alive])/scale
        lineage=a['lineage'][alive]
        roots,freq=np.unique(lineage,return_counts=True)
        rows[name]=dict(initial=int(use[:672078].sum()),final=count,distinct_origins=len(roots),shared_origin_excess=count-len(roots),
            max_family=int(freq.max()),generation=quant(depth[uid[alive]]),gradients=step,
            qualified_avg_gradient=quant(z[:,1]),qualified_observations=quant(z[:,3]),low_only_qualified=step['qualified']-step['gained']+step['lost'],
            clone_proposals=int(np.sum(use&(kind==1))),split_parents=int(np.sum(use&(reason==1))),
            alive_clones=int(np.sum(use&living&(kind==1))),alive_split_children=int(np.sum(use&living&(kind==2))),
            retired_native=int(np.sum(use&(reason==2))),retired_capacity=int(np.sum(use&(reason==3))),
            median_axis_cm=quant(np.median(scale_m,axis=1)*100),long_axis_cm=quant(scale_m.max(1)*100),
            over_spatial_threshold_now=int(np.sum(scale_m.max(1)>.01/scale)),
            low_confidence_now=int(np.sum(a['confidence'][alive]<cfg['ablation_densify_confidence'])))
    outs=dict(checkpoint=m['checkpoint'],events=event,open_steps_after_500=opened,closed_steps_after_500=9500-opened,
        spatial_threshold_m=.01/scale,gradient_threshold=cfg['densify_grad_threshold']*.5,final_rows=len(uid),
        split_parents=int(np.sum(reason==1)),clone_proposals=int(np.sum(kind==1)),retired_capacity=int(np.sum(reason==3)),
        retired_native=int(np.sum(reason==2)),actors=rows,logs=pins)
    print(key,{k:v for k,v in outs.items() if k not in ('logs','actors')},budget())
    for who in ['a1','a10','a19','a23','a3','a7']:
        print(who,{k:v for k,v in rows[who].items() if k in ('initial','final','split_parents','clone_proposals','long_axis_cm','over_spatial_threshold_now')})
    return outs
if __name__=='__main__':
    doc={k:analyze(k) for k in ROOTS}
    doc['script']=sha(Path(__file__))
    save(D/'refine_ledger.json',doc)
