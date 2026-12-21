"""Validate matched sensor histories, then compare action at each original trajectory decision."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from action_score import compare,aggregate,require,world,digest
D=Path('/root/autodl-tmp/_wsjob')/Path(__file__).resolve().parent.name/'driving'
def read(p):return json.loads(p.read_bytes())
def summary(path):
    score=path.with_name(path.stem+'_score.json')
    model=read(path)
    report=read(score)
    require(report['input_sha256']==digest(path) and (model['device']=='cuda' or (model['model']=='sd' and model['device']=='cpu')) and model['calls']==187,'source')
    require(model['inputs']==digest(D/'paired_inputs.json') and model['parsers']==digest(D/'paired_parsers.json'),'inputs')
    checks=[]
    byraw={}
    paths={}
    reference={}
    updates=[]
    for p,h in zip(model['phases'],report['phases']):
        require(p['phase']==h['phase'],'phase')
        checks+=p['controls']
        for k,ls in p['arms'].items():
            for r in ls:
                i=r['raw']
                byraw.setdefault(i,{})[k]=r
                require(k=='native' or ((r['bgr']!=byraw[i]['native']['bgr'])==
                        (39<=i<=51 and k not in ('repeat',) and not(k=='only049' and i!=49)
                        and not(k=='except049' and i==49))),'variant crossing')
        for k,tracks in h['controls'].items():
            paths.setdefault(k,{}).update({int(a):b for a,b in tracks.items()})
    require(len(checks)==23 and set(byraw)==set(range(62)),'coverage')
    def pair(base,cand,i):
        return compare(i,byraw[i][base],byraw[i][cand],paths[base],paths[cand])
    def metrics(r):
        return {k:r[k] for k in ('plan_05_m','plan_3s_m','endpoint_m','accel_abs_max_mps2','steer_abs_max_rad','changes')}
    def reduced(x):
        return {k:{'n':v['decisions'],**{a:v[a] for a in ('plan_05_m','plan_3s_m','endpoint_m','accel_abs_max_mps2','steer_abs_max_rad')},
            'brake':v['changes']['braking_05'],'hard':v['changes']['braking_30'],'turn':v['changes']['steering_side'],
            'opposite':v['changes']['steering_opposite'],'contact':v['changes']['contact']} for k,v in x.items() if k in ('intervention','recovery')}
    def match(k,actor):
        records=[byraw[i][k][actor] for i in range(39,52) if actor in byraw[i][k]]
        confident=[r for r in records if r['hit']]
        stable=[(r,byraw[r['raw']-5][k].get(actor)) for r in confident if r['raw']>=44]
        idpairs=[(a,b) for a,b in stable if b and b['hit'] and b['id'] is not None and a['id'] is not None]
        return dict(n=len(records),hits=len(confident),raws=[r['raw'] for r in confident],
          mean_error_m=float(np.mean([r['error_m'] for r in confident])) if confident else None,
          id_pairs=len(idpairs),id_matches=sum(a['id']==b['id'] for a,b in idpairs),
          drops=[i for i in range(44,52) if actor in byraw[i-5][k] and actor in byraw[i][k] and
                     byraw[i-5][k][actor]['hit'] and not byraw[i][k][actor]['hit']])
    findings={}
    for k in ('native','real','qwen','smooth','recam','repeat','only049','except049'):
        info=dict(detections={actor:match(k,actor) for actor in ['a17','a11','a9']})
        for x in ('real','native'):
            t=[pair(x,k,i) for i in range(39,62)]
            info['vs_'+x]=reduced(aggregate(t))
        info['raw049']=dict(a17=byraw[49][k]['a17'],a9=byraw[49][k].get('a9'),
            vs_native=metrics(pair('native',k,49)),vs_real=metrics(pair('real',k,49)))
        info['contacts_39_61']=[x for x in report['contacts'][k] if x['decision']>=39]
        act=[s for i in range(39,52) for s in paths[k][i]]
        info['actuation']=dict(steps=len(act),positive_cap=sum(s['accel']>=2.5-1.e-8 for s in act),
            negative_cap=sum(s['accel']<=-6.+1.e-8 for s in act),negative=sum(s['accel']<0 for s in act),
            minimum=min(s['accel'] for s in act),maximum=max(s['accel'] for s in act))
        findings[k]=info
    for i in range(39,52):
        item=dict(raw=i,arms={})
        for k in ('native','qwen','smooth','real','recam'):
            z=byraw[i][k]
            item['arms'][k]=dict(hit=z['a17']['hit'],id=z['a17']['id'],score=z['a17']['score'],
               plan=z['plan'][0],act=[paths[k][i][0][a] for a in ('accel','steer')],vs_real=metrics(pair('real',k,i)))
        updates.append(item)
    return dict(name=model['model'],device=model['device'],weight=model['weight'],elapsed=model['elapsed'],calls=model['calls'],peak_mib=model['peak_mib'],
            source=str(path),input_sha256=digest(path),score_sha256=digest(score),observations=updates,
            checks=len(checks),max_repeat_plan_m=max(r['max_plan_m'] for r in checks),
            max_repeat_score=max(r['local_abs'] for r in checks),arms=findings)

if __name__=='__main__':
    results={}
    for src in sys.argv[1:]:
        detail=summary(Path(src))
        results[detail['name']]=detail
        print(detail['name'],'repeat',detail['max_repeat_plan_m'],detail['max_repeat_score'])
        for k,data in detail['arms'].items():
            x=data['vs_real']['intervention']
            print(k,'a17',data['detections']['a17']['hits'],'a9',data['detections']['a9']['hits'],
                 'plan/endpoint cm',*[round(100*x[a]['mean'],3) for a in ('plan_05_m','endpoint_m')],
                 'brake',x['brake']['steps'],'contacts',len(data['contacts_39_61']))
    require(set(results)=={'uniad','sd','vad'},'need all 3 models')
    write=world.write
    write(D/'policy_results.json',dict(script=digest(__file__),protocol='Shared native prefix to raw038. 5 independent 2Hz phases, 13 intervention decisions and 10 subsequent native decisions. Each control interval starts from logged ego. No visual feedback.',
         source=digest(D/'paired_inputs.json'),models=results))

