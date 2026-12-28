"""Analytic normalization counterfactual using a linear rescaling of measured VJPs."""
from pathlib import Path
import json,hashlib,statistics as st,math
root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/(name+'.json')).read_bytes())
if __name__=='__main__':
    P=read('precision/summary')
    V=read('gradients')
    assert V['coordinates']==hashlib.sha256((root/'precision/summary.json').read_bytes()).hexdigest()
    N={(t,c):n for t,c,n,*_ in P['records']}
    assert sum(N.values())==347956 and len(N)==320
    good=[n for n in N.values() if n]
    assert len(good)==219
    lo=st.median(good)
    area=480*320
    records=[]
    for v in V['samples']:
        n=N[v['raw'],v['camera']]
        assert n>=v['count']>0
        q={'actor':v['actor'],'raw':v['raw'],'targets':n,'actor_points':v['count']}
        for mode in ['full','dynamic','solo','solo_conditional']:
            g=v['depth'][mode]
            ratio=g['xyz']/v['visual']['xyz']
            q[mode]={}
            for name,denom in [('frame',area),('valid',n),('floor',max(lo,n)),('fixed',lo)]:
                f=area/denom
                r=ratio*f
                co=g['cos_visual']['xyz']
                angle=math.degrees(math.atan2(r*math.sqrt(max(0.,1-co*co)),1+r*co))
                q[mode][name]={'multiplier':f,'pct_visual':r*100,'angle_deg':round(angle,12)}
        records.append(q)
    stats={}
    for a in ['all',*dict.fromkeys(v['actor'] for v in records)]:
        rows=[v for v in records if a=='all' or v['actor']==a]
        def agg(vals):
            return [min(vals),st.median(vals),max(vals)]
        stats[a]={mode:{den:{k:agg([v[mode][den][k] for v in rows]) for k in ('multiplier','pct_visual','angle_deg')} for den in ('frame','valid','floor','fixed')} for mode in ('full','dynamic','solo','solo_conditional')}
    meta=dict(source=hashlib.sha256((root/'gradients.json').read_bytes()).hexdigest(),
        n_active=len(good),support=[min(good),lo,max(good)],order=['min','median','max'],
        description='Hold selected actor depth rays and all other evidence fixed. Divide by frame area, all eligible side vehicle points on that image, their count floored at the 219-image support median, or the fixed median. Linear rescaling only. pct_visual refers to the selected actor XYZ norm. Angle between visual alone and visual plus selected depth VJP. Excludes nonselected depth terms, other regularizers and optimizer state. No update. Not a hyperparameter recommendation.',
        groups=stats,records=records)
    (root/'normalization.json').write_bytes((json.dumps(meta,indent=1,allow_nan=False)+'\n').encode('utf8'))
    print(meta['support'])
    for a in stats:
        print(a,*(round(stats[a]['full'][den]['pct_visual'][1],4) for den in ('frame','valid','floor','fixed')),round(stats[a]['full']['valid']['pct_visual'][2],4),round(stats[a]['full']['frame']['angle_deg'][1],4),round(stats[a]['full']['valid']['angle_deg'][1],4))
