"""Training-mask diagnostics. All fields are exposure counts unless otherwise specified."""
from timeline import *
def total(data):
    stats=Counter()
    for row in data:stats.update(row['stats'])
    return dict(nobs=len(data),**{k:round(v,9) if isinstance(v,float) else v for k,v in sorted(stats.items())})
def report(h,t,check,stats,partial=False):
    f={(n,c):[r for r in stats if r['actor']==names[n] and r['camera']==c and r['raw'] in raw]
        for n,raw in sets.items() for c in 'FR'}
    result={names[n]+'_'+c:total(s) for (n,c),s in f.items()}
    rows=[r for g in f.values() for r in g]
    if not partial:result['rows']=rows
    result['check']=check
    (out/('probe.json' if partial else 'results.json')).write_text(json.dumps(result,separators=(',',':')))
    if not partial:
        z={}
        for n in names:
            for c in 'FR':
                a=[r for r in stats if r['actor']==names[n] and r['camera']==c and r['stats']['rays']>=20]
                if a:z[names[n]+'_'+c]=total(a)
        (out/'controls.json').write_text(json.dumps(z,separators=(',',':')))
        (out/'timeline.json').write_text(json.dumps(t,separators=(',',':')))

