"""Paired same-step comparisons. All thresholds and priors are fixed upstream."""
import json
def analyze(rec,old_dir,stage,labels,display):
    def load(root,n):return json.loads((root/(n+'.json')).read_bytes())
    a,d,u,v=labels
    test=stage=='check'
    n=0
    def same(x,y):
        nonlocal n
        assert x==y,(x,y)
        n+=1
    keys=('road','deletion','crossroad','layers','mass_tail')
    r,e,c,l,t=[load(rec,name) for name in keys]
    oroad,odel,ocross,olayer,otail=[load(old_dir/'records',name) for name in keys]
    def compare(b,ref,pairs='paired',skip=()):
        same(b.get('n'),ref.get('n'))
        for k in (a,d,u):
            for name,value in b['by_method'][k].items():
                if name not in skip:same(value,ref['by_method'][k][name])
        if test:same(b['by_method'][u],b['by_method'][v])
        for name in (a+d,a+u,d+u):same(b[pairs][name],ref[pairs][name])
        q=b[pairs][u+v]
        if test:
            for key,value in q.items():
                if isinstance(value,list):same(value[0],value[1])
                if key in ('lost','gain','new_weak','restored','lost_coverage'):same(value,0)
        return dict(n=b.get('n',b.get('supported')),before=b['by_method'][u],after=b['by_method'][v],pair=q)
    def road(b,ref):
        out=compare(b,ref,skip=('all_high_mae',))
        q=out['pair']
        same(out['before']['accurate'],q['retained']+q['lost'])
        same(out['after']['accurate'],q['retained']+q['gain'])
        return out
    groups={}
    for tag,row in r['groups'].items():
        groups[tag]=road(row,oroad['groups'][tag])
        for raw,b in r['by_raw'][tag].items():road(b,oroad['by_raw'][tag][raw])
    behind={tag:road(row,oroad['behind'][tag]) for tag,row in r['behind'].items()}
    actors=compare(r['actors'],oroad['actors'],skip=('front','right','residual'))
    for k in (a,d,u):
        for key in ('inputs','audit','mass'):same(r[key][k],oroad[key][k])
    deleted={tag:compare(row,odel['summary'][tag]) for tag,row in e['summary'].items()}
    for row,ref in zip(e['by_raw'],odel['by_raw']):
        same(row['raw'],ref['raw']);same(row['group'],ref['group'])
        compare(row,ref)
    layers={}
    for tag,b in l['groups'].items():
        totals=b['total']
        for k in (a,d,u):same(totals[k],olayer['groups'][tag]['total'][k])
        q=totals[u+'_to_'+v]
        same(q['lost'],q['early']+q['far']+q['thin'])
        for key in ('lost','gain','retained'):same(q[key],deleted[tag]['pair'][key])
        if test:same(totals[u],totals[v])
        layers[tag]=dict(before=totals[u],after=totals[v],paired=q)
    def cross(b,ref):
        return compare(b,ref,'pairs',skip=('disagreement_m','p95_m','joint_camera_mae'))
    co={tag:cross(c[tag],ocross[tag]) for tag in ('all','inside_both')}
    for raw,b in c['raw'].items():cross(b,ocross['raw'][raw])
    for key in (d,u):
        same(t['steps'][key],otail['steps'][key])
    for k,val in otail['pairs'][d+u].items():same(t['pairs'][d+u][k],val)
    mass=t['pairs'][u+v]
    same(t['steps'][v]['both_ok']-t['steps'][u]['both_ok'],mass['gained']-mass['lost'])
    if test:
        same(t['steps'][u],t['steps'][v])
        same(mass['gained'],0);same(mass['lost'],0)
        same(mass['p95_common_m'][0],mass['p95_common_m'][1])
        same(mass['disagreement']['common']['contribution_m'],0)
    out=dict(mode=stage,before=u,after=v,labels=display[2:],ordered_pair_key=u+v,
        input_checkpoints=[r['inputs'][k]['checkpoint'] for k in (u,v)],
        road=groups,behind=behind,actors=actors,deletion=deleted,layers=layers,
        crossroad=co,mass_tail=mass,steps={k:t['steps'][k] for k in (u,v)},
        note='Pair MAE and disagreement use pair coverage, per-method joint fields use the four-way intersection. Deletion new/restored inside method rows refer to A5. Use pair for same-step changes.',
        units='Optical Z and world residuals in metres. Mass bounds include bin uncertainty. Time-separated road support is not post-edit truth.')
    return out,n
