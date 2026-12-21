"""Independently reconcile raw samples, paired supports and long-sequence checks."""
from omni_map import *
from omni_score import summarize
import csv
from datetime import datetime,timezone
from collections import Counter
def main():
    root=O/'all'
    s=read(root/'consistency.json')
    rows=[]
    for r in csv.DictReader(io.StringIO(check(root/'observations.csv',s['csv']).decode())):
        z=dict(raw=int(r['raw']),pair=r['pair'],group=r['actor'],n=int(r['points']))
        for key in ['mae','residual','px']:
            z[key]=[float(r[key+'_'+k]) if r[key+'_'+k] else None for k in ROUTES]
        rows.append(z)
    base=read(D/'joined_r/all/results.json')
    for z,b in zip(rows,base['rows'],strict=True):
        require(all(z[a]==b[a] for a in ('raw','pair','group','n')),'unit')
        if b.get('shift') is None or 'estimates' not in b['shift']:
            require(z['px']==[None]*5,'position outside support')
            z['px']=None
        require(np.max(abs(np.array(z['mae'][:4])-b['mae']))<1.e-6,'baseline')
    require(len(rows)==702 and len({(z['raw'],z['pair']) for z in rows})==398 and sum(z['n'] for z in rows)==283327,'full support')
    groups={}
    car=[z for z in rows if z['group']!='static' and z['n']>=30]
    for k,ex in [('vehicle',[]),('without_a19',['a19']),('without_a7',['a7']),('without_both',['a7','a19'])]:
        items=[z for z in car if z['group'] not in ex]
        a=summarize(items)
        if k in s['groups']:require(s['groups'][k]==a,'csv summary')
        groups[k]=a
    actors=sorted(set(z['group'] for z in car))
    macro=np.mean([s['groups'][k]['residual']['mean'] for k in actors],axis=0).tolist()
    packet=read(root/'inputs.json',s['inputs'])
    coverage=Counter(r['camera'] for r in packet['rows'])
    require(len(coverage)==3 and set(coverage.values())=={199},'three cameras')
    done=read(O/'renders/complete.json')
    require(len(done['rows'])==597 and done['plan']==s['calibration'] and done['checkpoint']==CK,'render')
    recheck=read(O/'renders/replay.json',done['replay'])
    require(len(recheck['rows'])==18 and max(x['max'] for x in recheck['rows'])==0,'replay')
    quick=read(O/'six/inputs.json')
    full={(r['raw'],r['camera']):r for r in packet['rows']}
    for q in quick['rows']:require(q['images']['omni']['sha256']==full[q['raw'],q['camera']]['images']['omni']['sha256'],'six repeats')
    extra=dict(groups=groups,actors_equal_residual=macro,rows=len(rows),actor_count=len(actors),coverage=dict(coverage),
             stored_views=597,independent_replay=18,manifest=sha(check(O/'renders/complete.json')),replay=done['replay'],
             peak_reserved=done['peak_reserved'],elapsed=done['elapsed'],calls=done['calls'],main_sha256=sha(check(root/'consistency.json')),script=sha(check(__file__)))
    once(root/'sensitivity.json',extra)
    print('AUDIT OK',macro,groups['without_both']['residual']['ci'])
    if not (root/'visual.json').exists():return
    visual=read(root/'visual.json')
    require(visual['signature']['inputs_sha256']==s['inputs'] and len(visual['rows'])==597 and len(visual['routes'])>=4,'visual link')
    lookup={(r['raw'],r['camera']):r['scores'] for r in visual['rows']}
    require(set(lookup)==set(full),'visual keys')
    for r in read(O/'six/visual.json')['rows']:
        for k,x in r['scores'].items():
            for metric,val in x.items():
                require(abs(lookup[r['raw'],r['camera']][k][metric]-val)<1.e-5,'sample score consistency')
    summary={}
    for key,select in [('all',lambda i:True),('s1_fit',lambda i:i%5!=4),('s1_holdout',lambda i:i%5==4)]:
        summary[key]={}
        for metric in ('lpips','psnr','ssim'):
            ordered=np.array([[lookup[i,c][r][metric] for r in ROUTES[1:]] for i,c in sorted(lookup) if select(i)])
            ref=visual['groups'][key]
            require(all(len(ordered)==ref[r]['n'] for r in ROUTES[1:]) and
                    np.allclose(ordered.mean(0),[ref[r][metric] for r in ROUTES[1:]],rtol=0,atol=1.e-10),'visual means')
            summary[key][metric]=int(np.sum((ordered[:,-1]-ordered[:,0])*(1 if metric=='lpips' else -1)<0))
    names=['consistency.json','observations.csv','crops.json','visual.json','sensitivity.json']
    proof=dict(files={k:sha(check(root/k)) for k in names},paired_lower_lpips_or_higher_psnr_ssim=summary,matched_RGB=597,matched_views=597,
               previous_four_reproduced=True,archived_pngs_equal=18,raw_range=[0,198],gpu_calls=done['calls'],updates=0)
    once(root/'verified.json',proof)
    print('VISUAL AUDIT OK',summary)
if __name__=='__main__':main()
