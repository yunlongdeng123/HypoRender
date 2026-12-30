"""Descriptive clock/LPIPS association on frozen scene 065. Run with -IB association.py --write or --verify."""
import sys,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import timing_evidence as t
from timing_evidence import np,fl,read,sha,N
from scipy.stats import rankdata
assert __debug__
out=D/'association.json'
frozen=read(D/'timing_evidence.json')
common=read(D/'common.json')
tags=common['mapping']['common']
assert len(tags)==14 and sha(D/'timing_evidence.json')=='ccf0da5e37d363be72b4ca170fd42cb779015445191c9c913c423e034c12a25f'
def replay():
    rows=[]
    group=t.group
    def capture(x):
        if len(x)==1947:rows.extend(x)
        return group(x)
    t.group=capture
    try:assert t.audit()==frozen
    finally:t.group=group
    assert len(rows)==1947
    return rows
def scores(model):
    p=N/'score'/(model+'.json')
    assert sha(p)==common['files'][model]
    rr=[x for x in read(p)['objects'] if x['actor'] in tags and x['pixels_480']>=128]
    d={(x['actor'],x['raw'],x['camera']):x for x in rr}
    assert len(rr)==len(d)==2079
    return d
def rho(x,y,controls=()):
    if len(x)<len(controls)+3:return None
    m=rankdata(np.array([x,y,*controls],dtype=float),axis=1).T
    a=np.column_stack([np.ones(len(x)),m[:,2:]])
    u,v=(m[:,:2]-a@np.linalg.lstsq(a,m[:,:2],rcond=None)[0]).T
    h=np.linalg.norm(u)*np.linalg.norm(v)
    if min(np.linalg.norm(u),np.linalg.norm(v))<1e-7:return None
    return fl(u@v/h)
def corr(rows,key):
    l=lambda field:[r[field] for r in rows]
    x,y,s,z=l(key),l('delta'),l('speed'),l('size')
    return dict(rho=rho(x,y),partial=rho(x,y,[s,z]),x_speed=rho(x,s),x_size=rho(x,z),delta_speed=rho(y,s),delta_size=rho(y,z),
        vs_I10=rho(x,l('I10')),vs_Omni40=rho(x,l('Omni40')))
def jack(rows,key):
    d=corr(rows,key)
    loo={a:corr([r for r in rows if r['actor']!=a],key) for a in set(x['actor'] for x in rows)}
    for k in ['rho','partial']:
        v=[r[k] for r in loo.values() if r[k]!=None]
        d['loo_'+k]=[min(v),max(v)] if v else []
    return d
fields=['px','cm','base_px','base_cm','gain_px','pose_px']
def tab(timing,lpips):
    rows=[]
    for a in tags:
        tt=[r for r in timing if r['actor']==a]
        ll=[r for r in lpips if r['actor']==a]
        if not tt or not ll:continue
        row=dict(actor=a,n_clock=len(tt),n_lpips=len(ll))
        for subset,keys in [(tt,fields+['speed']),(ll,['I10','Omni40','delta','size'])]:
            for k in keys:row[k]=float(np.mean([r[k] for r in subset]))
        rows.append(row)
    return dict(actors=rows,n=len(rows),wins=[r['actor'] for r in rows if r['delta']<0],
             losses=[r['actor'] for r in rows if r['delta']>0],between={k:jack(rows,k) for k in fields},
             mean_delta=fl(np.mean([r['delta'] for r in rows])))
def main():
    t.budget()
    i,o=scores('I10'),scores('Omni40')
    assert i.keys()==o.keys()
    lp={}
    for key,r in i.items():
        b=o[key]
        assert all(r[n]==b[n] for n in ['pixels_480','region_hash','xyxy'])
        lp[key]=dict(actor=r['actor'],size=r['pixels_480'],I10=r['target_lpips'],Omni40=b['target_lpips'],delta=r['target_lpips']-b['target_lpips'])
    clock={}
    for r in replay():
        if r['reason']!='paired':continue
        k=(r['actor'],r['raw'],'CAM_'+r['camera'])
        assert k not in clock
        p,w=r['pixel_960'],r['world_cm']
        clock[k]=dict(actor=k[0],raw=k[1],camera=k[2],speed=r['speed_mps'],px=p['current_learned'],cm=w['current_learned'],
            base_px=p['current_base'],base_cm=w['current_base'],pose_px=p['scan_pose'],gain_px=p['current_learned']-p['scan_solved'])
    assert len(clock)==1929
    paired=[dict(**clock[k],**{f:v for f,v in lp[k].items() if f!='actor'}) for k in sorted(lp.keys()&clock.keys())]
    full=tab(clock.values(),lp.values())
    truth=common['paired']['I10_minus_Omni40']['vehicles']['target_lpips']['per_actor']
    assert all(abs(x['delta']-truth[x['actor']])<1e-8 for x in full['actors'])
    matched=tab(paired,paired)
    within={}
    for a in tags:
        group=[r for r in paired if r['actor']==a]
        within[a]=dict(n=len(group),cameras={c:sum(r['camera']==c for r in group) for c in common['camera_order']},
              **{k:corr(group,k) for k in fields})
    summary={}
    for k in fields:
        v={}
        for metric in ['rho','partial']:
            z=[q[k][metric] for q in within.values() if q[k][metric]!=None]
            v[metric]=dict(n=len(z),positive=sum(x>0 for x in z),median=fl(np.median(z)),mean=fl(np.mean(z)))
        summary[k]=v
    def pooled(rows):
        return dict(n=len(rows),actors=len(set(r['actor'] for r in rows)),px=corr(rows,'px'),cm=corr(rows,'cm'))
    strata={c:pooled([r for r in paired if r['camera']==c]) for c in common['camera_order']}
    strata.update(fast=pooled([r for r in paired if r['speed']>=4]),slow=pooled([r for r in paired if r['speed']<4]))
    return dict(schema='association.v1',source=sha(Path(__file__)),timing=sha(D/'timing_evidence.json'),common=sha(D/'common.json'),
      scores=common['files'],pairs_digest=hashlib.sha256(json.dumps(paired,sort_keys=True).encode()).hexdigest(),
      full=full,matched=matched,within=within,within_summary=summary,pooled=pooled(paired),strata=strata,
      support=dict(clock=len(clock),lpips=len(lp),paired=len(paired),raws=len(set(v['raw'] for v in paired))),
      definitions=['Full compares per-car means on separate complete supports. Matched uses intersection on exact (actor,raw,camera). LPIPS = target LPIPS, delta I10 minus Omni40. Mask areas >=128 on 480 grid. Positive delta means worse I10.',
       'px and cm use current_learned center errors. base uses current_base. gain_px = px minus scan_solved error, not estimated LPIPS benefit. Speed is horizontal m/s. Size is low-res valid mask area.',
       'rho = Spearman with delta. partial = residual correlation between average ranks after regressing on intercept and ranks of speed and mask area. For between-car comparisons use arithmetic means then rank. LOO is range dropping each car in turn, not confidence limits.',
       'Within uses separate ranks per car and equal-car median. Pooled counts repeated observations and frames. No independent trials, causal estimates or predictions for a new model.'])
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    d=main()
    b=(json.dumps(d,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n').encode()
    assert len(b)<500000
    if sys.argv[1]=='--write' and not out.exists():
        with out.open('xb') as f:f.write(b)
    assert out.read_bytes()==b
    print('PASS',sha(out),len(b),d['support'],t.budget())
    for s in ['full','matched']:
        v=d[s];print(s,v['n'],v['wins'],v['losses'],v['between']['px'],v['between']['cm'])
    print(d['within_summary']['px'],d['pooled'])

