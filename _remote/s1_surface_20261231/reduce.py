"""Pair by track and raw time. Keep the 2,079-view denominator for formal impact."""
from pathlib import Path
import sys,math
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from extract import sha,read,seal
import numpy as np
B=H.parent/'s1_mechanism_20261231'
if not B.exists():B=H.parent/'diag'
def mean(t):return float(np.mean(list(t)))
def roll(rows,w):
    n=sum(v['n'] for v in rows)
    out=dict(views=len(rows),matched=n,interior=sum(v['interior'] for v in rows))
    for k in ('G10','Omni40'):
        out[k]={x:mean(v[k][x] for v in rows) for x in rows[0][k]}
        out[k]['rgb_mae']=math.fsum(v['n']*v[k]['mae'] for v in rows)/n
        out[k]['max_mae']=max(v[k]['mae'] for v in rows)
    out['larger']={x:sum(v['G10'][x]>v['Omni40'][x] for v in rows) for x in rows[0]['G10']}
    results={}
    for k in rows[0]['scores']:
        res={x:mean(v['scores'][k][x] for v in rows) for x in rows[0]['scores'][k]}
        diff=[v['scores'][k]['lp']-v['scores']['G10']['lp'] for v in rows]
        drop=math.fsum(-d/w['counts'][v['actor']]/14 for d,v in zip(diff,rows))
        by_actor={a:mean(d for d,v in zip(diff,rows) if v['actor']==a) for a in sorted({v['actor'] for v in rows})}
        res.update(delta=mean(diff),wins=sum(d<0 for d in diff),per_actor=by_actor,
                   wins_psnr=sum(v['scores'][k]['psnr']>v['scores']['G10']['psnr'] for v in rows),
                   equivalent_drop=drop,gap_closed_pct=100*drop/w['gap'])
        if k in rows[0]['arms']:res['active']=mean(v['arms'][k] for v in rows)
        results[k]=res
    out['scores']=results
    return out

def main():
    ref=read(B/'weight.json');w=ref['common14']
    assert len(w['counts'])==14 and sum(w['counts'].values())==2079
    meta=read(H/'detail.json')
    assert meta['source']==sha(H/'detail.py') and meta['reader']==sha(B/'score_probes.py')
    views={(v['group'],v['actor'],v['raw']):v for v in meta['rows']}
    assert len(views)==150
    rows=[];nodes={};sources={}
    for f in sorted(H.glob('z_left_*.json')):
        doc=read(f);score=H/('score_'+f.name);v=read(score)
        assert doc['keys']==meta['keys'] and doc['checkpoint']==ref['checkpoint']
        assert v['source']==sha(f) and v['scorer']==sha(H/'score.py') and v['reader']==meta['reader']
        assert v['detail']==meta['source'] and len(doc['rows'])==len(v['rows'])
        for name,h in doc['code'].items():
            assert sources.setdefault(name,h)==h
            if (H/name).exists():assert sha(H/name)==h
        for r,s in zip(doc['rows'],v['rows']):
            key=r['group'],r['actor'],r['raw']
            assert key==(s['group'],s['actor'],s['raw']) and s['err']<2e-6
            assert nodes.setdefault(r['actor'],doc['nodes'])==doc['nodes']
            detail=views.pop(key)
            for k in ('G10','Omni40'):
                for x,t in detail[k].items():assert abs(s['scores'][k][x]-t)<1e-8
            assert r['interior']>=r['n']>10
            rows.append(dict(**r,scores=s['scores']))
    assert not views
    result=dict(nodes=nodes,detail=sha(H/'detail.json'),common14=w['gap'],keys=meta['keys'],checkpoint=ref['checkpoint'],
                sources=sources,code=sha(H/'reduce.py'),weight=sha(B/'weight.json'),score=sha(H/'score.py'))
    for group in ('left_only','left_paired'):
        subset=[r for r in rows if r['group']==group]
        assert len(subset)==75
        result[group]={'all':roll(subset,w)}
        for a in sorted({r['actor'] for r in subset}):
            result[group][a]=roll([r for r in subset if r['actor']==a],w)
        for a,t in result[group].items():
            print(group,a,t['matched'],*[tuple(round(t[k][x],3) for x in ['neff','peak','major_px','short_cm','depth_cm','rgb_mae']) for k in ['G10','Omni40']])
        print({k:(round(z['lp'],6),round(z['psnr'],3),z['wins'],round(z['gap_closed_pct'],3)) for k,z in result[group]['all']['scores'].items()})
        # Secondary check using a stricter frame-level replay tolerance.
        clean=[r for r in subset if max(r[k]['mae'] for k in ['G10','Omni40'])<=1.]
        result[group]['clean']=roll(clean,w)
    result['combined']=roll(rows,w)
    out=H/'results.json'
    if '--verify' in sys.argv:assert out.is_file()
    seal(out,result)
    print(sha(out))
if __name__=='__main__':main()
