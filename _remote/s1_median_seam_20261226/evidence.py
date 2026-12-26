"""Assemble the CPU-calibration branch without mistakenly comparing different trials."""
from angular import *
R=K/'records'
def get(f):return read(R/(f+'.json'))
def query(name):
    source={'affine':'control_eval','gradient':'control_eval','tied':'restrict_eval','supported':'restrict_eval','sky_only':'restrict_eval','env':'forward_eval','forward':'forward_eval','no_diff':'no_diff','road':'restrict_eval'}[name]
    z=get(source)
    a=get('pair_'+('supported' if name=='road' else name))
    k=int(name!='road')
    assert a['visual_routes'][k]==name
    j=z['methods'].index(name)
    if source=='no_diff':
        strip={m:v['abs_effect'][j] for m,v in z['seam'].items()}
        sky={m:v[j] for m,v in z['sky'].items()}
    else:
        strip={m:v['abs_effect']['mean'][j+1] for m,v in z['seam'].items()}
        sky={m:v['mean'][j+1] for m,v in z['sky'].items()}
        for c,e in z['quality'].items():
            assert abs(e['psnr']['mean'][j]-a['visual'][c]['psnr']['mean'][k])<1e-7
        for g,e in z['groups'].items():
            assert abs(e['mean'][j]-a['groups'][g]['residual']['mean'][k+1])<1e-7
    return dict(name=name,strip=strip,sky=sky,
        psnr={c:a['visual'][c]['psnr']['mean'][k] for c in cam},
        visual={c:v['mean'][k] for c,v in a['visual']['all'].items()},
        residual={c:v['residual']['mean'][k+1] for c,v in a['groups'].items()})
def main():
    assert all(sha(K/f)==h for f,h in get('sources').items())
    assert list(read(K/'color/fit_native.json')['models'])[0]=='image_only'
    for f in ['joint','forward_eval','control_eval','restrict_eval']:
        z=get(f)
        assert all(sha(p)==h for p,h in z['sources'].items())
    for name in ('env','affine','gradient','tied','sky_only','forward','no_diff','supported'):
        a=get('pair_'+name)
        assert a['wrapper']==sha(K/'compare_scored.py') and a['source']==sha(K/'score_pair.py')
        assert not a['self_comparison'] and a['views']==117
        assert a['score_summaries'][-1]==sha(H/('score_'+name)/'summary.json')
    methods=[query(n) for n in ['road','affine','env','forward','gradient','sky_only','tied','no_diff','supported']]
    b=get('restrict_eval')
    z=read(K/'seam/summary.json')
    prof=get('wide')
    assert prof['names']==get('profiles')['order']
    results={}
    for tag in ('R_to_F','F_to_R'):
        a=prof['results'][tag]
        table={u['raw']:u for u in b['rows'][tag+'_sky']}
        rows=[dict(raw=u['raw'],profile=u['profile']) for u in a['rows'] if 'profile' in u]
        for item in rows:
            ix=item['raw']
            item['signed']=table[ix]['signed_effect']
            item['abs']=table[ix]['abs_effect']
        results[tag]=dict(rows=rows,means=a['means'],wide=a['stats']['span22'],time=[[i,v['abs_effect'][1],v['abs_effect'][-1]] for i,v in table.items()])
    base=read(K/'seam/layers.json')
    assert base['checkpoint']==spec['checkpoint']
    out=dict(checkpoint=spec['checkpoint'],methods=methods,profiles=results,names=prof['names'],real=z['sky_pairs']['mae'][0],
        source=sha(Path(__file__)),visual=get('pair_supported')['visual']['all'],coVisible=get('pair_supported')['groups']['vehicle_FR']['residual'],
        vehicle=get('pair_supported')['groups']['vehicle']['px_pair'],camera_strip=b['seam']['R_to_F_sky']['abs_effect'],
        calibration=base['stats']['R_to_F_sky']['excess'],temporal=get('temporal')['summary'])
    sm_times=list(range(4,199,5))
    out['curves']={}
    for tag,source in [('affine','control_eval'),('gradient','control_eval'),('tied','restrict_eval'),('supported','restrict_eval')]:
        q=get(source);idx=q['methods'].index(tag)+1
        out['curves'][tag]={}
        for label in ('R_to_F_sky','F_to_R_sky'):
            assert [r['raw'] for r in q['rows'][label]]==sm_times
            out['curves'][tag][label]=[r['abs_effect'][idx] for r in q['rows'][label]]
    save(R/'evidence.json',out)
    def rounded(x):
        if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
        if isinstance(x,list):return list(map(rounded,x))
        if isinstance(x,float):return round(x,5)
        return x
    (K/'evidence.js').write_text('const evidence='+json.dumps(rounded(out),ensure_ascii=False,separators=(',',':'))+';\n')
    for tag,v in results.items():print(tag,'improve',sum(a>b for i,a,b in v['time']),v['rows'][-1]['abs'])
    print('verified',len(methods),[round(v['visual']['psnr'],2) for v in methods])
if __name__=='__main__':main()
