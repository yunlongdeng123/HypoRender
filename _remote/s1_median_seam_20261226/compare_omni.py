"""All methods compared on identical beams, including low registration coverage."""
import score_pair as pair
import score as s
from score_pair import Path,W,read,save,sha,np
A=Path(__file__).resolve().parent;D=W/A.name
def run(median=False):
    labels=['road','supported','omni40']+(['median'] if median else [])
    dirs=[pair.BASE,D/'score_supported',D/'score_omni40']+([D/'road/score_pred'] if median else [])
    loaded=[pair.load(path) for path in dirs]
    assert sha(dirs[0]/'summary.json')==pair.PIN
    for sample in loaded:
        assert sample[1]==loaded[0][1] and sample[0]['frozen']==loaded[0][0]['frozen']
        for x,y in zip(loaded[0][2],sample[2]):
            assert all(x['images'][k]==y['images'][k] for k in ('real','legacy'))
    allrows=[r[-1] for r in loaded]
    groups={}
    for units in zip(*allrows):
        r=units[0]
        assert all(all(x[k]==r[k] for k in ('raw','pair','actor','n')) for x in units)
        for k in ('residual','mae'):
            assert all(x[k][:2]==r[k][:2] for x in units)
        row={k:r[k] for k in ('raw','pair','actor','n')}
        for k in ('residual','mae','px'):
            if r[k] is None:assert all(x[k] is None for x in units);row[k]=None
            else:row[k]=[r[k][0]]+[x[k][-1] for x in units]
        actor=r['actor'];grp='static' if actor=='static' else 'vehicle'
        for key in {grp,grp+'_'+r['pair'],actor}|({'without_a19'} if actor!='a19' and grp=='vehicle' else set()):
            groups.setdefault(key,[]).append(row)
    out={}
    for tag,rows in sorted(groups.items()):
        q={k:np.array([r[k] for r in rows]).mean(0).tolist() for k in ('mae','residual')}
        tests=[r['px'] for r in rows if r['px'] is not None];ok=[a for a in tests if all(x is not None for x in a)]
        out[tag]=dict(samples=len(rows),points=sum(r['n'] for r in rows),**q,eligible=len(tests),common=len(ok),
            success=[sum(x[i] is not None for x in tests) for i in range(len(labels)+1)],
            px=np.mean(ok,0).tolist() if ok else None,p95=np.percentile(ok,95,axis=0).tolist() if ok else None)
    v=out['vehicle']
    assert v['samples']==54 and v['eligible']==48 and v['success'][:3]==[46,17,17]
    visual={cam:{key:[a[0]['visual'][cam][key]['mean'][-1] for a in loaded] for key in pair.METRICS} for cam in ['all',*s.m.CAM.values()]}
    o=read(A/'records/omni.json')
    assert o['source']==sha(A/'omni.py')
    for c in ['all',*s.m.CAM.values()]:
        entry=o['five']['visual'][c]
        for k in ('psnr','ssim'):
            a=entry[k][:3]
            for t,b in zip(loaded[:3],a):
                selected=[x[k][-1] for x in t[3] if x['raw'] in [4,39,119,134,194] and (c=='all' or x['camera']==c)]
                assert np.isclose(np.mean(selected),b,rtol=0,atol=2.e-6),(c,k,b,np.mean(selected))
    src=dict(scores=[sha(d/'summary.json') for d in dirs],omni=sha(A/'records/omni.json'),source=sha(Path(__file__)))
    save(A/'records'/('intersection_depth.json' if median else 'intersection.json'),dict(sources=src,labels=['real']+labels,visual_labels=labels,
        interpretation='Same 39 times, 117 views. OmniRe fits all views. Coverage among eligible. Offset and P95 require simultaneous registration success including real.',
        visual=visual,groups=out))
    print(visual['all'],v)
if __name__=='__main__':
    import sys
    run('--median' in sys.argv)

