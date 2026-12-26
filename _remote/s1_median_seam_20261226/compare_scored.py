"""Use held-out 117-view scorer without changing the original depth runner or its provenance."""
import score_pair as cp
from score_pair import read,save,sha,Path,W
import sys,json,contextlib,io
A=Path(__file__).resolve().parent
D=W/A.name
def compare(name):
    assert name in ['env','forward','affine','gradient','sky_only','tied','supported','no_diff','median']
    cp.TRIAL=D/('road/score_pred' if name=='median' else 'score_'+name)
    cp.ROOT=D/'paired'/name
    cp.ROOT.mkdir(exist_ok=True,parents=True)
    with contextlib.redirect_stdout(io.StringIO()):
        cp.compare(False)
    p=read(cp.ROOT/'records/pair.json')
    # score_pair is an exact replay of the visibility control's aggregator. Normalize output labels.
    assert p['visual_routes']==['road','visibility']
    p=json.loads(json.dumps(p).replace('visibility',name))
    p['wrapper']=sha(__file__)
    q=read(A/'records/forward_eval.json')
    if name in q['methods']:
        j=q['methods'].index(name)
        for c,o in q['quality'].items():
            assert abs(p['visual'][c]['psnr']['mean'][1]-o['psnr']['mean'][j])<1.e-6
        for k,o in q['groups'].items():
            assert abs(p['groups'][k]['residual']['mean'][-1]-o['mean'][j])<1.e-6
    if name!='median':
        # Raw rows and full time-series stay on SSD with the source pixels.
        for k in ['quality','rows']:del p[k]
        p['groups']={k:p['groups'][k] for k in ['vehicle','static','static_FR','vehicle_FR','vehicle_LF','static_LF','a3_FR','a3','without_a19']}
    save(A/'records'/('pair.json' if name=='median' else 'pair_'+name+'.json'),p)
    print(name,{k:v['mean'] for k,v in p['visual']['all'].items()})
    print(p['groups']['vehicle']['px_pair'])
if __name__=='__main__':
    for name in sys.argv[1:]:compare(name)
