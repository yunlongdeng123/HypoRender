"""Is scene-averaged camera response enough to reduce the within-camera excess jump?"""
from fit_color import *
sys.path.insert(0,str(K.parent/'seam'))
import seam as sm
def seam_profile(name):
    entry=K/('fit_'+name+'.json')
    fitted=read(entry)
    assert fitted['code']==sha(K/'fit_color.py') and fitted['fit_raw']==list(train)
    weights={tag:np.asarray(w) for tag,w in fitted['models'].items()}
    files,_=sm.holdout(sm.BASE,True)
    prior=read(sm.HERE/'baseline.json')
    assert sm.sha(sm.__file__)==prior['source']
    seq={};pairs=[]
    for i in sm.HELD:
        data={k:sm.source(sm.V[i,k]) for k in sm.CAM}
        raw={k:bench.png(files[i,c]) for k,c in sm.CAM.items()}
        render=[{k:sm.luma(x[:,:,::-1]) for k,x in raw.items()}]
        for w in weights.values():
            render.append({k:sm.luma(apply(x,w[k-1])[:,:,::-1]) for k,x in raw.items()})
        for k,j,tag in [(3,1,'R_to_F'),(1,3,'F_to_R')]:
            for kind in ('sky','road'):
                d=sm.strips(i,k,j,data,kind,[u[k] for u in render])
                if d:seq.setdefault(tag+'_'+kind,[]).append(d)
        gap=sm.sky_pairs(i,data,render)
        if gap:pairs.append(gap)
    summary={}
    for tag,rows in seq.items():
        q=sm.summary(rows)
        for stat in ('signed_effect','abs_effect','boundary','abs_boundary'):
            assert np.allclose(q[stat][:2],prior['stats'][tag][stat],atol=1.e-7)
        q['paired_ci95']=[m.interval(rows,a) for a in
            (np.asarray([v['signed_effect'][2:] for v in rows])-np.asarray([v['signed_effect'][1:2] for v in rows])).T]
        summary[tag]=q
        print(tag,q['n'],q['signed_effect'],q['abs_effect'],q['paired_ci95'])
    gap={key:sm.mean(pairs,key) for key in ('signed','mae','residual')}
    print('sky pairs',len(pairs),gap)
    out=dict(methods=['real','baseline',*weights.keys()],sky_pairs=gap,sky_n=len(pairs),stats=summary,
        source=sha(Path(__file__)),fit=sha(entry),reference=sha(sm.HERE/'baseline.json'),
        definitions=prior['definitions'],rows={tag:[{k:v for k,v in r.items() if k in ('raw','rows','boundary','signed_effect','abs_effect')} for r in rows] for tag,rows in seq.items()})
    save(K/('seam_'+name+'.json'),out)
if __name__=='__main__':seam_profile(sys.argv[1])
