"""Diagnose the a3 road vs vehicle tradeoff without changing masks, positions or the observed depths."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'eval'))
import metrics as m
from metrics import np,read,sha,J
from fixed import save
def joined(fs):
    t=fs[0]['gt']
    def hit(f):
        return (f['alpha']>=.5)&(np.abs(f['z']-t)<=.15+.025*t)
    u,v=[hit(f).all(1) for f in fs]
    assert np.array_equal(t,fs[1]['gt'])
    for k in ('solo_z','solo_alpha'):np.testing.assert_allclose(fs[0][k],fs[1][k],rtol=0,atol=1.e-5)
    def metrics(f,ids):
        def stats(x):
            a=x[ids].astype(float)
            return None if len(a)==0 else dict(mean=a.mean(0).tolist(),median=np.median(a,axis=0).tolist(),mae=np.abs(a).mean(0).tolist())
        delta=f['z']-t;lim=.15+.025*t
        return dict(gt=stats(t),signed=stats(delta),owner=stats(f['owner']),static=stats(f['static']),
            move=stats(f['solo_z']-t),solo_alpha=stats(f['solo_alpha']),alpha=stats(f['alpha']),
            too_near=(delta[ids]<-lim[ids]).sum(0).tolist(),too_far=(delta[ids]>lim[ids]).sum(0).tolist(),
            below=((f['alpha'][ids]<.5).sum(0)).tolist(),solo_both=int(((abs(f['solo_z']-t)<=lim)&(f['solo_alpha']>=.5))[ids].all(1).sum()))
    return {k:dict(n=int(ids.sum()),before=metrics(fs[0],ids),after=metrics(fs[1],ids)) for k,ids in [('total',np.ones(len(u),bool)),('lost',u&~v),('gain',~u&v)]}
def main(tag):
    summary=read(here/(tag+'_score.json'))
    if not summary['complete']:return
    p=Path(summary['location']);key='069_FR_a3'
    base=J/'coord/eval/Z05' if tag=='Z05' else J/'scale_z'/str(int(tag[1:])*1000)/'eval'
    fs=[m.zfields(t/'rays',key,3) for t in [base,p]]
    v=joined(fs)
    for k,q in v.items():
        if q['n']:
            print(k,q['n'],[x['signed']['mae'] for x in [q['before'],q['after']]],q['after']['too_far'],q['after']['too_near'],q['after']['solo_both'])
    save(here/(tag+'_a3.json'),dict(name=key,source=sha(__file__),score=sha(here/(tag+'_score.json')),groups=v))
if __name__=='__main__':main(sys.argv[1])
