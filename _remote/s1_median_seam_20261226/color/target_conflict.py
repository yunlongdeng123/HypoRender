"""Conflict between two real targets for one shared color.
Denoising or training a model is outside this diagnostic. No image or tensor is emitted.
"""
from fit_color import *
sys.path.insert(0,str(K.parent/'seam'))
import seam as sm
def inverse(rgb,w):
    # Positive branch of y=x+w*x*(1-x) on [0,1]; here all fitted slopes are strictly positive.
    y=rgb.astype(float)/255.
    assert abs(w).max()<1
    x=2*y/(1+w+np.sqrt((1+w)**2-4*w*y))
    assert np.max(abs(x+w*x*(1.-x)-y))<1.e-12
    return x*255.
def metric(rows,k):
    a=np.asarray([r[k] for r in rows])
    d=a[:,1]-a[:,0]
    return dict(n=len(rows),mean=a.mean(0).tolist(),change=d.mean(),lower=int((d<0).sum()),ci=m.interval(rows,d))
def run():
    path=K/'fit_gt.json';fitdata=read(path)
    assert fitdata['fit_gt_only'] and fitdata['fit_raw']==list(train) and fitdata['code']==sha(K/'fit_color.py')
    weight=np.array(fitdata['models']['paired_real'])
    rows=[];sky=[]
    for i in test:
        gt={k:real(i,c) for k,c in m.CAM.items()}
        ims={k:canvas(im) for k,im in gt.items()}
        canon={k:inverse(im,weight[k-1])@LUMA for k,im in gt.items()}
        d={k:sm.source(sm.V[i,k]) for k in sm.CAM}
        ray=sm.sky_pairs(i,d,[canon])
        if ray:sky.append(dict(raw=i,mae=ray['mae'],signed=ray['signed']))
        for k,pair,p in beams(i):
            a,b=m.interp(ims[1],p[:,:2]),m.interp(ims[k],p[:,2:4])
            before=a-b
            after=inverse(a,weight[0])-inverse(b,weight[k-1])
            for tag in np.unique(p[:,4]):
                sel=p[:,4]==tag
                if sel.sum()<30:continue
                rows.append(dict(raw=i,pair=pair,actor=m.aliases.get(int(tag),'static'),n=int(sel.sum()),
                    mae=[float(abs(q[sel]).mean()) for q in (before,after)],
                    signed=[float((q[sel]@LUMA).mean()) for q in (before,after)]))
    assert len(rows)==127 and len(sky)==39
    sets={'sky_RF':sky}
    for r in rows:
        group='static' if r['actor']=='static' else 'vehicle'
        for k in {group+'_'+r['pair'],r['actor']}:sets.setdefault(k,[]).append(r)
    result=dict(methods=['observed','inverse_response'],source=sha(Path(__file__)),seam_code=sha(Path(sm.__file__)),fit=sha(path),
        protocol='Held real only. Independently invert frozen response on each paired observation. LiDAR RGB sampled by exact bilinear before inversion, signed front minus side. Sky Y computed after inversion on the native physical grid, right minus front. Equal units. No prediction changed.',
        summary={k:{tag:metric(v,tag) for tag in ('mae','signed')} for k,v in sets.items()},rows=rows,sky=sky)
    save(K/'target_conflict.json',result)
    for k in ('static_FR','static_LF','vehicle_FR','vehicle_LF','a3','sky_RF'):
        print(k,result['summary'][k]['mae'])
if __name__=='__main__':run()
