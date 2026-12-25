"""Diagnostic null model: a constant camera response offset estimated from training GT alone."""
from panel import *
index=read(g.D/'motion/index.json')['rows']
def pairs(i):
    with np.load(io.BytesIO(g.check(g.D/f'motion/{i:03d}.npz',index[i]['sha256']))) as z:
        for key,pair in g.SIDES.items():
            p=z[pair]
            if len(p):yield key,pair,p
def target(i,k):
    v=g.V[i,g.CAM[k]]
    return canvas(rgb(v)[:,:,::-1])
def fit():
    gaps={2:[],3:[]}
    for i in range(199):
        if i%5==4:continue
        f=target(i,1)
        for k,pair,p in pairs(i):
            q=p[p[:,4]==0]
            if len(q)>=30:
                gaps[k].append((m.interp(f,q[:,:2])-m.interp(target(i,k),q[:,2:4])).mean(0))
    b={k:np.median(r,0) for k,r in gaps.items()}
    # Per channel zero sum removes the unconstrained common offset.
    f=(b[2]+b[3])/3.
    correction={1:f,2:f-b[2],3:f-b[3]}
    assert np.allclose(sum(correction.values()),0)
    return correction,{g.SIDES[k]:dict(n=len(r),train_median=b[k].tolist(),p10_p90=np.percentile(np.mean(r,1),[10,90]).tolist()) for k,r in gaps.items()}
def metric(rows,key):
    v=np.array([r[key] for r in rows]);d=v[:,1]-v[:,0]
    return dict(n=len(rows),mean=v.mean(0).tolist(),delta=float(d.mean()),lower=int((d<0).sum()),ci=m.interval(rows,d))
def main():
    ct,gaps=fit()
    assert sha(D/'inputs.json')==S['files']['inputs.json']
    saved={(r['raw'],r['camera']):r['images'] for r in read(D/'inputs.json')['rows']}
    assert sha(D/'rows.json')==S['files']['rows.json']
    lookup={(r['raw'],r['pair'],r['actor']):r for r in read(D/'rows.json')}
    rows=[]; images=[]
    for i in HELD:
        ims={}
        for k,c in g.CAM.items():
            info=saved[i,c]
            def get(name):
                r=info[name]
                return cv2.imdecode(np.frombuffer(g.check(r['path'],r['sha256']),np.uint8),1)[:,:,::-1]
            gt=get('real')
            assert np.array_equal(gt,target(i,k))
            fov=get('trial')
            corrected=np.rint(np.clip(fov.astype(float)+ct[k],0,255)).astype('B')
            ims[k]=[gt,fov,corrected]
            images.append(dict(raw=i,camera=c,psnr=[float(-10*np.log10(np.mean((q.astype(float)-gt)**2)/255**2)) for q in ims[k][1:]]))
        for k,pair,p in pairs(i):
            d=np.stack([m.interp(u,p[:,:2])-m.interp(v,p[:,2:4]) for u,v in zip(ims[1],ims[k])],1)
            for own in np.unique(p[:,4]):
                sel=p[:,4]==own
                if sel.sum()<30:continue
                a=g.aliases.get(own,'static')
                val=np.abs(d[sel,1:]-d[sel,:1]).mean((0,2))
                assert abs(val[0]-lookup[i,pair,a]['residual'][-1])<1e-6
                rows.append(dict(raw=i,pair=pair,kind='static' if not own else 'vehicle',actor=a,err=val.tolist()))
    assert len(rows)==127 and len(images)==117
    stats={}
    for kind in ('static','vehicle'):
        for pair in ('LF','FR','all'):
            q=[v for v in rows if v['kind']==kind and (pair=='all' or v['pair']==pair)]
            stats[kind+'_'+pair]=metric(q,'err')
    controls={c:metric([r for r in images if c=='all' or r['camera']==c],'psnr') for c in ['all',*g.CAM.values()]}
    assert abs(controls['all']['mean'][0]-S['visual']['all']['psnr']['mean'][1])<1.e-6
    result=dict(source=sha(Path(__file__)),fit=gaps,offset={g.CAM[k]:v.tolist() for k,v in ct.items()},
        residual=stats,psnr=controls,protocol='FOV 5K predictions. Camera-constant RGB offsets solve train median of per-unit static GT front-side RGB difference with zero channel-wise sum over cameras. No held colors or predictions in fit. Compare FOV vs additive constant, rounded/clipped RGB8. Counterfactual stress test, not a camera calibration or learned scene. No output images saved.')
    save(HERE/'records/response.json',result)
    print(result)
if __name__=='__main__':main()
