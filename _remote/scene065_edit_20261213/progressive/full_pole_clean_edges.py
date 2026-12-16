"""Read-only diagnostics on 01 vs 02. The edge audit is the original
gradient-based test. The band test measures dark halos against the local
sky in sufficiently flat rows, without treating changed views as RGB truth.
"""
from pathlib import Path
import numpy as np
from full_pole_edges import evaluate
from full_pole_eval import (OUT as BEFORE, HERE, CASES, FIT_SHA, read, sha, inputs,
                            pixel, g, require, save, a)
from full_pole_clean_eval import OUT


def band_audit(case,old,new):
    rows0=read(old['path'],old['sha256'])['rows']
    rows1=read(new['path'],new['sha256'])['rows']
    _,d,c,s,f,_=inputs(case)
    fit=read(HERE/'lateral_surface01/review.json',FIT_SHA)['pole']['fit']
    samples=[]
    for r0,r in zip(rows0,rows1):
        i=r['raw']
        require(r0['raw']==i and r0['original_sha256']==r['original_sha256'],'frame ID')
        if not r['changed']:
            require(r0['sha256']==r['sha256'],'unexpected edit outside original frames')
            continue
        geom=g.project(d[i],fit)
        native=pixel(c[i])
        qwen=pixel(s[i]['source'])
        original=pixel(f[i])
        p0,p1=pixel(r0),pixel(r)
        def right(image,generated):
            x,w,_=g.measure(image,geom,generated)
            return x+.5*w
        target=.72*right(native,False)+.28*right(qwen,False)
        old_edge=right(original,True)
        limit=np.maximum(target,old_edge)+18
        horizon=g.Y<.30*len(g.Y)
        for pos,label,lo,hi in [(target,'target_flank',2,9),(old_edge,'old_flank',0,11)]:
            ref=limit[:,None]+np.arange(0,9)
            probe=pos[:,None]+np.arange(lo,hi)
            ok=horizon & (ref[:,-1]<831) & (probe[:,0]>=target+2) & (probe[:,0]>=0)
            # Exclude wires and textured regions by checking the two independent anchors.
            for img in [native,qwen]:
                patch=g.sample(img,ref).astype('f')
                ok &= (np.ptp(patch,axis=1).max(1)<12)&((patch[:,:,2]-patch[:,:,0]).mean(1)>47)
            if ok.sum()<20:
                continue
            sample=dict(raw=i,band=label,n=int(ok.sum()))
            for name,img in [('first',p0),('clean',p1)]:
                luma=g.sample(img,probe).mean(2)
                sky=g.sample(img,ref).mean((1,2))
                deficit=(sky[:,None]-luma)[ok]
                sample[name]=dict(worst_column_median=a.rnd(np.max(np.median(deficit,axis=0)).clip(0)),
                                  mean_deficit=a.rnd(np.mean(np.maximum(0,deficit))))
            samples.append(sample)
    return samples


if __name__=='__main__':
    h=sha(OUT/'full.json')
    prior=sha(BEFORE/'full.json')
    results=read(OUT/'full.json',h)['results']
    old=read(BEFORE/'full.json',prior)['results']
    dest=OUT/'edges.json'
    stats={}
    for case in CASES:
        stats[case]=evaluate(case,results[case])
        stats[case]['sky_bands']=band_audit(case,old[case],results[case])
        print(case,stats[case]['mean'],[s for s in stats[case]['sky_bands'] if s['raw']==58])
    save(dest,dict(full_sha256=h,prior_sha256=prior,code=sha(Path(__file__)),
                   gradient_script=sha(HERE/'full_pole_edges.py'),
                   method='Opposing Sobel edges. Sky deficits in RGB levels relative to local exterior. No cross-time sampling.',
                   results=stats))
    print(dest,sha(dest))
