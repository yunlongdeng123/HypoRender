"""Pair true positive vehicle returns, including those lost by either method."""
import paired as p
from pathlib import Path
import numpy as np
m=p.m

def evaluate(log_a,log_b,prep):
    parts=[]
    per_frame=[]
    for i in m.FOUR:
        pair=np.empty((2,2),object)
        pair=[[m.load(i,c,prep,[q]) for c in (1,3)] for q in [log_a,log_b]]
        stats=[]
        for views in pair:
            rays=[]
            for v in views:
                u,w,z,beam=v['common'].T
                idx=w.astype(int),u.astype(int)
                fg=np.isin(v['sem'],range(13,19))&(v['o']==4)&v['valid']
                dist=m.cv2.distanceTransform(fg.astype('B'),m.cv2.DIST_L2,m.cv2.DIST_MASK_PRECISE)
                rays.append(np.stack([v['a3'][idx],v['a3z'][idx]-z,.15+.025*z,dist[idx],v['depth'][idx]-z,
                    v['static_z'][idx]-z,beam]))
            stats.append(np.stack(rays))
        x=np.stack(stats)
        assert np.all(x[:,:,6]==x[0,0,6])
        parts.append(x)
        per_frame.append(dict(raw=i,**report(x)))
    return dict(views=per_frame,total=report(np.concatenate(parts,axis=-1)))
def report(x):
    a=x[:,:,0];err=x[:,:,1];tol=x[:,:,2];fine=abs(err)<=tol
    ok=a>=.5
    both=ok.all(1)
    close=both&fine.all(1)
    gone=both[0]&~both[1]
    fail=close[0]&~close[1]
    better=~close[0]&close[1]
    shared=both.all(0)
    def sub(mask):
        o=dict(n=int(mask.sum()))
        if mask.any():
            o.update(near_boundary=int((x[0,:,3][:,mask].min(0)<3).sum()),
                front_mass=a[:,0,mask].mean(1).tolist(),right_mass=a[:,1,mask].mean(1).tolist(),
                front_err=err[:,0,mask].mean(1).tolist(),right_err=err[:,1,mask].mean(1).tolist(),
                front_lost=int((mask&ok[0,0]&~ok[1,0]).sum()),right_lost=int((mask&ok[0,1]&~ok[1,1]).sum()),
                far=(mask[None]&~fine[1]&(err[1]>0)).sum(1).tolist(),
                near=(mask[None]&~fine[1]&(err[1]<0)).sum(1).tolist())
        return o
    return dict(count=x.shape[-1],both=both.sum(1).tolist(),close=close.sum(1).tolist(),
             lost=sub(gone),gained=sub(~both[0]&both[1]),lost_close=sub(fail),new_close=sub(better),
             same_lost_close=int((fail&gone).sum()),depth_mae=np.abs(err[:,:,shared]).mean(2).tolist(),
             all_render_mae=abs(x[:,:,4]).mean(2).tolist(),
             sensitivity={str(k):((abs(err)<=tol*k).all(1)&shared).sum(1).tolist() for k in [.8,1.,1.2,1.5,2.]})
if __name__=='__main__':
    prep,logs,_=p.inputs(False)
    out=evaluate(*logs,prep)
    out['source']=m.sha(Path(__file__))
    m.save(p.HERE/'records/diagnosis.json',out)
    for r in out['views']:print(r['raw'],r['both'],r['close'],r['lost']['n'],r['lost_close']['n'],r['new_close']['n'])
    print(out['total'])
