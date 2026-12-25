"""Stratify fixed held sites and probe local alignment and actor-deletion leakage."""
import cv2
import numpy as np
from pathlib import Path
cv2.setNumThreads(1)
def norm(z):return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-9)

def stratify(h,table,added,near,far,parallax):
    err=np.stack([abs(table[:,6:9]-table[:,k:k+3]).mean(1) for k in [9,12]],1)
    t,x,y=table[:,:3].astype(int).T
    is_a3=np.zeros(len(t),bool)
    for i in np.unique(t):
        s=t==i
        is_a3[s]=h.g.support(h.g.V[i,h.g.CAM[3]],'instance')[y[s],x[s]]==4
    left=added-near-far
    assert np.all(left>=0)
    tests=dict(also_left=left>0,no_match=added==0,near=near>0,near_only=(near>0)&(far==0),far_only=(near==0)&(left==0)&(far>0),
               far3_only=(near==0)&(left==0)&(far>=3),far3_angle_only=(near==0)&(left==0)&(parallax>=3),all=added>=0)
    out={}
    for k,b in tests.items():
        for owner,test in [('a3',is_a3),('others',~is_a3),('any',np.ones_like(b))]:
            sel=b&test
            r=[dict(raw=int(i),n=int((sel&(t==i)).sum()),value=err[sel&(t==i)].mean(0)) for i in np.unique(t[sel])]
            use=[q for q in r if q['n']>=30]
            u=dict(sites=int(sel.sum()),frames=len(r),frames30=len(use),n30=sum(q['n'] for q in use))
            if sel.any():u['pooled']=err[sel].mean(0).tolist()
            if use:
                a=np.array([z['value'] for z in use])
                u.update(mean=a.mean(0).tolist(),ci=h.m.interval(use,a[:,1]-a[:,0]))
            out[k+'_'+owner]=u
    assert out['all_any']['sites']==60819
    return out

def shift(a,b,x,y):
    def one(u,v,i,j):
        patch=u[j-5:j+6,i-5:i+6]
        win=v[j-9:j+10,i-9:i+10]
        if patch.std()<5:return
        s=cv2.matchTemplate(win,patch,cv2.TM_CCOEFF_NORMED)
        v0,yx=cv2.minMaxLoc(s)[1::2]
        u,w=yx
        if v0<.65 or u in (0,8) or w in (0,8):return
        return u-4,w-4
    d=one(a,b,x,y)
    if d is None:return
    i,j=d
    r=one(b,a,x+i,y+j)
    if r is None or np.hypot(i+r[0],j+r[1])>1:return
    return float(np.hypot(i,j))

def detail(i,mask,v,images,h,folders):
    # Texture threshold and grid locations fixed from the real image alone.
    gray=[cv2.cvtColor(np.ascontiguousarray(x),cv2.COLOR_RGB2GRAY) for x in images]
    centers=cv2.erode(mask.astype('B'),np.ones((11,11),'B'),borderType=0,borderValue=0)
    points=[]
    for y in range(16,304,5):
        for x in range(16,464,5):
            if not centers[y,x] or gray[0][y-5:y+6,x-5:x+6].std()<5:continue
            points.append([shift(gray[0],b,x,y) for b in gray[1:]])
    out={'raw':int(i),'px':points,'n':len(points)}
    delete=folders[1].parent/'delete'/f'{i:03d}_{h.g.CAM[3]}.png'
    if delete.exists():
        row=next(z for z in h.read(folders[1].parent/'manifest.json')['views'] if z['raw']==i and z['camera']==h.g.CAM[3])
        assert h.sha(delete)==row['delete_a3']['sha256']
        edit=h.png(delete)
        diff=np.abs(images[2].astype('d')-edit).mean(2)
        o=h.g.support(v,'instance')
        vehicle=h.masks(v)[2]
        out['delete']={}
        for key,sel in [('added',mask),('a3_road',mask&(o==4)),('a3_vehicle',vehicle&(o==4)),('other_vehicles',vehicle&(o!=4))]:
            out['delete'][key]=dict(n=int(sel.sum()))
            if sel.any():
                out['delete'][key].update(mae=float(diff[sel].mean()),changed5=float((diff[sel]>5).mean()))
    return out

def align_summary(details,h):
    elig=sum(d['n'] for d in details)
    matched=[sum(p[j] is not None for d in details for p in d['px']) for j in [0,1]]
    both=[p for d in details for p in d['px'] if None not in p]
    byframe=[dict(raw=d['raw'],mean=np.mean([p for p in d['px'] if None not in p],axis=0)) for d in details if any(None not in p for p in d['px'])]
    result=dict(eligible=elig,matched=matched,common=len(both),frames=len(byframe))
    if both:
        vals=np.array([r['mean'] for r in byframe])
        result.update(pooled=np.mean(both,axis=0).tolist(),p95=np.percentile(both,95,axis=0).tolist(),mean=vals.mean(0).tolist(),ci=h.m.interval(byframe,vals[:,1]-vals[:,0]))
    result['delete']=[dict(raw=d['raw'],**d['delete']) for d in details if 'delete' in d]
    return result
