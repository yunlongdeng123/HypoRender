"""Use 40 disjoint fitting timestamps only. These are not the historical holdouts."""
from fit import *

def check():
    plan=read(REC/'fit.json')
    assert plan['plan']==sha(D/'plan.npz')
    assert set(plan['check_raws'])==set(CHECK) and not set(FIT)&set(CHECK)
    a=f.a
    v=dict(np.load(D/'plan.npz'))
    idx=np.searchsorted(a['ids'],v['parent'])
    assert np.array_equal(a['ids'][idx],v['parent'])
    assert np.array_equal(a['xyz'][idx],v['parent_xyz'])
    orig=(a['xyz'].astype('d'),f.Q*f.sigma[:,None,:],a['opacity'].astype('d'))
    mask=np.ones(len(a['ids']),bool);mask[idx]=False
    ch=[np.concatenate([x[mask],y],0) for x,y in zip(orig,[v['xyz'].reshape(-1,3),
         np.repeat(f.Q[idx],2,axis=0)*v['sigma'].reshape(-1,1,3)/f.scale,v['opacity'].ravel()])]
    def apply(i,k,x):
        mat,_=project(i,k,x[0],x[1])
        buf=np.ascontiguousarray(np.c_[mat[:,:5],x[2],mat[:,5],np.zeros((len(mat),2))],dtype='d')
        out=np.zeros((9,320,480),'d')
        f.fn(len(buf),buf.ctypes.data,out.ctypes.data)
        return 1-np.exp(-out[0])
    rows=[]
    for i in CHECK:
        for k in (1,3):
            body=labels(i,k)
            rr,cc,_=road(i) if k==3 else (np.empty(0,int),np.empty(0,int),None)
            if not body.any() and not len(rr):continue
            core=cv2.erode(body.astype('B'),np.ones((5,5),'B'))>0
            o=np.stack([apply(i,k,c) for c in (orig,ch)])
            rows.append(dict(raw=i,k=k,body=int(core.sum()),hit=(o[:,core]>=.5).sum(1).tolist(),
              mass=o[:,core].sum(1).tolist(),road=len(rr),error=(o[:,rr,cc]>=.5).sum(1).tolist(),road_alpha=o[:,rr,cc].sum(1).tolist()))
    def group(items):
        return {k:np.sum([r[k] for r in items],axis=0).tolist() for k in ['body','hit','mass','road','error','road_alpha']}
    out=group(rows);print(out)
    h=out['hit'];e=out['error']
    allow=bool(e[1]<e[0] and h[1]>=h[0]-.005*out['body'] and out['road_alpha'][1]<out['road_alpha'][0])
    out=dict(summary=out,views=rows,plan=plan['plan'],source=sha(Path(__file__)),reference=PIN,allow_gpu=allow,
        criterion='a3 alone, lower road mass and fewer false hits, body core coverage loss <=0.5 percentage points')
    save(REC/'check.json',out)
    print('allow_GPU',allow)
if __name__=='__main__':check()
