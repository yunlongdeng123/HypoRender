"""Counterfactual: translate centers at capture and each TOP origin by the same per-time dz=-offset_i.
Do not overwrite any camera/pose/tensor. Score the same centers and beams as cross.py.
"""
from cross import *
def main():
    t=time.time();d=select();g=flags(d)
    meta=read(M/'sweeps.json')
    prev=np.load(O/'cross.npz')
    choose=prev['choose']
    pos=d['xyz'][choose]-meta['anchor']
    raw=d['raw'][choose]
    s=read(ROOT/'space.json')
    offsets=np.zeros(199)
    offsets[train]=[s['offset_m'][str(i)] for i in train]
    assert s['rank']==len(train)-1
    old=prev['count'];org=prev['org']
    pos2=pos.copy()
    pos2[:,2]-=offsets[raw]
    org2=org.copy();org2[:,2]-=offsets[train]
    centers=np.load(O/'seeds.npz')
    unique=centers['unique']
    loc=centers['xyz'][unique]-meta['anchor']
    r=centers['raw'][unique]
    def scales(points,q):
        D=cKDTree(points).query(q,k=4,workers=1)[0]
        assert D[:,0].max()<1e-6
        return np.sqrt((D[:,1:]**2).mean(1))
    sigma0=scales(loc,pos)
    loc[:,2]-=offsets[r]
    sigma1=scales(loc,pos2)
    rows=[];hits=[];hits15=[]
    for j,m in enumerate(meta['frames']):
        i=m['raw'];file=M/'top'/f'{i:03}.npz'
        assert sha(file)==m['sha']
        query=pos2.copy()
        query[:,2]+=offsets[i]
        rows.append(scan(file,query)[0])
        with np.load(file) as a:
            o=a['origin'].astype(float);u=a['unit'].astype(float);u/=np.linalg.norm(u,axis=1,keepdims=True)
            ends=np.concatenate([o[t>0]+u[t>0]*t[t>0,None] for t in (a['r'],a['r2'])])
        dist=cKDTree(ends).query(query,k=1,distance_upper_bound=.15,workers=1)[0]
        hits.append(dist<=.12);hits15.append(dist<=.15)
        if not j%20:print(i,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    valid=abs(np.array(train)[:,None]-raw)>=5
    count=np.where(valid,rows,0)
    near=np.sum(valid&hits,axis=0)
    near15=np.sum(valid&hits15,axis=0)
    np.savez(O/'align.npz',choose=choose,count=count,org2=org2,near=near,near15=near15,sigma0=sigma0,sigma1=sigma1)
    ok0,good0,_,_,_=screen(old,pos,org)
    ok1,good1,_,_,_=screen(count,pos2,org2)
    target=(d['ids'][choose]==394304).argmax()
    out=dict(method='The same 785 centers as cross.json. Preserves ray directions/relative objects, translates beam origins and seeds by negative source-frame offsets (world z). No training touched. Sigma proxies here use only the same 419217 uniquely matched post-filter ordinary seeds, no supplementary points. Offset estimates exclude target 3m and checkerboard holdout. Other rows may contribute to alignment, so also report spatial test subset.',
             target=dict(crossing_beams=[int(a[:,target].sum()) for a in (old,count)],crossing_frames_ge2=[int(x[target]) for x in (good0,good1)],
                         support12=[int(d['near'][choose][target]),int(near[target])],support15=[int(d['near15'][choose][target]),int(near15[target])],
                         sigma_proxy_m=[round(float(x[target]),5) for x in (sigma0,sigma1)]),groups={})
    test=(np.floor(d['xyz'][:,:2]/2).sum(1).astype(int)%2==1)|(np.linalg.norm(d['xyz'][:,:2]-d['xyz'][choose][target,:2],axis=1)<3)
    controls={'road_near':g['road_9x9_abs10cm']&g['road_9x9_supported'],'pole_near':g['strict_pole']&(d['near']>=2)}
    for name,grp in {**controls,'high_and_wide':g['high_and_wide'],'review':g['review'],'review_space_test':g['review']&test,'highwide_space_test':g['high_and_wide']&test}.items():
        k=grp[choose]
        out['groups'][name]=dict(n=int(k.sum()),passed=[int((ok&k).sum()) for ok in (ok0,ok1)],support12_median=[float(np.median(x[k])) for x in (d['near'][choose],near)],sigma_median=[round(float(np.median(x[k])),5) for x in (sigma0,sigma1)],support_ge2=[int((x[k]>=2).sum()) for x in (d['near'][choose],near)])
    print(out)
    save(ROOT/'align.json',out)
if __name__=='__main__':main()
