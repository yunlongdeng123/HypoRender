"""Spatially split TOP height-difference diagnostic. No edits to poses or initial positions.
Construct anchor set exclusively from the training split. Ground proxies only. Uses nonadjacent scan pairs, no interpolation.
"""
from audit import *
def reject_boxes(p,ego,boxes):
    points=(p-ego[:3,3])@ego[:3,:3]
    reject=np.zeros(len(points),bool)
    for x,y,z,h,l,w,b,speed in boxes:
        a=points[:,0]-x;c=points[:,1]-y
        co=np.cos(h);si=np.sin(h)
        m=.55+.1*speed
        reject|=(np.abs(a*co+c*si)<l/2+m)&(np.abs(c*co-a*si)<w/2+m)&(np.abs(points[:,2]-z)<b/2+.4)
    return reject
def quant(a):
    return np.quantile(a,[.1,.5,.9]).round(5).tolist() if len(a) else None
def main():
    t=time.time()
    d=select();g=flags(d)
    ix=g['road_9x9']&~d['pole']
    q=d['xyz'][ix];raw=d['raw'][ix]
    Z=np.load(O/'returns.npz')['xy'][:,ix].copy()
    orig=Z.copy()
    meta=read(M/'sweeps.json')
    for j,f in enumerate(train):
        file=M/'top'/f'{f:03}.npz'
        assert sha(file)==meta['frames'][j]['sha']
        k=np.flatnonzero(np.isfinite(Z[j]))
        pts=q[k]-meta['anchor']
        pts[:,2]-=Z[j,k]
        with np.load(file) as a:
            drop=reject_boxes(pts,a['ego'],a['boxes'])
        Z[j,k[drop]]=np.nan
    print('OBB',np.isfinite(orig).sum(),np.isfinite(Z).sum(),time.time()-t,flush=True)
    # Reference fold excludes the entire problem neighbourhood and half the remaining 2 m tiles.
    key=np.where(d['ids'][ix]==394304)[0][0]
    target=q[key]
    tiles=np.floor(q[:,:2]/2).astype(int)
    test=(tiles.sum(1)%2==1)|(np.linalg.norm(q[:,:2]-target[:2],axis=1)<3)
    cells=np.unique(np.floor(q[:,:2]).astype(int),axis=0,return_inverse=True)[1]
    pairs=[(1,6),(1,16),(1,26),(1,30),(1,33),(1,58),(1,70),(1,103),(16,30),(20,40),(50,80),(120,150)]
    allpairs=sorted(set(pairs+[(i,i+h) for i in train for h in [5,7,10,15,20,30,40,50,60,75,90,105] if i+h in train]))
    def examples(z,i,j):
        diff=z[train.index(j)]-z[train.index(i)]
        ks=np.flatnonzero(np.isfinite(diff)&(raw!=i)&(raw!=j))
        return ks,diff[ks]
    def table(z):
        out={}
        for i,j in pairs:
            ks,diff=examples(z,i,j)
            if not len(ks):continue
            out[str(i)+'_'+str(j)]=dict(n=int(len(ks)),cells=int(len(np.unique(cells[ks]))),extent=np.ptp(q[ks,:2],axis=0).round(3).tolist(),q10_50_90_m=quant(diff))
        return out
    out={'method':'dz_ij=worldZ_i-worldZ_j. Positive means later TOP returns are lower. 20 cm radius XY; 3 nearest first returns, <=8 cm spread per time. Seed capture cannot equal either scan. Expanded object masks exclude moving and parked boxes approximate per-anchor. 2 m checkerboard tiles + 3 m target neighborhood excluded from fit. Equal-weight frame-pair medians. Offset reference raw030 arbitrary. Scores below evaluate other positions within same training scans, not heldout camera time or pose ground truth.',
         'anchors':len(q),'test':int(test.sum()),'all':table(orig),'masked':table(Z),'masked_returns':int((np.isfinite(orig)&~np.isfinite(Z)).sum())}
    A=[];b=[];items=[]
    for i,j in allpairs:
        ks,diff=examples(Z,i,j)
        tr=~test[ks]
        if tr.sum()<6 or len(np.unique(cells[ks[tr]]))<3: continue
        m=np.zeros(len(train));m[train.index(i)]=1;m[train.index(j)]=-1
        A.append(m);b.append(np.median(diff[tr]))
        items.append((i,j))
    x,_,rank,_=np.linalg.lstsq(A,b,rcond=None)
    assert rank==len(train)-1
    x-=x[train.index(30)]
    print('rank',rank,len(A),[(f,round(float(x[train.index(f)]),3)) for f in [0,1,5,10,20,30,40,50,60,80,100,120,150,198]],flush=True)
    out['rank']=int(rank)
    out['offset_m']={str(i):round(float(xx),5) for i,xx in zip(train,x)}
    edges=[]
    for (i,j),fit in zip(items,np.asarray(A)@x):
        ks,diff=examples(Z,i,j);te=test[ks]
        if te.sum()<6 or len(np.unique(cells[ks[te]]))<3: continue
        m=diff[te];a=abs(m);b=abs(m-fit)
        edges.append([i,j,len(m),np.median(a),np.median(b),np.mean(a),np.mean(b),np.quantile(a,.9),np.quantile(b,.9)])
    arr=np.array(edges)
    out['test_results']={}
    for name,k in {'early':arr[:,0]<55,'late':arr[:,0]>=100,'mid':(arr[:,0]>=55)&(arr[:,0]<100),'all':np.ones(len(arr),bool)}.items():
        a=arr[k]
        row=dict(pairs=len(a),anchor_observations=int(a[:,2].sum()),median_pair_mae_m=np.median(a[:,5:7],axis=0).round(5).tolist(),
                 mean_pair_mae_m=np.mean(a[:,5:7],axis=0).round(5).tolist(),median_pair_p90_m=np.median(a[:,7:9],axis=0).round(5).tolist(),
                 improved_pairs=int((a[:,5]>a[:,6]).sum()))
        print(name,row)
        out['test_results'][name]=row
    out['target']={str(k):[round(float(v),5),round(float(v-x[train.index(1)]+x[j]),5)] for j,(k,v) in enumerate(zip(train,Z[:,key])) if np.isfinite(v)}
    print(out['target'])
    save(ROOT/'space.json',out)
if __name__=='__main__':main()
