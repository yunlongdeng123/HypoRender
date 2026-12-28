"""Apply independent TOP first-return support and road-height checks to original seeds.
No access to model outputs. Rows with ambiguous capture times stay excluded.
"""
from initial import *
import resource
def main():
    t=time.time()
    z=np.load(O/'seeds.npz')
    ids,raw,road,pole,sem,unique=[z[k] for k in ('ids','raw','road_core','pole','sem','unique')]
    idx=np.where(((sem==0)|pole)&unique)[0]
    meta=read(M/'sweeps.json')
    assert [k['raw'] for k in meta['frames']]==train
    pos=z['xyz'][idx]-meta['anchor']
    n=len(pos)
    xy=np.full((len(train),n),np.nan,dtype='f')
    hit=np.zeros_like(xy,dtype='?')
    col=np.zeros_like(xy,dtype='?')
    weak=np.zeros_like(xy,dtype='?')
    org=[]
    for ti,r in enumerate(meta['frames']):
        i=r['raw']
        file=M/'top'/f'{i:03}.npz'
        assert sha(file)==r['sha']
        with np.load(file) as s:
            o=s['origin'].astype(float);d=s['unit'].astype(float)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            primary,sec=s['r'],s['r2']
            allow=s['allow']
            org.append(o.mean(0))
        first=o+primary[:,None]*d
        ends=np.concatenate([first[primary>0],(o+sec[:,None]*d)[sec>0]])
        tree=cKDTree(ends)
        D=tree.query(pos,k=1,distance_upper_bound=.15,workers=2)[0]
        hit[ti]=D<=.12
        weak[ti]=D<=.15
        del tree
        tree=cKDTree(ends/[1,1,3])
        col[ti]=tree.query(pos/[1,1,3],k=1,distance_upper_bound=.12,workers=2)[0]<=.12
        del tree
        returns=first[allow]
        tree=cKDTree(returns[:,:2])
        D,I=tree.query(pos[:,:2],k=3,distance_upper_bound=.2,workers=2)
        enough=D[:,2]<=.2
        Z=returns[I[enough],2]
        dz=pos[enough,2]-np.median(Z,axis=1)
        dz[Z.max(1)-Z.min(1)>.08]=np.nan
        xy[ti,enough]=dz
        del tree
        if not ti%20:print(i,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    np.savez(O/'returns.npz',idx=idx,hit=hit,weak=weak,col=col,xy=xy,org=np.array(org))
    print('done',time.time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,n)
if __name__=='__main__':main()

