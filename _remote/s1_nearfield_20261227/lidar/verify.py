"""Independent centre trace and support controls, using training times only."""
from score import *

def load(i):
    return np.load(C/f'{i:03}.npz')
def endpoints(i):
    with load(i) as f:
        r=f['r'];sel=r>0
        return f['origin'][sel]+f['unit'][sel]*r[sel,None]
def controls():
    # Select two thin columns in raw040 by XY radius and height continuity.
    p=endpoints(40)
    poles=[]
    for center in [[-10.89,24.03],[10.53,5.49]]:
        pts=p[(np.linalg.norm(p[:,:2]-center,axis=1)<.13)&(abs(p[:,2])<2.6)]
        pts=pts[np.argsort(pts[:,2])]
        assert len(pts)>12 and np.ptp(pts[:,2])>2.2 and np.diff(pts[:,2]).max()<.55
        poles.append(pts[np.linspace(0,len(pts)-1,12).round().astype(int)])
    road=p[(abs(p[:,1])<1.7)&(p[:,0]>5)&(p[:,0]<12)&(abs(p[:,2]+2.00)<.15)]
    assert len(road)>32
    road=road[np.linspace(0,len(road)-1,32).round().astype(int)]
    xyz=np.vstack(poles+[road])
    sig=np.full(len(xyz),.04)
    times=[35,36,37,38,41,42,43,45]
    assert set(times).issubset(TRAIN) and 40 not in times
    v=[]
    for i in times:
        result=scan(C/f'{i:03}.npz',xyz,sig,group(xyz))
        v.append((result[1]>0)|result[2])
    votes=np.stack(v).sum(0)
    rows={}
    for k,s in [('column1',slice(0,12)),('column2',slice(12,24)),('road',slice(24,None))]:
        t=votes[s]
        rows[k]=dict(n=len(t),protected=int((t>0).sum()),veto_frames=pct(t))
    return dict(source=40,support=times,description='Training first returns. Two narrow vertical clusters and a road-height strip. Other training scans only for veto. Shape selection, no semantic truth.',groups=rows)

def trace():
    target=3816516
    with np.load(P) as c:
        j=np.flatnonzero(c['uid']==target)[0]
        point=c['world'][j]-ANCHOR;sig=c['sigma'][j].max()
    with np.load(G/'by_frame.npz') as v:
        assert v['uid'][j]==target
        counts,near,blocked=v['count'][:,j],v['nearest_m'][:,j],v['blocked'][:,j]
    assert not blocked.any()
    witnesses=[]
    # Brute force all valid TOP rays, no spatial pruning, cross-product distance.
    for ii,i in enumerate(TRAIN):
        with load(i) as s:
            o=s['origin'].astype(float);d=s['unit'].astype(float)
            d=d/np.linalg.norm(d,axis=1)[:,None]
            offset=point-o
            radial=np.linalg.norm(np.cross(offset,d),axis=1)
            t=np.sum(offset*d,axis=1)
            r=s['r'];r2=s['r2']
            first=np.minimum(r,np.where(r2>0,r2,np.inf))
            test=(t>=2.5)&(t<=35)&(radial<=.06)&s['allow']&(first>t+.4+2*sig)
            assert test.sum()==counts[ii]
            dis=min(np.linalg.norm((offset-d*a[:,None])[a>0],axis=1).min() for a in (r,r2))
            assert abs(dis-near[ii])<1.e-6
            if not test.any():continue
            k=np.argmin(np.where(test,radial,np.inf))
            witnesses.append(dict(raw=i,beam=int(s['beam'][k]),count=int(test.sum()),distance=float(radial[k]),
                origin_world=(o[k]+ANCHOR).tolist(),direction=d[k].tolist(),along=float(t[k]),first_m=float(first[k])))
    return dict(uid=target,training_times=len(TRAIN),world=(point+ANCHOR).tolist(),counts=int(counts.sum()),
       nearest_m=float(near.min()),frames=len(witnesses),witnesses=witnesses)
if __name__=='__main__':
    data=controls()
    print(data,flush=True)
    proof=trace()
    print(proof['counts'],proof['frames'],proof['nearest_m'],flush=True)
    save(G/'verification.json',dict(script=sha(__file__),score=sha(A/'score.py'),evidence=sha(G/'evidence.npz'),controls=data,trace=proof))
