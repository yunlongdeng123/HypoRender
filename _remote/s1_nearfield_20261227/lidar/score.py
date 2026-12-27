"""Evaluate static candidate centres against training-only Waymo TOP rays, in metres.
No learned parameters, RGB/labels from held-out times, or Gaussian visibility used.
"""
from extract import *
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

P=G.parent/'candidates.npz'
def slabs(origins,directions,ego,boxes):
    # Stop each segment at the first expanded labelled object, even if
    # a sparse return happens to have been observed beyond that object.
    org=(origins-ego[:3,3])@ego[:3,:3]
    vec=directions@ego[:3,:3]
    depth=np.full(len(origins),np.inf)
    for x,y,z,h,l,w,b,speed in boxes:
        c,s=np.cos(h),np.sin(h)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        a=(org-[x,y,z])@rot
        d=vec@rot
        half=np.array([l,w,b])*.5+np.array([.35+.1*speed,.35+.1*speed,.25])
        d=np.where(abs(d)<1e-12,1e-12,d)
        ta=(-half-a)/d
        tb=(half-a)/d
        lo=np.maximum(0,np.minimum(ta,tb).max(1))
        hi=np.maximum(ta,tb).min(1)
        depth=np.where((hi>=lo)&(lo<depth),lo,depth)
    return depth
def test_slabs():
    v=np.array([[1,0,0],[-1,0,0],[1,0,0],[1,0,0],[1,0,0]],float)
    o=np.array([[0,0,0],[0,0,0],[0,3,0],[5,0,0],[0,0,2]],float)
    b=[[5,0,0,np.pi/2,4,2,2,0]]
    assert np.allclose(slabs(o,v,np.eye(4),b),[3.65,np.inf,np.inf,0,np.inf])

def group(pos):
    # Only a conservative broad phase. Exact point-to-segment tests follow.
    keys=np.floor(pos/.65).astype(int)
    keys,idx=np.unique(keys,axis=0,return_inverse=True)
    out=[]
    for k in range(len(keys)):
        rows=np.where(idx==k)[0];p=pos[rows]
        ctr=(p.max(0)+p.min(0))*.5
        radius=np.linalg.norm(p-ctr,axis=1).max()+.11
        out.append((rows,ctr,radius))
    return out

def scan(path,pos,sig,groups):
    with np.load(path,allow_pickle=False) as f:
        o=f['origin'].astype(float); d=f['unit'].astype(float)
        first=f['r'];second=f['r2'];beam=f['beam'];ego=f['ego'];boxes=f['boxes']
        allow=f['allow']
    # Any actual return can veto. Invalid or NLZ rays cannot contribute free space.
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    rr=np.where(second>0,np.minimum(first,second),first)
    rr=np.where(allow,rr,0.)
    n=len(pos)
    endpoints=np.concatenate([(o[r>0]+d[r>0]*r[r>0,None]) for r in [first,second]])
    tree=cKDTree(endpoints)
    near,ind=tree.query(pos,k=1)
    veto=tree.query_ball_point(pos,.15+3*sig,return_length=True)
    # A column veto also protects a thin vertical structure lacking a return at the centre height.
    close=endpoints
    col=(cKDTree(close/[1.,1.,3.]).query(pos/[1.,1.,3.],k=1)[0]<=.12+2*sig)
    selected=[]
    hit=np.zeros(len(o),bool)
    for idx,q,radius in groups:
        rel=q-o
        z=np.einsum('ij,ij->i',rel,d)
        mask=(z>=2.5-radius)&(z<=35+radius)&(rr>=z+.4-radius)
        k=np.flatnonzero(mask)
        if not len(k):continue
        k=k[np.einsum('ij,ij->i',rel[k],rel[k])-z[k]**2<=radius**2]
        if not len(k):continue
        hit[k]=True
        selected.append((idx,k))
    limit=np.full(len(o),np.inf)
    if hit.any():limit[hit]=slabs(o[hit],d[hit],ego,boxes)
    result=np.zeros((n,4),int)
    closest=np.full(n,np.inf)
    witness=np.full(n,-1,int)
    for idx,k in selected:
        for ks in (k[j:j+512] for j in range(0,len(k),512)):
            oo=o[ks];dd=d[ks]
            longitudinal=(pos[idx]@dd.T)-np.einsum('ij,ij->i',oo,dd)
            radial2=(np.einsum('ij,ij->i',oo,oo)+np.square(pos[idx]).sum(1)[:,None]
                     -2*(pos[idx]@oo.T)-longitudinal**2)
            margin=.4+2*sig[idx,None]
            support=(longitudinal>=2.5)&(longitudinal<=35)&(longitudinal+margin<rr[ks])
            usable=support&(longitudinal+margin<limit[ks])
            result[idx,0]+=np.count_nonzero(usable&(radial2<=.04**2),1)
            result[idx,1]+=np.count_nonzero(usable&(radial2<=.06**2),1)
            result[idx,2]+=np.count_nonzero(usable&(radial2<=.08**2),1)
            result[idx,3]+=np.count_nonzero(support&(~usable)&(radial2<=.06**2),1)
            val=np.where(usable,radial2,np.inf)
            jj=val.argmin(axis=1)
            best=val[np.arange(len(jj)),jj]
            use=best<closest[idx]
            closest[idx[use]]=best[use]
            witness[idx[use]]=beam[ks[jj[use]]]
    return result,veto,col,near,o.mean(0),witness,np.sqrt(np.maximum(0,closest))

def screen(counts,pos,origins):
    good=counts>=2
    # Deduplicate repeated LiDAR poses when the vehicle is stopped.
    blocks=np.floor(origins/.5).astype(int)
    spread=np.zeros(len(pos));angle=np.zeros(len(pos));bins=np.zeros(len(pos),int)
    for j,q in enumerate(pos):
        o=origins[good[:,j]]
        if len(o)<2:continue
        bins[j]=len(np.unique(blocks[good[:,j]],axis=0))
        spread[j]=pdist(o).max()
        vec=(o-q)/np.linalg.norm(o-q,axis=1,keepdims=True)
        angle[j]=np.degrees(2*np.arcsin(min(1.,pdist(vec).max()/2)))
    ok=(good.sum(0)>=4)&(counts.sum(0)>=12)&(spread>=3.)&(bins>=3)&(angle>=15)
    return ok,good.sum(0),spread,angle,bins
def pct(a):
    return np.percentile(a,[0,25,50,75,100]).tolist() if len(a) else []
def main():
    assert not Path('/dev/nvidia0').exists()
    test_slabs()
    start=time.monotonic()
    with np.load(P,allow_pickle=False) as f:
        uid=f['uid'];pos=f['world'].astype(float)-ANCHOR;sig=f['sigma'].max(1).astype(float)
    assert len(np.unique(uid))==len(pos) and np.isfinite(pos).all() and np.isfinite(sig).all() and (sig>0).all()
    cache=read(G/'sweeps.json')
    assert cache['source']==SOURCE and cache['extract']==sha(A/'extract.py') and cache['anchor']==ANCHOR.tolist()
    assert [r['raw'] for r in cache['frames']]==TRAIN
    groups=group(pos)
    shots=[]
    for r in cache['frames']:
        i=r['raw']
        f=C/f'{i:03}.npz'
        assert sha(f)==r['sha']
        shots.append(scan(f,pos,sig,groups))
        if i%20==0:print('frames',i,round(time.monotonic()-start,1),flush=True)
    counts,veto,col,near,origins,witness,perp=map(np.stack,zip(*shots))
    primary=counts[:,:,1]
    ok,good,spread,angle,bins=screen(primary,pos,origins)
    safe=(sig<=.20)&(veto.sum(0)==0)&(~col.any(0))
    remove=safe&ok
    sensitivity={str(cm):safe&screen(counts[:,:,j],pos,origins)[0] for j,cm in enumerate([4,6,8])}
    data=dict(uid=uid,free_frames=(primary>0).sum(0),free_beams=primary.sum(0),veto_frames=(veto>0).sum(0),
        veto_beams=veto.sum(0),nearest_m=near.min(0),nearest_raw=np.asarray(TRAIN)[near.argmin(0)],
        column_veto_frames=col.sum(0),remove=remove,strong_frames=good,spread_m=spread,diversity_deg=angle,
        origin_cells=bins,object_blocked=counts[:,:,3].sum(0),sigma_max_m=sig,remove4=sensitivity['4'],remove8=sensitivity['8'],
        support_clear=safe,free_only=ok,min_perp_m=np.where(perp.min(0)<=.08,perp.min(0),np.nan))
    np.savez(G/'evidence.npz',**data)
    np.savez(G/'by_frame.npz',uid=uid,raw=np.asarray(TRAIN),count=primary,veto=veto,nearest_m=near,blocked=counts[:,:,3],
        witness_beam=np.where(perp<=.08,witness,-1),perp_m=np.where(perp<=.08,perp,np.nan),origin_world=origins+ANCHOR)
    report=dict(candidates=sha(P),source=SOURCE,script=sha(__file__),sweeps=sha(G/'sweeps.json'),evidence=sha(G/'evidence.npz'),
       by_frame=sha(G/'by_frame.npz'),seconds=time.monotonic()-start,total=len(uid),remove=int(remove.sum()),
       policy=dict(sensor='Waymo TOP. Per-beam world pose and first return, also clip to any earlier second return. No missing-beam free votes.',
       split='raw%5 !=4 only, 160 training times. Held-out selection externally supplied for diagnosis.',
       ray='Range along ray 2.5-35 m. Centreline miss <=6 cm. Require 40 cm + twice max sigma remaining before first return and any labelled vehicle/pedestrian/cyclist OBB. Box margin 35 cm + 0.1s speed xy, 25 cm z.',
       diversity='>=12 crossings, >=4 frames with >=2 crossings each, >=3 half-metre sensor cells on these frames, >=3m baseline and >=15 degrees angle using mean per-frame sensor origins.',
       veto='Any TOP return within 15 cm + 3 sigma_max. Also veto within (dx,dy,dz/3) radius 12 cm + 2 sigma_max. Exclude sigma_max >20 cm.',
       sensitivity_cm=[4,6,8],stat='free_beams per Gaussian. Shared rays are counted repeatedly across candidates, never summed as independent observations.'),
       subsets={})
    for fn in sorted((G.parent/'rays').glob('*.npz')):
        with np.load(fn) as f:
            ids=f['uid'];mass=f['mass']
        lookup=dict(zip(uid,range(len(uid))))
        k=np.array([lookup[x] for x in ids])
        y=dict(n=len(k),mass=float(mass.sum()),remove=int(remove[k].sum()),mass_flagged=float(mass[remove[k]].sum()),
            any_veto=int((veto[:,k]>0).any(0).sum()),column=int(col[:,k].any(0).sum()),broad=int((sig[k]>.2).sum()),sufficient=int(ok[k].sum()),
            frames=pct(data['free_frames'][k]),strong=pct(good[k]),beams=pct(data['free_beams'][k]),nearest=pct(data['nearest_m'][k]),
            sensitivity={cm:dict(n=int(keep[k].sum()),mass=float(mass[keep[k]].sum())) for cm,keep in sensitivity.items()})
        report['subsets'][fn.stem]=y
        print(fn.stem,len(k),y['remove'],round(y['mass_flagged'],5),round(y['mass'],5),y['nearest'][2],flush=True)
    save(G/'summary.json',report)
    print('PASS',len(uid),int(remove.sum()),report['seconds'],flush=True)
if __name__=='__main__':main()
