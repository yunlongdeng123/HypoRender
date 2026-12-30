"""Candidate for audit only. No optimizer. Neighboring scans, never target scan seeds.
Project motion-compensated points observed in adjacent times. Each neighbor votes
at most once per pixel. Use old 2D foreground in front and gated box votes on sides.
"""
import os,sys,io,hashlib
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from laser import *
from scipy.ndimage import distance_transform_edt
ROOT=M/'fusion'
INDEX=read(M/'laser/index.json')
V=views()
CAL=read(c.D/'calibration.json')
FR=read(c.D/'frames.json')
CAMS_RAW={(r['raw'],r['camera']):r for r in read(c.D/'views.json')}
OBS={}; TRACKS={}
for i,f in enumerate(FR):
    for ob in f['objects']:
        a=TAGS.get(ob['track_id'])
        if a in ACT:
            OBS.setdefault(a,{})[i]=ob
            TRACKS[a]=ob['track_id']
assert len(OBS)==16
AOK=np.isin(np.arange(256),ACT)
@lru_cache(8)
def cloud(i):
    return np.fromfile(c.B/f'velodyne/0065{i:03}.bin',dtype='<f4').reshape(-1,6)[:,:3]
@lru_cache(32)
def local(i,k):
    p=path(i,k)
    assert sha(p)==INDEX['files'][p.name]
    with np.load(p,allow_pickle=False) as f:
        owner=f['ev_track'];ids=f['ev_id']
    out={}
    for a in ACT:
        sel=owner==a
        if sel.any():
            obj=OBS[a][i]
            out[a]=c.local_points(cloud(i)[ids[sel]],obj)
    return out
def votes(i,k,j):
    assert 1<=abs(j-i)<=3
    cam=CAMS[k];row=CAMS_RAW[i,cam]
    t=np.asarray(row['T_world_from_camera'])
    K=np.asarray(row['K'])
    ij=[];dist=[];val=[]
    for a,loc in local(j,k).items():
        obs=OBS[a]
        if not i in obs:continue
        rot,ctr=(c.exposure(FR,obs,i,row['timestamp_s']) if i+1 in obs else c.pose(FR[i],obs[i]))
        pt=(loc@rot.T+ctr-t[:3,3])@t[:3,:3]
        pt=pt[(pt[:,2]>.5)&(pt[:,2]<80)]
        if not len(pt):continue
        uv=pt@K.T
        x,y,ok=c.xy_indices(uv[:,:2]/uv[:,2:])
        if not ok.any():continue
        ij.append(y[ok]*480+x[ok]);dist.append(pt[ok,2]);val.append(np.full(int(ok.sum()),a,'B'))
    plane=np.zeros((320,480),'B')
    if not ij:return plane,plane
    flat,z,labels=map(np.concatenate,(ij,dist,val))
    # Keep nearest sample at each pixel. Reject projected far surface if
    # another observed surface is closer within a 3x3 neighborhood.
    mat=np.full_like(plane,np.inf,dtype='f')
    np.minimum.at(mat.ravel(),flat,z)
    valid=(z<=mat.ravel()[flat]+1e-4)&(z<=cv2.erode(mat,c.K3).ravel()[flat]+.15+.025*z)
    plane.ravel()[flat[valid]]=labels[valid]
    hist=np.zeros_like(plane)
    if not plane.any():return plane,hist
    # Propagate only in a narrow band, support from multiple timestamps required.
    y,x=np.nonzero(plane)
    sl=np.s_[max(0,min(y)-5):max(y)+6,max(0,min(x)-5):max(x)+6]
    roi=plane[sl].copy()
    dist,at=distance_transform_edt(roi==0,return_indices=True)
    hist[sl]=np.where(dist<=3,roi[tuple(at)],0)
    return hist,plane
def rectified(i,k,side):
    if k:return side
    v=CAL[CAMS[0]];K=np.array(v['K'])
    x,y=cv2.initUndistortRectifyMap(K,np.array(v['source_distortion']),None,K,(480,320),cv2.CV_32FC1)
    return cv2.remap(raw_labels(i,'f'),x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
def frame(i,k):
    row=V[i,CAMS[k]]
    ev,side,valid,inst,sem=labels(row)
    pre=rectified(i,k,side)
    p=M/'zbuffer'/f'{i:03}_{CAMS[k]}.npz'
    with np.load(p,allow_pickle=False) as d:
        z0,z25=d['z0'],d['z25']
        assert np.array_equal(side,d['legacy'])
    neighbors=[j for j in range(max(0,i-3),min(199,i+4)) if j!=i]
    votes_j,exact_j=map(np.stack,zip(*(votes(i,k,j) for j in neighbors)))
    leader=np.zeros_like(pre)
    best=np.zeros_like(pre)
    second=np.zeros_like(pre)
    exact=np.zeros_like(pre)
    for t in np.unique(votes_j):
        if not t:continue
        score=np.count_nonzero(votes_j==t,axis=0).astype('B')
        win=score>best
        second=np.maximum(second,np.minimum(score,best))
        leader[win]=t;best[win]=score[win]
        exact[win]=np.count_nonzero(exact_j==t,axis=0)[win]
    vehicle=valid&(sem>=13)&(sem<=18)
    strong=(best>=2)&(best>second)&(2*best>np.count_nonzero(votes_j,axis=0))
    # A sparse coherent non-semantic region (e.g. truck equipment) needs
    # two independent direct hits or repeated very local support and a box.
    interior=(exact>=2)|(best>=4)&(exact>=1)&(inst==leader)
    anchored=strong&valid&(vehicle|AOK[pre]|interior)
    # Original confident front labels retain boundaries. Side overlaps unresolved
    # by temporal support are accepted only if the two depth tests agree.
    out=np.full_like(pre,255)
    out[(pre==0)&(side==0)&~vehicle&~(best>0)]=0
    if k==0:
        known=AOK[pre]&valid
        out[known]=pre[known]
        fill=vehicle&~known&AOK[z0]&(z0==z25)&(best>=1)&(leader==z0)
        out[fill]=z0[fill]
    else:
        keep=vehicle&AOK[side]&((side==z0)|(z0==255))
        out[keep]=side[keep]
        fill=vehicle&AOK[z0]&(z0==z25)
        out[fill]=z0[fill]
    unresolved=(best>0)&(second>0)&~strong
    out[unresolved]=255
    out[anchored]=leader[anchored]
    assert not np.any((out==0)&AOK[pre]) and not np.any((out==0)&AOK[side])
    assert not AOK[out[~valid]].any()
    return dict(fusion=out,rectified=pre,votes=best,anchored=anchored,conflict=unresolved)
def build():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    for p in ('/',M,HERE):assert shutil.disk_usage(p).free>12e9
    ROOT.mkdir(exist_ok=True)
    files={}
    for i in range(199):
        for k,cam in enumerate(CAMS):
            p=ROOT/f'{i:03}_{cam}.npz'
            u=frame(i,k)
            if not p.is_file():
                t=p.with_suffix('.tmp')
                with t.open('xb') as f:np.savez_compressed(f,**u)
                t.replace(p)
            with np.load(p,allow_pickle=False) as d:
                assert all(np.array_equal(v,d[n]) for n,v in u.items())
            files[p.name]=sha(p)
        if i%20==0:print('PASS',i,shutil.disk_usage(M).free,flush=True)
    assert len(files)==597
    save(ROOT/'manifest.json',dict(method=sha(Path(__file__)),laser=sha(M/'laser/index.json'),
         boxes=sha(M/'zbuffer/manifest.json'),status='CANDIDATE_ONLY',views=597,files=files))
    print('FINISHED',sha(ROOT/'manifest.json'))
if __name__=='__main__':build()
