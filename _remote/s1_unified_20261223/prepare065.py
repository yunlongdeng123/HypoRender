"""Build synchronized 065 observations from the original Waymo stream, CPU only."""
import os,sys,json,hashlib,struct,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from capture import calibration,optical,readout,distort,pose

A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'scene065_consistency_20261221'))
import geometry as g
D=g.W/A.name
OUT=D/'obs/065'
SRC=Path(g.read(g.S/'data/receipt.json')['source'])
W,H=480,320
Y,X=np.indices((H,W),dtype='f')
CORNERS=np.array(list(itertools.product([-1,1],repeat=3)))
ACTORS=list(g.aliases)
SEQS={'four':[45,78,118,145],'clip':list(range(39,52)),'all':list(range(199))}
cv2.setNumThreads(1)


def remap(a,u,v,mode=cv2.INTER_LINEAR):
    return cv2.remap(a,u.astype('f'),v.astype('f'),mode,borderMode=cv2.BORDER_CONSTANT)


def boxes(f,cal):
    vel=np.zeros((27,3))
    offset=np.zeros_like(vel)
    masks=[]
    for lab in f.laser_labels:
        i=g.owners.get(lab.id)
        b=lab.box
        p=[b.center_x,b.center_y,b.center_z]
        base=pose(f.pose)
        center=base[:3,:3]@p+base[:3,3]
        if i in ACTORS and lab.type==1:
            vel[i]=[lab.metadata.speed_x,lab.metadata.speed_y,0]
            scan=.1*(.5-np.arctan2(p[1],p[0])/(2*np.pi))
            offset[i]=vel[i]*(cal['t']-f.timestamp_micros*1e-6-scan)
            center+=offset[i]
        else:
            i=255
        c,s=np.cos(b.heading),np.sin(b.heading)
        rot=base[:3,:3]@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        T=cal['c2w']
        box=CORNERS*([b.length,b.width,b.height]*np.ones(3)/2+.25)@rot.T
        pc=(box+center-T[:3,3])@T[:3,:3]
        pts=list(pc[pc[:,2]>.2])
        if not pts:continue
        for j in range(8):
            for bit in [1,2,4]:
                k=j^bit
                if j<k and (pc[j,2]>.2)!=(pc[k,2]>.2):
                    pts.append(pc[j]+(pc[k]-pc[j])*(.2-pc[j,2])/(pc[k,2]-pc[j,2]))
        q=np.array(pts)@cal['K'].T
        hull=cv2.convexHull(np.clip(q[:,:2]/q[:,2:],-20000,20000).astype('f'))
        masks.append((pc[:,2].mean(),i,np.rint(hull).astype('i')))
    labels=np.zeros((H,W),np.uint8)
    for z,i,hull in sorted(masks,key=lambda x:-x[0]):
        cv2.fillConvexPoly(labels,hull,i)
    return labels,offset,vel


def pixel(x,K):
    return x[:,:2]/x[:,2:]*K[[0,1],[0,1]]+K[:2,2]


def zbuf(uv,z):
    a,b=np.rint(uv).astype(int).T
    j=np.flatnonzero((a>=0)&(a<W)&(b>=0)&(b<H)&(z>.5))
    ind=a+b*W
    rank=j[np.lexsort((z[j],ind[j]))]
    order=rank[np.r_[True,np.diff(ind[rank])!=0]]
    depth=np.zeros((H,W),np.float32)
    depth[b[order],a[order]]=z[order]
    return depth,order


def inverse(cal,depth,labels,vel):
    known=depth>0
    inv=np.divide(1,depth,out=np.zeros_like(depth),where=known)
    d,l=cv2.distanceTransformWithLabels((~known).astype('B'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    nearest=np.zeros(l.max()+1,'f')
    nearest[l[known]]=inv[known]
    approx=nearest[l]*np.clip((18-d)/6,0,1)
    K=cal['K']
    x,y=(X-K[0,2])/K[0,0],(Y-K[1,2])/K[1,1]
    a=vel[np.where(labels==255,0,labels)].astype('f')
    dt=readout(cal,*distort(cal,x,y))
    depth_m=1/np.maximum(approx,1e-7)
    for _ in range(4):
        p,q,z=optical(cal,x*depth_m,y*depth_m,depth_m,dt,np.moveaxis(a,-1,0))
        u,v=distort(cal,p/z,q/z)
        dt=readout(cal,u,v)
    return u,v,p/z*K[0,0]+K[0,2],q/z*K[1,1]+K[1,2],z,d


def camera(raw,f,c,im,xyz,cp,sweep,ids):
    old=g.V[raw,g.CAM[c.name]]
    cal=calibration(c,im,W,H)
    K,T=cal['K'],cal['c2w']
    assert np.max(abs(np.array(old['T_source_world_from_camera'])-T))<1e-7
    assert np.allclose(K[:2,2]+.375,np.array(old['K'])[:2,2],atol=1e-8,rtol=0)
    assert cal['t']==old['timestamp_s']
    mask,offset,velocity=boxes(f,cal)
    vel=velocity@T[:3,:3]
    idx,slot=np.nonzero(cp[:,:,0]==c.name)
    observed=cp[idx,slot,1:].astype('d')
    uv=cv2.undistortPoints(observed[:,None],cal['native'],cal['dist'],P=K)[:,0]
    x=(xyz[idx]-T[:3,3])@T[:3,:3]
    scan_id=ids[idx]
    # The official camera projections are for a stationary surface. They
    # validate ego/readout geometry before filtering, never object motion.
    rolled=np.stack(optical(cal,*x.T,readout(cal,*observed.T)),1)
    err=lambda s:np.linalg.norm(pixel(s,K)-uv,axis=1)
    central,corrected=err(x),err(rolled)
    d0=np.linalg.norm((observed+.5)/4-.5-uv,axis=1)
    oldpose=pose(f.pose)@np.linalg.inv(pose(im.pose))@T
    oldx=(xyz[idx]-oldpose[:3,3])@oldpose[:3,:3]
    sample=(x[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
    stats={'cp_n':int(sample.sum()),'clock_ms':(cal['t']-1e-6*f.timestamp_micros)*1000,
           'pose_cm':float(np.linalg.norm(oldpose[:3,3]-T[:3,3])*100)}
    for label,values in [('distortion',d0),('frame_pose',err(oldx)),('image_pose',central),('readout',corrected)]:
        stats[label]=np.percentile(values[sample],[50,95]).tolist()
    good=sample&(corrected<1.25)&(scan_id>=0)
    v3=vel[np.where(np.isin(scan_id,ACTORS),scan_id,0)]
    dt=cal['t']-f.timestamp_micros*1e-6-sweep[idx]
    centre=x+v3*dt[:,None]
    origin,_=zbuf(uv[good],rolled[good,2])
    # Reproject actual moving surfaces to the target centre-exposure image.
    shift=pixel(centre,K)-pixel(x,K)
    moving=good&(np.linalg.norm(v3,axis=1)>1.)
    stats['motion_n']=int(moving.sum())
    if moving.any():stats['motion_px']=np.percentile(np.linalg.norm(shift[moving],axis=1),[50,95]).tolist()
    depth,j=zbuf(pixel(centre[good],K),centre[good,2])
    j=np.flatnonzero(good)[j]
    us,vs,u,v,z,dist=inverse(cal,depth,mask,vel)
    src_z=remap(origin,u,v,cv2.INTER_NEAREST)
    hide=(src_z>0)&(src_z+.10<.97*z)&(dist<=12)
    support=(us>=1.5)&(us<c.width-2.5)&(vs>=1.5)&(vs<c.height-2.5)&(z>0)&~hide
    # Anti-alias before resampling, link semantic sites to their old point-sampled K.
    bgr=cv2.imdecode(np.frombuffer(im.image,np.uint8),cv2.IMREAD_COLOR)
    assert bgr.shape==(1280,1920,3)
    small=cv2.resize(bgr,(W,H),interpolation=cv2.INTER_AREA)
    rgb=remap(small,(us+.5)/4-.5,(vs+.5)/4-.5)[:,:,::-1].copy()
    rgb[~support]=0
    sem=remap(g.support(old,'semantic').astype('B'),u+.375,v+.375,cv2.INTER_NEAREST)
    support&=remap(g.support(old,'valid'),u+.375,v+.375,cv2.INTER_NEAREST)>0
    dyn=np.isin(mask,ACTORS)&np.isin(sem,np.arange(13,19))
    static=(mask==0)&(sem<=10)
    valid=support&(dyn|static)
    labels=np.where(valid,mask,255).astype('B')
    px,py=np.rint(pixel(centre[j],K)).astype(int).T
    same=(labels[py,px]==scan_id[j])
    depth[py[~same],px[~same]]=0
    sky=static&support&(sem==10)
    depth[~valid|sky]=0
    assert (np.isfinite(depth).all() and support.mean()>.75 and valid.mean()>.5
            and stats['readout'][1]<1.4 and np.count_nonzero(depth)>300), (raw,c.name,stats,valid.mean())
    stats.update(raw=raw,camera=c.name,support=float(support.mean()),valid=float(valid.mean()),
                 depth=int(np.count_nonzero(depth)),vehicle_depth=int((dyn&(depth>0)).sum()),
                 actor_pixels=int((dyn&valid).sum()),train=bool(raw%5!=4))
    data=dict(rgb=rgb,labels=labels,valid=valid,sky=sky,depth=depth,support=support,K=K,c2w=T,
              t=cal['t'],offset_world=offset,velocity_world=velocity,raw=raw,camera=c.name)
    p=OUT/f'{raw:03d}_{c.name}.npz'
    if not p.exists():
        with p.with_suffix('.tmp').open('wb') as dst:np.savez(dst,**data)
        p.with_suffix('.tmp').replace(p)
    with np.load(p,allow_pickle=False) as src:
        assert set(src.files)==set(data) and all(np.array_equal(src[k],data[k]) for k in data),p
    stats['sha256']=g.sha(p.read_bytes())
    return stats


def process(arg):
    raw,pos,n=arg
    with SRC.open('rb') as f:
        f.seek(pos)
        frame=g.pb.Frame.FromString(f.read(n))
    assert frame.context.name==g.candidates['context_id']
    xyz,cp,beam,sweep=g.returns(frame,raw==0)
    ids,_=g.moving(frame,xyz)
    imgs={im.name:im for im in frame.images}
    cs={c.name:c for c in frame.context.camera_calibrations}
    return [camera(raw,frame,cs[k],imgs[k],xyz,cp,sweep,ids) for k in (1,2,3)]


def main(stage):
    OUT.mkdir(exist_ok=True,parents=True)
    tasks=[]
    with SRC.open('rb') as f:
        for i in range(199):
            n=struct.unpack('<Q',f.read(12)[:8])[0]
            tasks.append((i,f.tell(),n))
            f.seek(n+4,1)
        assert not f.read(1)
    if stage=='all':
        h=hashlib.sha256()
        with SRC.open('rb') as f:
            for b in iter(lambda:f.read(1<<22),b''):h.update(b)
        assert h.hexdigest()==g.SOURCE
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for batch in pool.map(process,[tasks[i] for i in SEQS[stage]]):
            rows.extend(batch)
            if len(rows)%60==0 or stage=='four':print(batch[0],flush=True)
    out=dict(inputs=g.SOURCE,files={p:g.sha((A/p).read_bytes()) for p in ['capture.py','prepare065.py']},
             stage=stage,train=sum(r['train'] for r in rows),views=len(rows),rows=rows)
    g.save(D/f'obs/{stage}.json',out)
    print('verified',stage,len(rows),flush=True)


if __name__=='__main__':
    main(sys.argv[1])

