"""Rectify readout-time distortion to each camera's own exposure pose.

Inverse remap based on world-space measured points z-buffered at the requested
camera, edge-limited inverse-depth interpolation, and readout-time ego motion.
No fitted priors, no adjacent images and no copied pixels across time or views.
"""
from sensors import (ROOT, E, DATA, GATES, CAMERAS, W, H, L, require, cv2,
                     np, json, resource)
from pathlib import Path
import os

OUT = ROOT / 'corrected'
GRID = np.indices((H,W), dtype=np.float32)[::-1]
CACHED = {}


def remap(img, u, v):
    return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def readout(c,K):
    key=tuple(c.intrinsic)+(c.rolling_shutter_direction,)
    if key in CACHED:
        return CACHED[key]
    fx,fy,cx,cy,*dist=c.intrinsic
    native=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    maps=cv2.initUndistortRectifyMap(native,np.array(dist),None,K,(W,H),cv2.CV_32FC1)
    C=L.wod.CameraCalibration
    d=c.rolling_shutter_direction
    require(d in (C.LEFT_TO_RIGHT,C.RIGHT_TO_LEFT,C.TOP_TO_BOTTOM,C.BOTTOM_TO_TOP),'readout')
    k=int(d in (C.TOP_TO_BOTTOM,C.BOTTOM_TO_TOP))
    frac=(maps[k]+.5)/(c.width,c.height)[k]
    if d in (C.RIGHT_TO_LEFT,C.BOTTOM_TO_TOP):
        frac=1.-frac
    u,v=(GRID[0]-K[0,2])/K[0,0],(GRID[1]-K[1,2])/K[1,1]
    CACHED[key]=np.float32(frac), np.float32(u), np.float32(v)
    return CACHED[key]


def inverse(c,im,view,K,invz):
    frac,x,y=readout(c,K)
    wait=im.camera_trigger_time-im.pose_timestamp+.5*im.shutter
    duration=im.camera_readout_done_time-im.camera_trigger_time-im.shutter
    require(0<duration<.1 and abs(wait)<.1,'clock')
    dt0=np.float32(wait)+np.float32(duration)*frac
    r=L.pose(im.pose)[:3,:3]
    m=im.velocity
    omega=r@[m.w_x,m.w_y,m.w_z]
    arm=r@L.pose(c.extrinsic)[:3,3]
    velocity=np.array([m.v_x,m.v_y,m.v_z])+np.cross(omega,arm)
    wx,wy,wz=np.float32(view[:3,:3]@omega)
    vx,vy,vz=np.float32(view[:3,:3]@velocity)
    w=np.sqrt(wx**2+wy**2+wz**2)
    dt=dt0
    for iteration in range(4):
        # For angular velocity in the reference optical frame use exp(-dt * skew(w)).
        x0,y0,z0=x-vx*dt*invz,y-vy*dt*invz,1.-vz*dt*invz
        a=wy*z0-wz*y0
        b=wz*x0-wx*z0
        e=wx*y0-wy*x0
        s=dt if w<1e-7 else np.sin(dt*w)/w
        t=.5*dt**2 if w<1e-7 else 2*(np.sin(.5*dt*w)/w)**2
        X=x0-s*a+t*(wy*e-wz*b)
        Y=y0-s*b+t*(wz*a-wx*e)
        Z=z0-s*e+t*(wx*b-wy*a)
        u=np.float32(K[0,0]*X/Z+K[0,2])
        v=np.float32(K[1,1]*Y/Z+K[1,2])
        dt=remap(dt0,u,v)
    return u,v,Z


def inverse_depth(depth):
    known=depth>0
    inv=np.divide(1.,depth,out=np.zeros_like(depth),where=known)
    d,labels=cv2.distanceTransformWithLabels(np.uint8(~known),cv2.DIST_L2,5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    table=np.zeros(labels.max()+1,np.float32)
    table[labels[known]]=inv[known]
    closest=table[labels]
    # A small normalized kernel denoises locally consistent surfaces. Discontinuities
    # use nearest support. At large distances from any hit keep rotation only.
    def smooth(x):return cv2.GaussianBlur(x,(9,9),1.7)
    avg=smooth(inv)/np.maximum(smooth(np.float32(known)),1e-8)
    same=(abs(avg-closest)<=.07*closest)&(d<4)
    approx=np.where(same,avg,closest)*np.clip((18.-d)/6,0.,1.)
    return np.where(known,inv,approx),d


def camera(c,im,k,p):
    idx=np.flatnonzero(p['cam']==k)
    view,K=p['view'][k],p['K'][k]
    image=p['rgb'][k]
    source_uv=p['uv'][idx].astype(np.float64)
    x=L.apply(view,p['xyz'][idx])
    z=x[:,2]
    q=(x@K.T)[:,:2]/z[:,None]
    pix=np.floor(q+.5).astype(np.int32)
    j=np.flatnonzero((z>0)&(pix>=0).all(1)&(pix<[W,H]).all(1))
    pixel=pix[:,1]*W+pix[:,0]
    order=j[np.lexsort((z[j],pixel[j]))]
    j=order[np.r_[True,np.diff(pixel[order])!=0]]
    a,b=pix[j].T
    depth=np.zeros((H,W),np.float32)
    depth[b,a]=z[j]
    inv,d=inverse_depth(depth)
    u,v,scale=inverse(c,im,view,K,inv)
    # z-buffer at the source exposure rejects disoccluded target mappings.
    x0=np.clip(np.rint(u).astype(int),0,W-1)
    y0=np.clip(np.rint(v).astype(int),0,H-1)
    origin=p['depth'][k,y0,x0]
    hide=(origin>0)&((origin+.10)*inv < .97*scale)&(d<=12.)
    sane=(u>=0)&(u<=W-1)&(v>=0)&(v<=H-1)&(scale>0)
    valid=sane & ~hide & (remap(np.float32(p['valid'][k]),u,v)>=.999)
    rgb=remap(image,u,v)
    rgb[~valid]=0
    wanted=np.column_stack((u[b,a],v[b,a]))
    previous=np.linalg.norm(q[j]-source_uv[j],axis=1)
    # Remove the known subpixel rounding of the target grid from the remap.
    err=np.linalg.norm(q[j]+wanted-pix[j]-source_uv[j],axis=1)
    ok=valid[b,a] & (err<=1.5)
    stable=valid & (d<6)
    stable[b[~ok],a[~ok]]=False
    depth[b[~ok],a[~ok]]=0
    coords=np.full((len(idx),2),-1,np.int16)
    coords[j[ok]]=pix[j[ok]]
    require(ok.sum()==np.count_nonzero(depth) and ok.sum()>500,'correspondence')
    require(np.isfinite(err).all() and valid.mean()>.75,'inverse mapping')
    before,after=(float(np.percentile(y,95)) for y in [previous,err])
    require(after<1.5 and after<max(.85,before*1.02),'P95 regression')
    return rgb,valid,stable,depth,idx,coords,dict(
        total=len(idx),pre_filter=len(j),retained=int(ok.sum()),hidden=int(hide.sum()),
        before_p95=round(before,5),after_p95=round(after,5),valid_pct=round(valid.mean()*100,5),
        trust_pct=round(stable.mean()*100,5),unsupported_pct=round((valid&(d>12)).mean()*100,5))


def prepare(raw,frame,src):
    path=DATA/f'{raw:03d}.npz'
    require(src['sha256']==L.sha(path),'sensor input')
    with np.load(path,allow_pickle=False) as arr:
        p={k:arr[k] for k in arr.files}
    cams={c.name:c for c in frame.context.camera_calibrations}
    imgs={im.name:im for im in frame.images}
    require(np.array_equal(p['times'],[imgs[c].pose_timestamp for c in CAMERAS]),'time drift')
    rows=[camera(cams[c],imgs[c],i,p) for i,c in enumerate(CAMERAS)]
    out={k:np.stack([row[i] for row in rows]) for i,k in enumerate(('rgb','valid','trust','depth'))}
    out['uv']=np.full_like(p['uv'],-1)
    for row in rows:out['uv'][row[4]]=row[5]
    f=OUT/path.name
    if not f.exists():
        tmp=f.with_suffix('.writing')
        with tmp.open('wb') as fd:
            np.savez(fd,**out)
            fd.flush()
            os.fsync(fd.fileno())
        tmp.replace(f)
    with np.load(f,allow_pickle=False) as arr:
        require(set(arr.files)==set(out),'fields')
        for k,v in out.items():
            require(np.array_equal(arr[k],v),'stale '+k)
    return dict(raw=raw,sha256=L.sha(f),views=[row[-1] for row in rows])


def main():
    OUT.mkdir(exist_ok=True)
    sensor=ROOT/'sensors.json'
    samples=json.loads(sensor.read_bytes())['samples']
    path=DATA/'source.tfrecord'
    if not path.exists():path=E/'scene.tfrecord'
    summary={}
    phases={}
    for name,ids in GATES.items():
        for raw,frame in L.records(path,ids):
            row=prepare(raw,frame,samples[raw])
            require(summary.setdefault(raw,row)==row,'phase consistency')
            print(name,raw,[(r['before_p95'],r['after_p95']) for r in row['views']],flush=True)
        phases[name]=dict(frames=len(ids),passed=True)
    rows=[summary[i] for i in range(198)]
    v=[view for row in rows for view in row['views']]
    report=dict(scene=L.SCENE,sensors_sha256=L.sha(sensor),script_sha256=L.sha(Path(__file__)),
        phases=phases,frames=len(rows),train=159,val=39,
        median_p95_px=[float(np.median([r[k] for r in v])) for k in ('before_p95','after_p95')],
        max_p95_px=[max(r[k] for r in v) for k in ('before_p95','after_p95')],
        candidates=sum(r['pre_filter'] for r in v),retained=sum(r['retained'] for r in v),
        mean_valid_pct=round(float(np.mean([r['valid_pct'] for r in v])),5),
        mean_trust_pct=round(float(np.mean([r['trust_pct'] for r in v])),5),
        method='Inverse sampling to exposure midpoint. Nearest target LiDAR z-buffer, depth-guided readout, constant velocity and analytic rotation. No cross-time, cross-view or label inputs.',
        metrics='P95 of candidate reprojection distance to rounded source pixel before rejection, matched on identical in-bounds target z-buffer winners. Target pixel subpixel offset removed. Internal consistency only.',
        limits='Objects assumed locally static during readout. Invalid or occlusion-filtered coordinates are (-1,-1). Valid includes unsupported areas where only rotation is compensated. Trust additionally requires a measured hit within six pixels. Depth and UV only retain measured target points.',
        samples=rows)
    f=ROOT/'rolling.json'
    b=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    if not f.exists():
        with f.open('xb') as fd:fd.write(b)
    require(f.read_bytes()==b,'report mismatch')
    print({k:v for k,v in report.items() if k!='samples'},resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
