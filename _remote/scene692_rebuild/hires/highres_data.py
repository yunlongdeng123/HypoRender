"""Waymo 692 tri-camera capture at 960 x 640. Native RGB and LiDAR, not upsampled low resolution. No train/eval state fitted here."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

from pathlib import Path
import json
import sys
import resource

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from initialize import partition
E = ROOT.parent / 'ego692_e2e_20261220'
sys.path.insert(0, str(E))
import lidar692 as L

DATA = ROOT / 'data'
W,H = 960,640
GATES = {'independent':[70,80,90,96], 'clip':list(range(80,97)), 'full':list(range(198))}
S = np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]])
MAX_ERR = 4.0 / 1.375   # same 4 px as policy canvas, at half-res
CAMERAS = [1,2,3]
MAPS = {}
require = L.require
cv2.setNumThreads(1)


def calibrated(c, im):
    key = tuple(c.intrinsic)
    fx,fy,cx,cy,*dist = key
    native = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    K = S @ native
    dist = np.asarray(dist)
    require(c.name==im.name and (c.width,c.height)==(W*2,H*2), 'sensor')
    view = L.OPT @ np.linalg.inv(L.pose(c.extrinsic)) @ np.linalg.inv(L.pose(im.pose))
    require(np.allclose(view[:3,:3].T @ view[:3,:3], np.eye(3),atol=1e-6,rtol=0)
            and abs(np.linalg.det(view[:3,:3])-1)<1e-6,'camera rotation')
    if key not in MAPS:
        maps=cv2.initUndistortRectifyMap(native,dist,None,native,(W*2,H*2),cv2.CV_16SC2)
        valid=cv2.remap(np.full((H*2,W*2),255,np.uint8),*maps,cv2.INTER_LINEAR)
        valid=cv2.resize(valid,(W,H),interpolation=cv2.INTER_AREA)==255
        MAPS[key] = maps, valid
    maps, valid = MAPS[key]
    image = cv2.imdecode(np.frombuffer(im.image,np.uint8),cv2.IMREAD_COLOR)
    require(image.shape==(2*H,2*W,3), 'camera dimensions')
    image = cv2.remap(image, *maps,cv2.INTER_LINEAR)
    rgb=cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    require(valid.mean()>.75 and rgb[valid].std()>5,'invalid rectification')
    return K, view, rgb, valid, native, dist


def sparse(c, im, xyz, cp, K, view, valid, native, dist):
    index,slot=np.nonzero(cp[...,0]==c.name)
    observed=cp[index,slot,1:].astype(np.float64)
    uv=cv2.undistortPoints(observed[:,None], native, dist, P=K)[:,0]
    central=L.apply(view,xyz[index])
    optical=L.rolling_shutter(c,im,central,view,uv,K,native,dist)
    z=optical[:,2]
    ids=np.flatnonzero(np.isfinite(uv).all(1)&(uv>=-.5).all(1)&(uv<[W-.5,H-.5]).all(1)&
                       np.isfinite(z)&(z>0)&(central[:,2]>0))
    pix=np.floor(uv+.5).astype(np.int32)
    ids=ids[valid[pix[ids,1],pix[ids,0]]]
    def errors(v):
        p=v[ids] @ K.T
        return np.linalg.norm(p[:,:2]/p[:,2:3]-uv[ids],axis=1)
    err=errors(optical)
    keep=err<=MAX_ERR
    good=ids[keep]
    require(len(good)>500 and keep.mean()>.90 and np.median(err)<1.2,'projection gate')
    pixel=pix[:,0]+W*pix[:,1]
    ordered=good[np.lexsort((z[good],pixel[good]))]
    j=ordered[np.r_[True,np.diff(pixel[ordered])!=0]]
    depth=np.zeros((H,W),np.float32)
    depth[pix[j,1],pix[j,0]]=z[j]
    require(np.count_nonzero(depth)==len(j) and np.isfinite(depth).all(),'depth')
    info=dict(projected=len(index), candidates=len(ids), discarded=int((~keep).sum()),
              retained=len(j), prior_p95=round(float(np.percentile(errors(central),95)),5),
              corrected_p95=round(float(np.percentile(err,95)),5),
              retained_p95=round(float(np.percentile(err[keep],95)),5))
    return xyz[index[j]],pix[j].astype(np.int16),np.full(len(j),c.name-1,np.int8),depth,info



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
    def smooth(x):return cv2.GaussianBlur(x,(17,17),3.4)
    avg=smooth(inv)/np.maximum(smooth(np.float32(known)),1e-8)
    same=(abs(avg-closest)<=.07*closest)&(d<8)
    approx=np.where(same,avg,closest)*np.clip((36.-d)/12,0.,1.)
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
    hide=(origin>0)&((origin+.10)*inv < .97*scale)&(d<=24.)
    sane=(u>=0)&(u<=W-1)&(v>=0)&(v<=H-1)&(scale>0)
    valid=sane & ~hide & (remap(np.float32(p['valid'][k]),u,v)>=.999)
    rgb=remap(image,u,v)
    rgb[~valid]=0
    wanted=np.column_stack((u[b,a],v[b,a]))
    previous=np.linalg.norm(q[j]-source_uv[j],axis=1)
    # Remove the known subpixel rounding of the target grid from the remap.
    err=np.linalg.norm(q[j]+wanted-pix[j]-source_uv[j],axis=1)
    ok=valid[b,a] & (err<=3.0)
    stable=valid & (d<12)
    stable[b[~ok],a[~ok]]=False
    depth[b[~ok],a[~ok]]=0
    coords=np.full((len(idx),2),-1,np.int16)
    coords[j[ok]]=pix[j[ok]]
    require(ok.sum()==np.count_nonzero(depth) and ok.sum()>500,'correspondence')
    require(np.isfinite(err).all() and valid.mean()>.75,'inverse mapping')
    before,after=(float(np.percentile(y,95)) for y in [previous,err])
    require(after<3.0 and after<max(1.7,before*1.03),'P95 regression')
    return rgb,valid,stable,depth,idx,coords,dict(
        total=len(idx),pre_filter=len(j),retained=int(ok.sum()),hidden=int(hide.sum()),
        before_p95=round(before,5),after_p95=round(after,5),valid_pct=round(valid.mean()*100,5),
        trust_pct=round(stable.mean()*100,5),unsupported_pct=round((valid&(d>24)).mean()*100,5))


from concurrent.futures import ProcessPoolExecutor
import struct
import argparse
import fcntl

OUT = HERE / 'prepared'
SOURCE = DATA/'source.tfrecord'
MOTION = dict(np.load(ROOT/'motion.npz',allow_pickle=False))
A = np.array([[2.,0.,.5],[0.,2.,.5],[0.,0.,1.]])
if not SOURCE.exists():SOURCE=E/'scene.tfrecord'


def offsets():
    rows=[]
    with SOURCE.open('rb') as fd:
        while True:
            buf=fd.read(8)
            if not buf:break
            length=struct.unpack('<Q',buf)[0]
            require(0<length<64_000_000,'record length')
            rows.append((len(rows),fd.tell()+4,length))
            fd.seek(length+8,1)
    require(len(rows)==198,'frame count')
    return rows


def process(task):
    raw,pos,length=task
    with SOURCE.open('rb') as fd:
        fd.seek(pos)
        frame=L.wod.Frame.FromString(fd.read(length))
    require(frame.context.name==L.SCENE,'scene')
    cams={c.name:c for c in frame.context.camera_calibrations}
    imgs={im.name:im for im in frame.images}
    times=np.array([imgs[k].pose_timestamp for k in CAMERAS])
    require(np.ptp(times)<.05 and np.isfinite(times).all(),'exposure spacing')
    require(np.allclose(L.pose(frame.pose),L.pose(imgs[1].pose),atol=1e-7,rtol=0),'front pose')
    split='holdout' if raw%5==4 else 'train'
    xyz,cp=L.measurements(frame)
    views=[]
    for k in CAMERAS:
        c,im=cams[k],imgs[k]
        K,view,rgb,valid,native,dist=calibrated(c,im)
        points,uv,cam,depth,info=sparse(c,im,xyz,cp,K,view,valid,native,dist)
        views.append((rgb,valid,K,view,depth,points,uv,cam,info))
    payload={}
    for i,key in enumerate(['rgb','valid','K','view','depth','xyz','uv','cam']):
        payload[key]=(np.stack if i<5 else np.concatenate)([v[i] for v in views])
    rows=[camera(cams[k],imgs[k],i,payload) for i,k in enumerate(CAMERAS)]
    out={k:np.stack([row[i] for row in rows]) for i,k in [(0,'rgb'),(1,'valid'),(3,'depth')]}
    out['K']=payload['K']
    out['view']=payload['view'].copy()
    out['view'][:,:3,3]+=out['view'][:,:3,:3]@MOTION['origin']
    with np.load(ROOT/'prepared'/split/f'{raw:03}.npz',allow_pickle=False) as low:
        require(np.allclose(out['K'],A@low['K'],rtol=0,atol=1e-9),'intrinsics')
        require(np.array_equal(out['view'],low['view']),'extrinsics')
        # Same-exposure comparison over the common valid domain. Low-resolution
        # pixels are used only for independent diagnostics, never for output.
        base=low['rgb']
        overlap=low['valid']&out['valid'].reshape(3,320,2,480,2).all((2,4))
        down=np.stack([cv2.resize(x,(480,320),interpolation=cv2.INTER_AREA)for x in out['rgb']])
        error=np.abs(down.astype(np.int16)-base).mean(3)
        compare=[round(float(error[k][overlap[k]].mean()),4) for k in range(3)]
        require(max(compare)<12 and overlap.mean()>.70,'same-frame consistency')
    uv=np.full_like(payload['uv'],-1)
    for row in rows:uv[row[4]]=row[5]
    good=np.flatnonzero((uv>=0).all(1))
    cam=payload['cam'][good]
    u,v=uv[good].T
    x=payload['xyz'][good]-MOTION['origin']
    t=out['view'][cam]
    xyz=(t[:,:3,:3]@x[:,:,None])[:,:,0]+t[:,:3,3]
    q=(out['K'][cam]@xyz[:,:,None])[:,:,0]
    require(np.array_equal(np.rint(q[:,:2]/q[:,2:]),uv[good]),'center reprojection')
    require(out['valid'][cam,v,u].all() and np.allclose(out['depth'][cam,v,u],xyz[:,2],atol=1e-5,rtol=0),'depth')
    good=xyz[:,2]>.4
    owners,_=partition(x[good],MOTION['T'][raw],MOTION['size'][raw],MOTION['avail'][raw])
    cam,v,u=cam[good],v[good],u[good]
    for name,code in [('mask',0),('ignore',-2)]:
        dest=np.zeros((3,H,W),np.uint8)
        sel=owners==code
        dest[cam[sel],v[sel],u[sel]]=1
        out[name]=dest
    def expand(mask,n):
        return np.stack([cv2.dilate(a,np.ones((2*n+1,2*n+1),np.uint8)) for a in mask])
    out['guard']=expand(out['mask'],8)
    out['ignore']=expand(out['ignore'],2)
    hits=out['mask'].sum((1,2)).tolist()
    require((out['mask']<=out['guard']).all() and (out['mask']<=out['valid']).all(),'mask')
    path=OUT/split/f'{raw:03}.npz'
    if not path.exists():
        temp=path.with_suffix('.writing')
        with temp.open('wb') as f:
            np.savez(f,**out)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    with np.load(path,allow_pickle=False) as test:
        require(set(test.files)==set(out),'fields')
        for k,a in out.items():
            b=test[k]
            require(a.dtype==b.dtype and np.array_equal(a,b),'stale '+k)
    return dict(n=raw,split=split,hits=hits,packet=L.sha(path),bytes=path.stat().st_size,
                front_s=float(times[0]), valid_pct=round(float(out['valid'].mean())*100,4),
                pre_p95=[r[-1]['before_p95']for r in rows], post_p95=[r[-1]['after_p95']for r in rows],
                depth_hits=[r[-1]['retained']for r in rows], low_mae=compare)


def main(workers):
    require(L.sha(SOURCE)==L.SOURCE,'source')
    original=json.loads((ROOT/'init_all.json').read_bytes())
    require(original['seed_sha256']==L.sha(ROOT/'prepared/seed.npz'),'seed')
    require(json.loads((ROOT/'motion.json').read_bytes())['sha']==L.sha(ROOT/'motion.npz'),'motion')
    require(not np.load(ROOT/'pose/rig.npz')['measured'][4::5].any(),'holdout pose')
    for split in ['train','holdout']:(OUT/split).mkdir(exist_ok=True,parents=True)
    phases={}
    rec={}
    tasks=offsets()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name,ids in GATES.items():
            for item in pool.map(process,[tasks[i] for i in ids if i not in rec]):
                rec[item['n']]=item
                print(name,item['n'],item['hits'],item['post_p95'],flush=True)
            data=[rec[i] for i in ids]
            rate=np.diff([a['front_s']for a in data])/np.diff(ids)
            require(np.all((rate>.08)&(rate<.12)),'timestamps')
            if name!='full':require(min(a['hits'][0] for a in data)>30,'pedestrian')
            phases[name]=dict(frames=len(ids),views=len(ids)*3,passed=True)
    samples=[rec[i]for i in range(198)]
    for split in ('train','holdout'):
        actual=set(int(x.stem) for x in (OUT/split).glob('*.npz'))
        require(actual=={r for r in range(198) if (r%5==4)==(split=='holdout')},'split')
    require(rec[115]['hits'][0]>30 and rec[130]['hits'][1]>30,'handoff')
    report=dict(scene=L.SCENE, source_sha256=L.SOURCE, script_sha256=L.sha(Path(__file__)),
        modules={str(f):L.sha(ROOT/f) for f in ['initialize.py','motion.npz','pose/rig.npz','prepared/seed.npz']},
        lidar_sha256=L.sha(Path(L.__file__)), dimensions=[W,H], cameras=[L.CAMERAS[c] for c in CAMERAS],
        train=159,validation=39,views=594,phases=phases,guard_px=8,ignore_px=2,
        packets_bytes=sum(x['bytes']for x in samples),depth_hits=np.array([x['depth_hits']for x in samples]).sum(0).tolist(),
        target_hits=np.array([x['hits']for x in samples]).sum(0).tolist(),
        mean_valid_pct=round(float(np.mean([x['valid_pct']for x in samples])),5),
        mean_low_mae=round(float(np.mean([x['low_mae']for x in samples])),5),
        median_p95_px=[round(float(np.median([x[k] for x in samples])),5) for k in ('pre_p95','post_p95')],
        max_p95_px=[round(float(np.max([x[k] for x in samples])),5) for k in ('pre_p95','post_p95')],
        method='Native rectified 1920x1280 RGB at half scale, area filter. Both measured LiDAR returns and camera slots, independent 960x640 z-buffer, inverse readout correction. Same local pose as the base experiment. K_hr=2*K_lr+0.5 on pixel centers. Rigid transforms and initialization remain frozen.',
        scope='Per-frame data only. No optimization. Raw%5==4 excluded from all training banks. Low resolution comparison reads matching split only. Readout assumes static objects. P95 compares rounded official projection to exposure-center z-buffer candidates before rejection.',
        samples=samples)
    path=HERE/'data.json'
    data=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    if not path.exists():
        with path.open('xb')as f:f.write(data)
    require(path.read_bytes()==data,'report differs')
    print({k:v for k,v in report.items()if k!='samples'})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    with (HERE/'data.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args.workers)
