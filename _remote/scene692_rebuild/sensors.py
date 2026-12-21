"""Waymo 692 tri-camera capture preprocessing. No train/eval state fitted here."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

from pathlib import Path
import json
import sys
import resource

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
E = ROOT.parent / 'ego692_e2e_20261220'
sys.path.insert(0, str(E))
import lidar692 as L

DATA = ROOT / 'data'
W,H = 480,320
GATES = {'independent':[70,80,90,96], 'clip':list(range(80,97)), 'full':list(range(198))}
S = np.array([[.25,0,-.375],[0,.25,-.375],[0,0,1.]])
MAX_ERR = 4.0 / 2.75   # same 4 px as policy canvas, at quarter-res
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
    require(c.name==im.name and (c.width,c.height)==(W*4,H*4), 'sensor')
    view = L.OPT @ np.linalg.inv(L.pose(c.extrinsic)) @ np.linalg.inv(L.pose(im.pose))
    require(np.allclose(view[:3,:3].T @ view[:3,:3], np.eye(3),atol=1e-6,rtol=0)
            and abs(np.linalg.det(view[:3,:3])-1)<1e-6,'camera rotation')
    if key not in MAPS:
        maps=cv2.initUndistortRectifyMap(native,dist,None,native,(W*4,H*4),cv2.CV_16SC2)
        valid=cv2.remap(np.full((H*4,W*4),255,np.uint8),*maps,cv2.INTER_LINEAR)
        valid=cv2.resize(valid,(W,H),interpolation=cv2.INTER_AREA)==255
        MAPS[key] = maps, valid
    maps, valid = MAPS[key]
    image = cv2.imdecode(np.frombuffer(im.image,np.uint8),cv2.IMREAD_COLOR)
    require(image.shape==(4*H,4*W,3), 'camera dimensions')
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
    require(len(good)>500 and keep.mean()>.90 and np.median(err)<.6,'projection gate')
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


def prepare(raw, frame):
    cams={c.name:c for c in frame.context.camera_calibrations}
    imgs={im.name:im for im in frame.images}
    times=np.array([imgs[k].pose_timestamp for k in CAMERAS])
    require(np.ptp(times)<.05 and np.isfinite(times).all(),'exposure spacing')
    ego=L.pose(frame.pose)
    require(np.allclose(ego,L.pose(imgs[1].pose),rtol=0,atol=1e-7),'front alignment')
    xyz,cp=L.measurements(frame)
    payload={'times':times, 'ego':ego}
    packet=E/'full'/f'raw{raw:03d}.json'
    state=None
    if packet.is_file():
        ref=json.loads(packet.read_bytes())
        require(ref['raw']==raw and ref['source']==L.SOURCE,'reference source')
        state=ref['state']
    views=[]
    for k in CAMERAS:
        c,im = cams[k], imgs[k]
        K, view, rgb, valid, native, dist = calibrated(c,im)
        if state:
            q=state['cam_params'][L.CAMERAS[k]]
            A=np.array([[2.75,0,140+.875],[0,2.75,10+.875],[0,0,1.]])
            require(np.allclose(q['K'],A@K,atol=1e-7,rtol=0) and
                    np.allclose(q['ego2camera'],view @ L.pose(imgs[CAMERAS[np.argmax(times)]].pose),
                                atol=1e-7,rtol=0) and abs(state['current_timestamp']-times.max())<1e-7,
                    'policy agreement')
        points,uv,cam,depth,info=sparse(c,im,xyz,cp,K,view,valid,native,dist)
        views.append((rgb,valid,K,view,depth,points,uv,cam,info))
    for i,key in enumerate(['rgb','valid','K','view','depth','xyz','uv','cam']):
        payload[key] = (np.stack if i<5 else np.concatenate)([v[i] for v in views])
    require(np.isfinite(payload['xyz']).all() and int(payload['cam'].max())==2,'xyz')
    out=DATA / f'{raw:03d}.npz'
    if not out.exists():
        temp=out.with_suffix('.writing')
        with temp.open('wb') as f:
            np.savez(f,**payload)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(out)
    with np.load(out,allow_pickle=False) as a:
        require(set(a.files)==set(payload),'fields')
        for k,v in payload.items():
            got=a[k]
            require(got.dtype==v.dtype and np.array_equal(got,v),'payload '+str(raw)+' '+k)
    return dict(raw=raw, split='val' if raw%5==4 else 'train', sha256=L.sha(out),
                policy_checked=state is not None, views=[v[-1] for v in views],
                span_ms=round(1e3*np.ptp(times),5), front_s=float(times[0]))


def main():
    DATA.mkdir(exist_ok=True)
    source=DATA/'source.tfrecord'
    if not source.exists():
        source=E/'scene.tfrecord'
    timeline={}
    phases={}
    for name,ids in GATES.items():
        for raw,frame in L.records(source,ids):
            item=prepare(raw,frame)
            require(timeline.setdefault(raw,item)==item, 'stage drift')
            print(name,raw,[x['retained'] for x in item['views']],flush=True)
        dt=np.diff([timeline[i]['front_s'] for i in ids])/np.diff(ids)
        require(np.all((.08<dt)&(dt<.12)),'clock')
        phases[name]=dict(frames=len(ids), views=len(ids)*3, passed=True, raws=ids if name!='full' else [0,197])
    samples=[timeline[i] for i in GATES['full']]
    all_views=[k for v in samples for k in v['views']]
    n=sum(v['split']=='train' for v in samples)
    require(n==159 and len(samples)-n==39,'split')
    report=dict(scene=L.SCENE,source_sha256=L.SOURCE,script_sha256=L.sha(Path(__file__)),
                lidar_sha256=L.sha(Path(L.__file__)), phases=phases, train=n,val=len(samples)-n,
                cameras=[L.CAMERAS[k] for k in CAMERAS], order='0 FRONT, 1 FRONT_LEFT, 2 FRONT_RIGHT',
                dimensions=[W,H], policy_checked_frames=sum(v['policy_checked'] for v in samples),
                retained=sum(x['retained'] for x in all_views),
                discarded_residual=sum(x['discarded'] for x in all_views),
                max_p95_px=max(x['corrected_p95'] for x in all_views),
                max_retained_p95_px=max(x['retained_p95'] for x in all_views),
                max_prior_p95_px=max(x['prior_p95'] for x in all_views),
                min_retained=min(x['retained'] for x in all_views),
                threshold_px=MAX_ERR, max_span_ms=max(v['span_ms'] for v in samples),
                method='Rectified 4x4 area RGB. Per-camera exposure pose, world XYZ, official camera slots, rolling-shutter optical depth, nearest hit per pixel. Threshold before rounding. Same-scene policy pose and intrinsics cross-check where available.',
                samples=samples)
    out=ROOT/'sensors.json'
    data=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    if not out.exists():
        with out.open('xb') as f:
            f.write(data)
    require(out.read_bytes()==data,'report drift')
    print({k:v for k,v in report.items() if k!='samples'},resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
