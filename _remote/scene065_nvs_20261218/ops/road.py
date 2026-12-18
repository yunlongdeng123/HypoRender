"""Four-frame front road experiment. Multi-time training images, no current RGB in synthesis.
Estimate a local road plane in the target view. Require z agreement, semantic, physical and image tests.
"""
import json
from heldout import fixed,hp,measure,native_grid
from audit_lock import s,cv,P,G,J,np,load_json,digest,require,grey,Path,sys

def fit(pts):
    # y = ax + bz + c. Keep the robust component with a common ground normal.
    accepted=np.ones(len(pts),bool)
    for limit in (.2,.1,.075,.075):
        x,y,z=pts[accepted].T
        require(len(y)>100,'insufficient road returns')
        a,b,h=np.linalg.lstsq(np.c_[x,z,np.ones(len(y))],y,rcond=None)[0]
        normal=np.array([-a,1.,-b])
        residual=np.abs(pts@normal-h)
        accepted=residual<limit
    require(abs(a)<.18 and abs(b)<.18 and 1<h<3 and accepted.mean()>.55,'implausible road')
    return normal,h,dict(height=float(h),normal=normal.tolist(),points=len(pts),inliers=int(accepted.sum()),
             p90_cm=round(float(np.percentile(residual[accepted],90)*100),2))

def road(scene,i,original):
    index,ticks,plans,_=scene
    geo,n=s.fuse(*scene,i,'front')
    K,T=geo['K'],geo['T']
    donors=n['donor_raw']
    samples=[]
    for j in donors:
        xyz,r=s.measured(index,ticks,j,'front')
        pts=(xyz[r]-T[:3,3])@T[:3,:3]
        samples.append(pts[(pts[:,2]>3)&(pts[:,2]<32)&(abs(pts[:,0])<8)])
    normal,h,stats=fit(np.concatenate(samples))
    # Construct target rays at pixel centres in the actual 832 x 480 crop.
    yy,xx=np.indices(original.shape[:2],dtype='f')
    xy=np.dstack(((xx+.5)*480/832-.5,(yy+38.5)*320/555-.5))
    rays=np.dstack((xy,np.ones_like(xx)))@np.linalg.inv(K).T
    z=h/np.maximum(rays@normal,.01)
    # Restrict to nearby road with independent two-timestamp LiDAR support.
    world=(rays*z[...,None])@T[:3,:3].T+T[:3,3]
    def native(m):
        return cv.remap(m.astype('uint8'),xy,None,cv.INTER_NEAREST)>0
    ban=native(geo['forbid'])
    sample=native(geo['ground'])
    distance=cv.distanceTransform((~sample).astype('uint8'),cv.DIST_L2,5)
    expected=cv.remap(geo['z_m'].astype('f'),xy,None,cv.INTER_NEAREST)
    dev=np.abs(z-expected)
    blocked=(expected>0)&(dev>.03*z+.12)
    ban|=cv.dilate(blocked.astype('uint8'),np.ones((7,7),'uint8'))>0
    base=(z>3)&(z<29)&~ban&(distance<75)
    fields=[]
    hashes={}
    for j in donors:
        require(j!=i and index[j,'front']['train'],'hold out')
        v=index[j,'front']
        def path(key):return s.pinned(Path(v[key]),v['input_sha256'][key])
        k,t=s.camera(index,ticks,j,'front',0.)
        veto=s.veto_mask(ticks[j],k,t,v['exposure_offset_ms']*.001)[0]
        ok=(np.load(path('semantic'))==0)&(cv.imread(str(path('valid')),0)>0)&~veto
        ok&=cv.imread(str(path('instance')),-1)==0
        ok=cv.erode(ok.astype('uint8'),np.ones((3,3),'uint8'))
        local=(world-t[:3,3])@t[:3,:3]
        uv=local@k.T
        coords=(uv[:,:,:2]/np.maximum(uv[:,:,2:],1e-4)).astype('f')
        seen=base&(local[:,:,2]>1)&(cv.remap(ok.astype('f'),coords,None,cv.INTER_LINEAR)>.999)
        # Original resolution, undistorted image sampled once. Binding from prepare.py.
        m=load_json(J/f'data/sweeps/{j:03}.json')['views']['front']
        photo=cv.imread(str(s.pinned(Path(m['photo']),m['sha'])))
        require(photo.shape==(1280,1920,3) and np.max(abs(np.asarray(m['K'])[:2,2]/4-.5-k[:2,2]))<1e-5,'source')
        hashes[j]=m['sha']
        color=cv.remap(photo,4*(coords+.5)-.5,None,cv.INTER_LINEAR)
        fields.append((color,seen))
    # Compare all donors on each surface. Disallow moving texture and invalid taps.
    valid=np.stack([v for _,v in fields])
    colors=np.stack([v.astype('f') for v,_ in fields])
    nobs=valid.sum(0)
    spread=(np.where(valid[...,None],colors,0).max(0)-np.where(valid[...,None],colors,255).min(0)).max(-1)
    avg=(colors*valid[...,None]).sum(0)/np.maximum(1,nobs[...,None])
    keep=(nobs>=2)&(spread<54)
    # Feather near coverage boundaries without leaking beyond the validated region.
    alpha=cv.distanceTransform(keep.astype('uint8'),cv.DIST_L2,5)
    weight=np.minimum(1,alpha/7)
    w=weight[:,:,None]
    out=np.clip(np.rint(original*(1-w)+avg*w),0,255).astype('uint8')
    require(not np.any(original[ban]!=out[ban]),'veto')
    return out,dict(stats,donor_sha256=hashes,valid=int(keep.sum()),solid=int((weight>=1).sum()),
                    protected_changed=0,road_support=int(sample.sum()))

def main():
    scene=s.geometry()
    info=dict(code=digest(__file__),metric=digest(J/'ops/heldout.py'),rows=[],release=False,
        scope='Front, offline train neighbours only for road, unchanged historical ReCam elsewhere.')
    out=J/'screen'/info['code'][:12]
    out.mkdir(parents=True,exist_ok=True)
    result=[]
    for i in s.FOUR:
        cand=load_json(G/'tri/joint01/front/frames.json')['rows'][i]
        require(cand['raw']==i,'frame')
        old=cv.imread(str(s.pinned(Path(cand['path']),cand['sha256'])))
        rgb,stats=road(scene,i,old)
        f=out/f'raw{i:03}.png'
        if not f.exists():require(cv.imwrite(str(f),rgb),'write')
        require(np.array_equal(cv.imread(str(f)),rgb),'replay')
        ref,uv,_=fixed(scene,'front',i)
        grid,_=native_grid(rgb)
        response=cv.remap(hp(grey(grid)*255.),uv.astype('f').reshape(-1,1,2),None,cv.INTER_LINEAR).ravel()
        t=np.c_[ref,response];result.append(t)
        info['rows'].append(dict(raw=i,sha256=digest(f),path=str(f),original_sha=cand['sha256'],stats=stats,scores=measure(t)))
        print(i,f,stats['valid'],stats['solid'],measure(t),flush=True)
    info['pooled']=measure(np.concatenate(result))
    dest=out/'road.json'
    if dest.exists():require(load_json(dest)==info,'replay')
    else:dest.write_text(json.dumps(info,allow_nan=False,sort_keys=True)+'\n')
    print(dest,digest(dest))

if __name__=='__main__':main()
