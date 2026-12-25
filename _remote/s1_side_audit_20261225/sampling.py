"""Training-only, side sensor audit. Fixed rays and independent visibility before label selection."""
from pathlib import Path
import sys, inspect, hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'s1_camera_steps_20261223'))
from score import *
import optics_check as op
g=geom
Y=W/HERE.name
assert __debug__ and not Path('/dev/nvidia0').exists()
for p,h in PINS.items():assert sha(p)==h
# Keep bit-identical motion, CP confidence and visibility. Stop before semantics.
source=inspect.getsource(g.project).split("    seg=support")[0]
assert source.endswith("    visible&=cv2.erode(support(v,'valid'),kernel)[ty,tx]>0\n")
scope=dict(vars(g))
exec(source+'    return idx[visible],tx[visible],ty[visible],z[visible],canvas[visible]\n',scope)
pre_mask=scope['project']
actors=read(op.B/'config_C.json')['dynamic_actor_ids']
oldclaims=read(g.D/'motion/index.json')['rows']
def masks(v):
    l,s,ok=[g.support(v,k) for k in ('instance','semantic','valid')]
    car=(ok>0)&np.isin(l,actors)&np.isin(s,np.arange(13,19))
    back=(ok>0)&(l==0)&(s<=10)
    return np.where(car,l,np.where(back,0,255)),back&(s<10),car,s
def rgb(v):
    return cv2.imdecode(np.frombuffer(g.check(v['image'],v['sha256']),np.uint8),1)
def stats(a):
    return dict(n=len(a),**{s:np.round(f,5).tolist() for s,f in zip(('mean','median','p95'),[a.mean(0,dtype='d'),*np.percentile(a,[50,95],axis=0)])})
def profile(raw,f,c,im,xyz,cp,owner,vel,t,beams,pack):
    key=c.name; v=g.V[raw,g.CAM[key]]
    K=np.asarray(v['K']); k=op.calibration(c,im,480,320)
    T=k['c2w']; ik=k['native']; d=k['dist']
    np.testing.assert_allclose(v['T_source_world_from_camera'],T,rtol=0,atol=1e-7)
    img=cv2.imdecode(np.frombuffer(im.image,np.uint8),1)
    maps=cv2.initUndistortRectifyMap(ik,d,None,K,(480,320),cv2.CV_32FC1)
    target=rgb(v)
    original=cv2.remap(img,*maps,cv2.INTER_LINEAR)
    assert np.array_equal(original,target)
    # A centered symmetric filter at source resolution, with the exact old map.
    smoothed=cv2.remap(cv2.GaussianBlur(img,(9,9),1.2),*maps,cv2.INTER_LINEAR)
    lab,sta,car,seg=masks(v)
    dst=(lab!=255)
    x=np.arange(480)[None]
    if key==2:x=479-x
    kernel=np.ones((11,11),np.uint8)
    full=cv2.erode((lab==0).astype('B'),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
    masks_out={}
    for name,patch in [('all',x>=0),('inner',x<72),('middle',(x>=72)&(x<408)),('outer',x>=408)]:
        a=np.broadcast_to(patch,sta.shape)
        masks_out[name]=[float(z[a].mean()) for z in (dst,sta,car,full,(dep>0)&dst,car&(dep>0))]
    delta=original.astype('f')-smoothed
    def detail(a):
        return np.abs(cv2.Laplacian(a,cv2.CV_32F,ksize=1))[sta].mean()
    targets=[float(z) for z in (abs(delta[sta]).mean(),np.sqrt((delta[sta]**2).mean()),detail(original),detail(smoothed))]
    ids,slot=np.nonzero(cp[:,:,0]==key)
    obs=cp[ids,slot,1:].astype('d')
    ref=cv2.undistortPoints(obs[:,None],ik,d,P=K)[:,0]
    loc=(xyz[ids]-T[:3,3])@T[:3,:3]
    rolled=np.stack(op.optical(k,*loc.T,op.readout(k,*obs.T)),axis=1)
    active=(loc[:,2]>1)&(rolled[:,2]>1)&(ref>=0).all(1)&(ref<[480,320]).all(1)
    olduv=op.project(loc,K)-.5
    scan=op.project(rolled,K)-.5
    uv=np.stack([olduv,olduv+.5,scan,scan+.5],1)
    err=np.linalg.norm(uv-ref[:,None],axis=2)
    # RGB sensitivity proxy on measured background only. No trained images used.
    near=np.rint(ref).astype(int)
    a=active&(ref>=1).all(1)&(ref<[479,319]).all(1)&(owner[ids]==0)&(uv>=1).all((1,2))&(uv<[479,319]).all((1,2))
    b=np.flatnonzero(a)
    b=b[sta[near[b,1],near[b,0]]]
    def sample(q):return cv2.remap(original,q[:,None].astype('f'),None,cv2.INTER_LINEAR)[:,0].astype('f')
    gt=sample(ref[b])
    srgb=np.stack([np.abs(sample(q)-gt).mean(1) for q in uv[b].transpose(1,0,2)],1)
    q=pre_mask(raw,f,c,xyz,cp,t,vel)
    j,u,vv,z,can=q
    hit=owner[j]; target_lab=lab[vv,u]
    refpoints=pack[g.SIDES[key]]
    js=np.isin(beams[j],refpoints[:,6])
    assert int(js.sum())==len(refpoints)
    assert np.all(hit[js]==target_lab[js])
    counts={}
    for actor in [0,8,20,-10]:
        sel=(hit==actor) if actor!=-10 else np.isin(hit,actors)
        xy=target_lab[sel]
        ok=hit[sel]==xy
        who=g.aliases.get(actor,'unowned' if actor==0 else 'vehicle')
        counts[who]=[int(k) for k in [sel.sum(),ok.sum(),(xy==255).sum(),((xy!=255)&~ok).sum(),(ok&(dep[vv[sel],u[sel]]>0)).sum(),(js&sel).sum()]]
    # Static point reprojection on a later training-only neighbor.
    item=dict(raw=raw,K=K,T=T,old=target,aa=smoothed,depth=dep,sta=sta,w=xyz[j[hit==0]],uv=can[hit==0])
    return dict(mask=masks_out,targets=targets,unfiltered=counts),item,err[active].astype('f'),srgb
def temporal(old,b):
    xyz=old['w']; T=b['T']
    loc=(xyz-T[:3,3])@T[:3,:3]
    uv=op.project(loc,b['K'])-.5
    # Reproject onto each training sensor by the same global-shutter rule.
    p=(xyz-old['T'][:3,3])@old['T'][:3,:3]
    src=op.project(p,old['K'])-.5
    valid=(loc[:,2]>1)&(loc[:,2]<80)&(p[:,2]>1)&(p[:,2]<80)
    for q,z,row in [(uv,loc[:,2],b),(src,p[:,2],old)]:
        x,y=np.clip(np.rint(q),[0,0],[479,319]).astype(int).T
        dz=row['depth'][y,x]
        valid&=(q>=2).all(1)&(q<[478,318]).all(1)&(dz>0)&(abs(dz-z)<.15+.025*z)&row['sta'][y,x]
    def sample(img,q):
        return cv2.remap(img,q[valid,None].astype('f'),None,cv2.INTER_LINEAR)[:,0].astype('f')
    assert valid.sum()>10
    values=[float(abs(sample(old[k],src)-sample(b[k],uv)).mean()) for k in ('old','aa')]
    return dict(raw=old['raw'],next=b['raw'],n=int(valid.sum()),mae=values)
def main():
    out={}; last={}; arrays={}
    for key in [2,3]:
        arrays[key]=dict(rows=[],cp=[],proxy=[],temporal=[])
    for raw,f in op.records(*op.SOURCES['065']):
        if raw%5==4:continue
        xyz,cp,beams,t=g.returns(f,raw==0)
        owner,vel=g.moving(f,xyz)
        imgs={im.name:im for im in f.images}
        with np.load(io.BytesIO(g.check(g.D/f'motion/{raw:03}.npz',oldclaims[raw]['sha256']))) as pack:
            for c in f.context.camera_calibrations:
                key=c.name
                if key not in arrays:continue
                row,nextimg,errs,rgb_err=profile(raw,f,c,imgs[key],xyz,cp,owner,vel,t,beams,pack)
                data=arrays[key]
                data['rows'].append(row); data['cp'].append(errs);data['proxy'].append(rgb_err)
                if key in last:data['temporal'].append(temporal(last[key],nextimg))
                last[key]=nextimg
        if raw%25==0:print('raw',raw,flush=True)
    for key,data in arrays.items():
        rows=data['rows']
        assert len(rows)==160
        tmp=data['temporal']; assert len(tmp)==159
        ma=np.array([a['mae'] for a in tmp])
        temporal_result=dict(n=len(tmp),points=sum(r['n'] for r in tmp),mae=ma.mean(0).tolist(),ci=m.interval(tmp,ma[:,1]-ma[:,0]),lower=int((ma[:,1]<ma[:,0]).sum()))
        out[g.CAM[key]]=dict(views=len(rows),temporal=temporal_result,targets=np.mean([r['targets'] for r in rows],0).tolist(),
          mask={k:np.mean([r['mask'][k] for r in rows],0).tolist() for k in rows[0]['mask']},
          unfiltered={k:np.sum([r['unfiltered'][k] for r in rows],0).tolist() for k in rows[0]['unfiltered']},
          cp=stats(np.concatenate(data['cp'])),proxy=stats(np.concatenate(data['proxy'])))
    protocol=dict(cp='480x320 CP to old K undistortion, world-fixed returns, z>1m, no mask. Columns old, +0.5 both axes only, ego readout only, both (diagnostic).',
       proxy='Mean absolute color change from sampling same GT at projected vs CP coordinates on unowned static-labeled pixels. Sensitivity proxy only.',
       mask='mean fraction of all pixels in region: RGB allowed, static excluding sky, vehicle, full static SSIM center incl sky, depth allowed, vehicle and depth. Inner 72 cols faces front.',
       targets='static RGB MAE, RMSE old vs centered Gaussian sigma1.2 (native 9x9), then mean absolute Laplacian old and filtered. 8-bit',
       temporal='Adjacent training pairs only. Static candidates outside tracked boxes. Same rays and frozen visibility, pinhole with -.5 for both, positive matching sparse depth and background both. Mean of pair MAEs. Old, prefiltered. Smoothing also lowers detail.',
       unfiltered='visible TOP samples before semantic/instance filter, matching training label, ignored, conflicting, matching with depth hit, survived original pair protocol. Unowned may include other object types. Pooled counts, not unique surfaces.')
    save(HERE/'records/sampling.json',dict(protocol=protocol,source=sha(HERE/'sampling.py'),geometry=sha(Path(g.__file__)),tf=op.SOURCES['065'][-1],data=out))
    print(out)
if __name__=='__main__': main()
