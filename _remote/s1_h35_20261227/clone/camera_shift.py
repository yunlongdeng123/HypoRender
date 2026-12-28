"""Validate the coordinate contract on real 199 timestamps, 597 physical and 199 native-front cameras."""
from entrances import *
loader=(R/'engine/scene/waymo_loader2.py').read_text()
exec(loader[loader.index('def pad_poses('):loader.index('def transform_point_cloud(')])
cal=(R/'engine/scene/waymo_calibration.py').read_text()
exec(cal[cal.index('def read_named_camera_calibration('):cal.index('def camera_observation_identity(')])
def quant(v):return [round(float(x),9) for x in np.quantile(v,[.5,.95,1])]
def uv(k,x):
    y=x@k.T
    return y[:,:2]/y[:,2:]
def main():
    views=read(cfg['front3_views'])
    assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
    early=np.array(train)<55
    stats={};cams=[];legacy=[]
    x,i=loadply(P/'points3d.ply');x0=model(x)
    for raw in range(199):
        name=f'{65000+raw:07d}'
        k,tr=read_named_camera_calibration(P/f'calib/{name}.txt',[0])
        c2w=np.loadtxt(P/f'pose/{name}.txt')@np.linalg.inv(tr[0])
        cams.append(c2w)
        k0=k[0].copy();k0[:2]/=4
        legacy.append(dict(raw=raw,camera='LEGACY',T_source_world_from_camera=c2w,K=k0,model_timestamp=raw*.02-1.98))
    c=np.stack(cams)[:,:3,:4].copy()
    orig,norm,factor=transform_poses_pca(c)
    assert np.max(abs(norm-T))<1e-9
    c[:,2,3]+=shift
    new,updated,other=transform_poses_pca(c)
    rot_deg=Rotation.from_matrix(updated[:3,:3]@T[:3,:3].T/(scale*other)).magnitude()*180/np.pi
    def extent(centers):return 1./(1.1*np.linalg.norm(centers-centers.mean(0),axis=1).max())
    legacy_centers=orig[train,:3,3]
    stats['if_pca_recomputed']=dict(rotation_deg=float(rot_deg),scale_before_after=[scale,float(other)],old_norm_max_abs_replay=float(abs(norm-T).max()),train_extent_if_frozen_PCA=[float(extent(a)) for a in [legacy_centers,legacy_centers+delta[train]]])
    stats['world_z_to_model_vector_per_m']=T[:3,2].tolist()
    stats['raw_holdout_interpolation']='Diagnostic linear raw interpolation only. Does not add test LiDAR evidence.'
    # Sample real 3D seeds from those same frames; all physical & historical cameras, even held, use real boxes.
    errs=[];depth=[];f32=[];omit=[];off=[];rows=[];lerp=[]
    for v in legacy+views:
        j=v['raw'];cam=np.asarray(v['T_source_world_from_camera']);K=np.asarray(v['K'])
        box=np.asarray([np.asarray(b['world_from_actor']).reshape(4,4)[:3,3] for b in obs[j]['boxes']]).reshape(-1,3)
        loc=np.concatenate([x[i==j],box])
        q=(loc-cam[:3,3])@cam[:3,:3]
        q=q[q[:,2]>2]
        vis=uv(K,q)
        ok=(vis[:,0]>=0)&(vis[:,0]<480)&(vis[:,1]>=0)&(vis[:,1]<320)
        mask=(loc-cam[:3,3])@cam[:3,:3]
        loc=loc[mask[:,2]>2][ok]
        m0=model(loc);mc=model(cam[:3,3])
        rot=T[:3,:3]@cam[:3,:3]/scale
        a=(m0-mc)@rot/scale
        b=(m0+delta[j]-(mc+delta[j]))@rot/scale
        broken=(m0-(mc+delta[j]))@rot/scale
        if len(a):
            errs.extend(np.abs(uv(K,a)-uv(K,b)).max(1).tolist())
            depth.extend(abs(a[:,2]-b[:,2]).tolist())
            f32.extend(np.abs(uv(K,(m0+delta[j]).astype('f')@rot-(mc+delta[j]).astype('f')@rot)-uv(K,a)).max(1).tolist())
            omit.extend(np.abs(uv(K,broken)-uv(K,a)).max(1).tolist())
        if v['camera']=='LEGACY':continue
        raw=(v['model_timestamp']+1.98)/.02
        mismatch=np.interp(raw,np.arange(199),shift)-shift[j]
        off.append(abs(mismatch))
        if j<55:rows.append(abs(mismatch))
        p=(box-cam[:3,3])@cam[:3,:3]
        p=p[p[:,2]>2]
        vis=uv(K,p)
        keep=(vis[:,0]>=0)&(vis[:,0]<480)&(vis[:,1]>=0)&(vis[:,1]<320)
        p=p[keep]
        if len(p):
            lerp.extend(np.abs(uv(K,p+np.array([0,0,mismatch])@cam[:3,:3])-uv(K,p)).max(1).tolist())
    stats.update(views=len(views)+len(legacy),projected_pairs=len(errs),max_same_raw_uv_delta_480_px=max(errs),max_same_raw_optical_z_delta_m=max(depth),
                 f32_position_only_uv480_median95max_px=quant(f32),omit_shift_one_side_uv480_median95max_px=quant(omit),
                 discrepancy_raw_vs_exposure_lerp_median95max_m=quant(off),early_discrepancy_median95max_m=quant(rows),
                 illustrative_visible_box_centers_if_lerp_mismatch_uv480_median95max_px=quant(lerp),
                 notes='Project original static seeds and tracked centers with optical Z>2m. Float32 check only casts corrected centers and points. Mismatch illustration uses real raw box centers as range probes, not moving-actor poses. Recomputed PCA changes scale, orientation and downstream extents.')
    print(stats)
    save(ROOT/'camera_shift.json',stats)
if __name__=='__main__':main()
