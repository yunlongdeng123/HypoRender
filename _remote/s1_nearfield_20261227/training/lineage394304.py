"""Map persistent lineage 394304 to source PLY and capture index. CPU, read-only input."""
from pathlib import Path
import json,hashlib
import numpy as np
root=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
R=W/'s1_surface_20261226/D/runtime'
P=R/'inputs'
B=W/'S1_front3_vehicle_box_only_20261210/checks'
C=W/'S1_front3_capture_screen_20261210/checks'
L=W/'s1_nearfield_20261227/lidar'
j=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lineage=394304
prep=j(B/'native_selection.json')

assert sha(P/'points3d.ply')==prep['reference_static_sha256']
assert sha(B/'native_capture_mask.npz')==prep['native_mask_sha256']==j(R.parent/'job/formal_R/capture_box_initialization.json')['mask_sha256']

with np.load(B/'native_capture_mask.npz') as a:
    assert lineage<prep['ordinary_before'] and not a['remove'][lineage]
    model=a['xyz_model'][lineage].astype(float)
    initial=a['xyz_model'][~a['remove']].astype(float)
T=np.loadtxt(P/'transform_matrix.txt')
loc=(np.linalg.inv(T)@np.r_[model,1])[:3]
with (P/'points3d.ply').open('rb') as f:
    while f.readline().strip()!=b'end_header':pass
    rawply=np.fromfile(f,dtype=[('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
assert len(rawply)==prep['original_ply']
dist=np.linalg.norm(rawply['xyz']-loc,axis=1)
sel=np.where(dist<1e-4)[0]
print(loc,sel,dist.min(),rawply[sel])

assert len(sel)==1
ix=int(sel[0])
f,=[f for f in j(P/'explicit_timeline.json')['frames'] if abs(rawply['time'][ix]-f['model_time'])<1e-6]
r=f['raw']
ego=np.loadtxt(P/'pose'/(f['id']+'.txt'))
scan_path=P/'velodyne'/(f['id']+'.bin')
scan=np.fromfile(scan_path,dtype='<f4').reshape(-1,6)
w=scan[:,:3]@ego[:3,:3].T+ego[:3,3]
ds=np.linalg.norm(w-loc,axis=1)
rr=int(ds.argmin())
print(f,scan.shape,rr,ds[rr],scan[rr],w[rr],(loc-ego[:3,3])@ego[:3,:3])
meta=j(L/'sweeps.json')
anchor=np.array(meta['anchor'])

assert ds[rr]<.001 and (ds<.001).sum()==1 and r%5!=4
file=L/f'top/{r:03}.npz'
assert sha(file)==next(t['sha'] for t in meta['frames'] if t['raw']==r)
with np.load(file) as s:
    ids=np.flatnonzero(s['beam']==int(scan[rr,5]))
    u,=ids
    point=s['origin'][u]+s['r'][u]*s['unit'][u]+anchor
    assert np.linalg.norm(point-loc)<.001 and s['allow'][u]
    lidar=dict(beam=int(s['beam'][u]),first_range_m=float(s['r'][u]),second_range_m=float(s['r2'][u]),
               match_m=float(np.linalg.norm(point-loc)),first_allowed=bool(s['allow'][u]))
scale=np.linalg.norm(T[:3,0])
with np.load(B/'native_capture_mask.npz') as z:
    d0=np.sort(np.linalg.norm(z['xyz_model']-model,axis=1))[:4]/scale
    assert d0[0]<1e-8
road=np.load(R/'cache/road_map.npz')
delta=(road['xyz']-model)@np.linalg.inv(T[:3,:3]).T
pool=np.flatnonzero((road['views']>=2)&(road['rmse_m']<.12))
xy=np.linalg.norm(delta[:,:2],axis=1)
p=pool[xy[pool].argmin()]
valid=pool[xy[pool]<.3]
rm=dict(id=int(p),distance_xy_m=float(xy[p]),dz_m=float(delta[p,2]),
        views=int(road['views'][p]),rmse_m=float(road['rmse_m'][p]),
        candidates_30cm=int(len(valid)),median_dz_m=float(np.median(delta[valid,2])))
views=j(Path(j(R/'config_C.json')['front3_views']))
projected={}
for i in [1,10,20,30,39,43,44,45]:
    for v in [a for a in views if a['raw']==i and a['camera'] in ('CAM_FRONT','CAM_FRONT_LEFT')]:
        pt=np.linalg.inv(v['T_source_world_from_camera'])@np.r_[loc,1]
        row={'optical_depth_m':float(pt[2])}
        if pt[2]>.2:
            x,y,_=(np.array(v['K'])@pt[:3]/pt[2]+.5).astype(int)
            row.update(xy480=[int(x),int(y)])
            if 4<=x<476 and 4<=y<316 and i%5!=4:
                sem=np.load(v['semantic'])
                row['sem_road_of_81']=int((sem[y-4:y+5,x-4:x+5]==0).sum())
                with np.load(v['depth']) as a:
                    row['center_depth_m']=float(a['depth'][y,x])
        projected[f"{i:03}_{v['camera']}"]=row
groups={}
for i in [0,1,3,6,8,12,16,20,30,40,45,60]:
    assert i%5!=4
    pose=np.loadtxt(P/'pose'/f'0065{i:03}.txt')
    v=np.fromfile(P/'velodyne'/f'0065{i:03}.bin',dtype='<f4').reshape(-1,6)
    dz=v[:,:3]@pose[:3,:3].T+pose[:3,3]-loc
    sub=dz[np.linalg.norm(dz[:,:2],axis=1)<.3,2]
    if len(sub):groups[i]=dict(n=len(sub),dz_median_m=float(np.median(sub)),dz_min_m=float(sub.min()),dz_max_m=float(sub.max()))
out=dict(source=sha(Path(__file__)),lineage=lineage,pre_capture_original_seeds=prep['ordinary_before'],
         mask_sha=prep['native_mask_sha256'],ply_sha=prep['reference_static_sha256'],
         transform_sha=sha(P/'transform_matrix.txt'),scan_sha=sha(scan_path),road_sha=sha(R/'cache/road_map.npz'),sweep_sha=sha(file),
         ply_row=ix,model=model.tolist(),world=loc.tolist(),ply_match_m=float(dist[ix]),capture=f,
         scan_row=rr,ego=scan[rr,:3].tolist(),scan_match_m=float(ds[rr]),lidar=lidar,projected=projected,
         pre_filter_knn_m=d0[1:].tolist(),estimated_initial_sigma_m=float(np.sqrt((d0[1:]**2).mean())),
         nearest_road_map=rm,training_sweeps_within_30cm_xy=groups,
         notes=['All row indexes start at zero. Original native seed precedes road supplements.',
                'Height offsets are relative to the source point. Same XY radius is a neighborhood, not a repeated exact point.',
                'Initial sigma is a CPU estimate using the three nearest other native seeds before capture filtering.',
                'Optical depth for raw044 is the seed projected BEFORE training, not the trained descendants.'])
print(out)
(root/'lineage394304.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')

