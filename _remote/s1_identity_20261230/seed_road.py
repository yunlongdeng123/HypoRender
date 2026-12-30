"""Pinned SGCM and fused-road rebuild on 199 raw scans, with return-level provenance."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seed_select import *
from types import SimpleNamespace
from dataclasses import dataclass,asdict
from textwrap import dedent
from scipy.ndimage import minimum_filter

fitter=pin(R/'engine/scene/paper_sgcm.py','a125907f17e918f43d0060e49f67c42d8b9bf1f7471eabb2b90580b183af2be4')
ops=pin(W/'joint_layers_shadow_20261129/ops/prepare_cpu.py','094f1e2baaccaa8b3e4720765e63e0070a14b1f2323f9ee20f9487dfb901db73')
common=pin(W/'joint_layers_shadow_20261129/code/common.py','4aba8cc1a107771a08d90aa008a7fc9a1fa52a75c3d9070e02cf3a7a526e7ca4')
editable=pin(R/'base_code/editable_models.py','410f59ca6ae97135078efec180bcb62e4233c4ff2b14806b07a0d73d4c7ed633')
src=fitter.read_text()
exec(src[src.index('class SGCMGeometryError'):src.index('class SGCMController')])
sm=common.read_text()
exec(sm[sm.index('def project('):])
code=editable.read_text()
exec(dedent(code[code.index('    def reject_static('):code.index('    def regularization(')]))
def bank():
    b=SimpleNamespace()
    args=SimpleNamespace(**cfg)
    part=code[code.index('        self.actor_ids=list'):code.index('        for j in range(len(self.actor_ids)):')]
    # The prior runtime used all 199 frames for scaled birth checks and a 160 subset for unscaled seeds.
    block=dedent(part).replace('if raw%5!=4:self.seed_body_boxes.append(entry)','self.seed_body_boxes.append(entry)')
    start=block.index('self.register_buffer(');end=block.index('pos=np.zeros(',start)
    exec(block[:start]+block[end:],dict(self=b,args=args,json=json,np=np,Path=Path,Rotation=Rotation))
    b.body_diag=max(np.linalg.norm(x[3]-x[2])/2 for x in b.body_boxes)
    check(len(b.seed_body_boxes)==len(b.body_boxes)>0 and len(b.body_by_raw)==199,'body timeline')
    return b

def clouds():
    x=load(paths(0))[0]
    y=[load(paths(a))[0] for a in act]
    keep=cKDTree(np.concatenate(y)).query(x,k=1,eps=0,distance_upper_bound=.1,workers=2)[0]>=.1
    return x,y,keep

def fit():
    x,y,keep=clouds()
    anchor=np.loadtxt(frame_paths(0)[1]);inv=np.linalg.inv(anchor)
    points=transform_points(x[keep],inv)
    bounds=[]
    for group in y:
        a=transform_points(group,inv)
        bounds.append(np.stack((a.min(0),a.max(0))))
    plane,stats=fit_ground_plane(points,bounds,SGCMConfig.from_args(SimpleNamespace(**cfg)))
    plane=transform_plane(plane,T@anchor)
    if plane[:3]@T[:3,2]<0:plane=-plane
    return plane,stats

def camera(i):
    c=arrays(R/f'cache/camera_{i:03}.npz')
    m=labels(i,0)
    check(not m['road_ok'].any(),'front road override',i)
    c['labels']=np.where((m['train']==0)&~m['static_ok'],255,m['train']).astype('u1')
    return c

def frame(i,plane):
    c=camera(i)
    tr,K=projection(i)
    pts,ego=scan(i)
    w=np.eye(4);w[:3]=(tr@np.linalg.inv(ego)@np.linalg.inv(T))[:3]*scale
    check(np.array_equal(K.astype('f'),c['k']) and int(c['raw'])==i and
          np.allclose(w,c['w2c'],atol=1.e-6,rtol=0),'camera',i)
    xy,z,valid=project(pts,tr,K)
    beam=np.flatnonzero(valid)
    xy=xy[valid];z=z[valid]
    y,x=xy[:,1],xy[:,0]
    dep=np.zeros((320,480),'f');dep[y,x]=z*scale
    check(np.array_equal(dep,c['depth'][0]),'native depth raster',i)
    bg=minimum_filter((c['labels']==0).astype('u1'),5,mode='constant',cval=1)>0
    clear=np.ones(len(pts),bool)
    p=candidate(i)
    clear[arrays(pin(p,PROOF['files'][p.name]))['blocked']]=False
    pos=world(world(pts[beam],ego),T)
    ok=bg[y,x]&~c['sky'][y,x]&(z>.5)&(z<80)&(abs(pos@plane[:3]+plane[3])/scale<.25)
    ok&=clear[beam]
    check(n(ok)>0,'missing road',i)
    return pos[ok].astype('f'),c['gt'][:,y[ok],x[ok]].T,np.full(n(ok),i,'i2'),beam[ok].astype('i4')

def fuse(plane):
    parts=[]
    for i in RAW:
        parts.append(frame(i,plane))
        if i%70==0:space(i)
    points,colors,raws,beam=map(np.concatenate,zip(*parts))
    del parts
    check(set(np.unique(raws))==set(RAW),'road coverage')
    # Keep native 20 cm voxels, medians, normal fit and depth rules. Unknown and
    # RGB-only pixels may neither supply a surface nor be treated as known vehicles.
    src=ops.read_text()
    alg=src[src.index('# Fuse only actual'):src.index('pool_stats={}')]
    alg=alg.replace('cam=allcams[raw]','cam=camera(raw)').replace('hidden=(lab>0)&','hidden=(lab>0)&(lab<255)&')
    check('hidden=(lab>0)&(lab<255)&' in alg,'unknown target guard')
    env=dict(np=np,project=project,scale=scale,plane=plane,ROOT=S,TRAIN=RAW,cKDTree=cKDTree,
             camera=camera,points=points,colors=colors,raws=raws)
    for p in [C/'road_map.npz']+[C/f'road_target_{i:03}.npz' for i in RAW]:safe(p)
    exec(compile(alg,'<pinned 199-frame surface fusion>','exec'),env)
    # source_raw in the map is only a color witness. Retain every contributor as
    # (scan, original beam) in CSR cell order for independent replay.
    order=env['order']
    indptr=np.r_[env['indices'],len(order)].astype('i4')
    store(S/'road_sources.npz',raw=raws[order],beam=beam[order],indptr=indptr)
    return len(raws),env['target_counts']

def native():
    b=bank()
    x,_,keep=clouds()
    native=keep.copy()
    native[keep]=~reject_static(b,model(x[keep]))
    ordinary=model(x[native])
    z=arrays(C/'road_map.npz')
    good=np.flatnonzero((z['views']>=2)&(z['rmse_m']<.12))
    ids=good[np.linspace(0,len(good)-1,min(16384,len(good))).astype(int)]
    ids=ids[~reject_static(b,z['xyz'][ids])]
    check(len(ids)>0,'road seeds')
    full=np.concatenate((ordinary,z['xyz'][ids]))
    check(not reject_static(b,full).any(),'body overlap')
    return full,native,ids,n(keep),len(b.body_boxes)
def capture():
    xyz,base,ids,near,boxes=native()
    rows=arrays(S/'pcd_rows.npz')
    uid=np.full(len(base),-1,dtype='<i8')
    uid[base]=np.arange(n(base))
    supply=rows['owner']==0
    # The capture-time guard was already applied to all source rows before
    # sampling. Preserve the original runtime UID/ordering check with zero removals.
    drop=np.zeros(len(xyz),bool)
    store(S/'seed_rows.npz',uid=uid,raw=rows['raw'][supply],beam=rows['beam'][supply],kept=base,native=base,road_ids=ids)
    mask_path=S/'native_capture_mask.npz'
    store(mask_path,xyz_model=np.ascontiguousarray(xyz,dtype='<f4'),remove=drop)
    record=dict(version='capture199-v1',native_mask_sha256=digest(mask_path),
             native_seed_count=len(xyz),ordinary_before=n(base),ordinary_after=n(base),
             newly_removed=n(drop),observed_road_before=len(ids),observed_road_after=len(ids),
             total_after=len(xyz),kept_lineage_i64_sha256=sha(np.flatnonzero(~drop).astype('<i8').tobytes()),
             seed_rows_sha256=digest(S/'seed_rows.npz'),reference_static_sha256=digest(paths(0)),
             road_map_sha256=digest(C/'road_map.npz'),dynamic_count=DYNAMIC,static_ply=STATIC,after_distance=near,
             dynamic_by_owner={a:n(rows['owner']==a) for a in act},first_stage_cap=DYNAMIC+(CAP-DYNAMIC)//2,
             source=digest(__file__),selection=digest(S/'selection.json'),body_count=boxes,training_raws=199,
             retention_note='Padded all-type foreground excluded at source before writing PLY. Full timeline body filtering and loader distance recomputed. Supplementary road rows retain measured source IDs in road_sources.npz.')
    save(S/'native_selection.json',record)
    return record
def main():
    space('road')
    marker=bind()
    selection=read(S/'selection.json')
    check(selection['manifest']==marker and selection['source']==digest(HERE/'seed_select.py'),'changed labels')
    for name,h in selection['files'].items():pin(O/name,h)
    plane,stats=fit()
    check(np.isfinite(plane).all(),'fit')
    save(S/'plane.json',dict(plane_model=plane.tolist(),scale=scale,stats=stats,algorithm=digest(fitter)))
    print('SGCM',stats,flush=True)
    num,targets=fuse(plane)
    space('fused')
    record=capture()
    z=arrays(C/'road_map.npz')
    check(bind()==marker,'changed labels')
    files=[S/f for f in ('plane.json','selection.json','native_capture_mask.npz','native_selection.json',
             'pcd_rows.npz','seed_rows.npz','road_sources.npz','sources.json')]+[C/'road_map.npz']+[C/f'road_target_{i:03}.npz' for i in RAW]
    info=dict(source=digest(__file__),manifest=marker,plane=digest(S/'plane.json'),fusion=digest(ops),projection=digest(common),
              cameras=199,targets=199,road_points=num,cells=len(z['xyz']),multiview=n(z['views']>=2),
              usable=n((z['views']>=2)&(z['rmse_m']<.12)),counts=targets,files={str(p.relative_to(S)):digest(p) for p in files})
    save(S/'geometry.json',info)
    print('native',record['ordinary_after'],record['observed_road_before'],record['body_count'],num,targets)
    space('native')
if __name__=='__main__':main()

