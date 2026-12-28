"""Rebuild native training geometry in an isolated cache. Runs the pinned SGCM and fusion formulas on CPU."""
from scene_inputs import *
import math,time,resource
from dataclasses import dataclass,asdict
from types import SimpleNamespace
from scipy.ndimage import minimum_filter
fitter=R/'engine/scene/paper_sgcm.py'
legacy=W/'joint_layers_shadow_20261129'
ops=legacy/'ops/prepare_cpu.py'
common=legacy/'code/common.py'
assert sha(fitter)=='a125907f17e918f43d0060e49f67c42d8b9bf1f7471eabb2b90580b183af2be4'
assert sha(ops)=='094f1e2baaccaa8b3e4720765e63e0070a14b1f2323f9ee20f9487dfb901db73'
assert sha(common)=='4aba8cc1a107771a08d90aa008a7fc9a1fa52a75c3d9070e02cf3a7a526e7ca4'
src=fitter.read_text()
exec(src[src.index('class SGCMGeometryError'):src.index('class SGCMController')])
sm=common.read_text()
exec(sm[sm.index('def project('):])
def clouds():
    x=load_ply(O/'points3d.ply')[1]['xyz'].astype(float)
    y=[load_ply(p)[1]['xyz'].astype(float) for p in sorted(O.glob('points3d_dynamic_*.ply'))]
    keep=cKDTree(np.concatenate(y)).query(x,k=1,distance_upper_bound=.1,workers=2)[0]>=.1
    return x,y,keep
def fit():
    x,y,keep=clouds()
    anchor=np.loadtxt(O/'pose/0065000.txt');inv=np.linalg.inv(anchor)
    points=transform_points(x[keep],inv)
    bounds=[]
    for a in y:
        q=transform_points(a,inv)
        bounds.append(np.stack((q.min(0),q.max(0))))
    plane,stats=fit_ground_plane(points,bounds,SGCMConfig.from_args(SimpleNamespace(**cfg)))
    plane=transform_plane(plane,T@anchor)
    if plane[:3]@T[:3,2]<0:plane=-plane
    save(D/'plane.json',dict(plane_model=plane.tolist(),scale=scale,stats=stats,origin=sha(D/'sources.json'),algorithm=sha(fitter)))
    return plane
def frame(raw,plane):
    name=f'{65000+raw:07}.txt'
    path=R/f'cache/camera_{raw:03}.npz'
    with np.load(path) as z:
        c={k:z[k] for k in z.files}
    rec={k:np.fromstring(v,sep=' ') for k,v in (line.split(':',1) for line in (O/f'calib/{name}').read_text().splitlines())}
    tr=np.eye(4);tr[:3]=rec['Tr_velo_to_cam_0'].reshape(3,4)
    k=rec['P0'].reshape(3,4)[:,:3].copy();k[:2]/=4
    assert np.array_equal(k.astype('f'),c['k']) and int(c['raw'])==raw
    def matrix(ego):
        p=np.eye(4);p[:3]=(tr@np.linalg.inv(ego)@np.linalg.inv(T))[:3]*scale
        return p
    old=matrix(np.loadtxt(P/'pose'/name))
    assert np.allclose(old,c['w2c'],rtol=0,atol=1e-6)
    ego=np.loadtxt(O/'pose'/name)
    w=matrix(ego)
    assert abs(old[:3,3]-w[:3,3]-w[:3,:3]@delta[raw]).max()<1e-12
    c['w2c']=w.astype('f')
    dst=C/path.name
    if not dst.exists():np.savez_compressed(dst,**c)
    with np.load(dst) as z:
        assert all(np.array_equal(v,z[key]) for key,v in c.items())
    if raw not in TRAIN:return
    pts=np.fromfile(O/f'velodyne/{65000+raw:07}.bin',dtype='f').reshape(-1,6)[:,:3]
    cam=pts@tr[:3,:3].T+tr[:3,3];z=cam[:,2];uv=cam@k.T;uv=uv[:,:2]/np.maximum(z[:,None],1e-12)
    valid=(z>0)&(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320)
    xy=uv[valid].astype(int);zz=z[valid];pts=pts[valid]
    dep=np.zeros((320,480),np.float32);dep[xy[:,1],xy[:,0]]=zz*scale
    assert np.array_equal(dep,c['depth'][0])
    bg=minimum_filter((c['labels']==0).astype(np.uint8),5,mode='constant',cval=1)>0
    world=pts@ego[:3,:3].T+ego[:3,3];model=world@T[:3,:3].T+T[:3,3]
    road=bg[xy[:,1],xy[:,0]]&~c['sky'][xy[:,1],xy[:,0]]&(zz>.5)&(zz<80)&(abs(model@plane[:3]+plane[3])/scale<.25)
    return model[road].astype('f'),c['gt'][:,xy[road,1],xy[road,0]].T,np.full(int(road.sum()),raw,np.int16)
def camera(i):
    with np.load(C/f'camera_{i:03}.npz') as z:
        return {k:z[k] for k in ['sky','labels','depth','w2c','k']}
def main():
    t=time.time()
    plane=fit()
    print('plane',plane,flush=True)
    part=[]
    for i in range(199):
        a=frame(i,plane)
        if a is not None:part.append(a)
        if not i%25:print(i,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    points,colors,raws=map(np.concatenate,zip(*part));del part
    assert set(np.unique(raws))==set(TRAIN)
    src=ops.read_text()
    fusion=src[src.index('# Fuse only actual'):src.index('pool_stats={}')].replace('cam=allcams[raw]','cam=camera(raw)')
    env=dict(np=np,project=project,scale=scale,plane=plane,ROOT=D,TRAIN=TRAIN,cKDTree=cKDTree,camera=camera,points=points,colors=colors,raws=raws)
    exec(compile(fusion,'<pinned original road fusion>','exec'),env)
    z=np.load(C/'road_map.npz');usable=(z['views']>=2)&(z['rmse_m']<.12)
    assert np.isin(z['source_raw'],TRAIN).all()
    assert np.isfinite(z['xyz']).all() and np.isfinite(z['normal']).all()
    assert np.allclose(np.linalg.norm(z['normal'],axis=1),1,atol=1e-6)
    files=[C/f'camera_{i:03}.npz' for i in range(199)]+[C/'road_map.npz']+[C/f'road_target_{i:03}.npz' for i in TRAIN]
    info=dict(source=sha(A/'scene_ground.py'),inputs=sha(D/'sources.json'),plane=sha(D/'plane.json'),fusion=sha(ops),projection=sha(common),
              cameras=199,targets=160,road_points=len(points),cells=len(usable),multiview=int((z['views']>=2).sum()),usable=int(usable.sum()),
              counts=env['target_counts'],bytes=sum(p.stat().st_size for p in files),files={p.name:sha(p) for p in files})
    save(D/'geometry.json',info)
    print('done',{k:v for k,v in info.items() if k!='files'},time.time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main()
