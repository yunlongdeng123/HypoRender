"""Use the actual deterministic SGCM plane fit before and after the coordinate correction.
First-stage mask and potential voxel count diagnostics. No cache writes."""
from entrances import *
from dataclasses import dataclass,asdict
from scipy.ndimage import minimum_filter
import math
source=R/'engine/scene/paper_sgcm.py'
code=source.read_text()
exec(code[code.index('class SGCMGeometryError'):code.index('class SGCMController')])
def fit(step):
    cfg0=SGCMConfig.from_args(SimpleNamespace(**cfg))
    x,r=loadply(P/'points3d.ply');x[:,2]+=shift[r]*step
    actors=[]
    for f in sorted(P.glob('points3d_dynamic_*.ply')):
        y,s=loadply(f);y[:,2]+=shift[s]*step;actors.append(y)
    keep=cKDTree(np.concatenate(actors)).query(x,distance_upper_bound=.1,workers=2)[0]>=.1
    anchor=np.loadtxt(P/'pose/0065000.txt');anchor[2,3]+=shift[0]*step
    inv=np.linalg.inv(anchor)
    points=transform_points(x[keep],inv)
    bounds=[]
    for y in actors:
        a=transform_points(y,inv)
        bounds.append(np.stack((a.min(0),a.max(0))))
    plane,stats=fit_ground_plane(points,bounds,cfg0)
    plane=transform_plane(plane,T@anchor)
    if plane[:3]@T[:3,2]<0:plane=-plane
    return plane,stats
def main():
    t=time.time()
    full=[fit(i) for i in range(2)]
    old,new=[k[0] for k in full]
    cache=np.load(R/'cache/road_map.npz')
    previous=cache['plane'].astype(float)
    if previous[:3]@old[:3]<0:previous=-previous
    print(old,new,previous,'error',abs(old-previous).max())
    print(full)
    report=dict(offsets=sha(ROOT/'space.json'),fitter=sha(source),roadmap=sha(R/'cache/road_map.npz'),
                old=full[0][1],new=full[1][1],planes_model=[old.tolist(),new.tolist(),previous.tolist()],original_vs_cached_max=float(abs(old-previous).max()))
    rows=[];cells=[[],[]]
    for n,r in enumerate(train):
        name=f'{65000+r:07d}'
        lidar=np.fromfile(P/f'velodyne/{name}.bin',dtype=np.float32).reshape(-1,6)[:,:3]
        rec={k:np.fromstring(v,sep=' ') for k,v in (line.split(':',1) for line in (P/f'calib/{name}.txt').read_text().splitlines())}
        tr=rec['Tr_velo_to_cam_0'].reshape(3,4)
        ego=np.loadtxt(P/f'pose/{name}.txt')
        with np.load(R/f'cache/camera_{r:03d}.npz') as c:
            lab=c['labels'];sky=c['sky']
        k=rec['P0'].reshape(3,4)[:,:3].copy();k[:2]/=4
        cam=lidar@tr[:3,:3].T+tr[:3,3];z=cam[:,2];uv=cam@k.T;uv=uv[:,:2]/np.maximum(z[:,None],1e-12)
        valid=(z>.5)&(z<80)&(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320)
        x,y=uv[valid].astype(int).T
        bg=(minimum_filter((lab==0).astype(np.uint8),5,mode='constant',cval=1)>0)[y,x]&~sky[y,x]
        m=model(lidar[valid][bg]@ego[:3,:3].T+ego[:3,3])
        a=abs(m@old[:3]+old[3])/scale<.25
        b=abs((m+delta[r])@new[:3]+new[3])/scale<.25
        for k,v in enumerate((m[a],m[b]+delta[r])):
            cell=np.floor(v.astype('f')/(.2*scale)).astype('i')
            assert (abs(cell)<(1<<19)).all()
            code=(cell[:,0].astype(np.int64)<<40)+(cell[:,1].astype(np.int64)<<20)+cell[:,2]
            cells[k].append(np.unique(code))
        rows.append([r,a.sum(),b.sum(),(a&~b).sum(),(b&~a).sum()])
        if not n%40:print(r,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    a=np.array(rows)
    report['selection_fields']=['old','new','lost','gained']
    report['selected']={name:a[k,1:].sum(0).tolist() for name,k in {'early':a[:,0]<55,'late':a[:,0]>=55,'all':a[:,0]>=0}.items()}
    report['voxels']=[]
    for k in [0,1]:
        _,v=np.unique(np.concatenate(cells[k]),return_counts=True)
        report['voxels'].append(dict(cells=len(v),multiview=int((v>=2).sum())))
    print(report['selected'],report['voxels'],len(cache['xyz']),int((cache['views']>=2).sum()))
    report['old_cache']=[len(cache['xyz']),int((cache['views']>=2).sum())]
    report['notes']='Uses cached 480x320 legacy masks and foreground labels, original camera coordinates, fresh PLY SGCM fit, same 25 cm eligibility and 20 cm voxel rules. Counts only. Requires all fused attributes and witnesses to be regenerated.'
    save(ROOT/'ground_shift.json',report)
if __name__=='__main__':main()
