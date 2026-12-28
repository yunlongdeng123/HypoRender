"""Step-zero neighborhood audit. No learned scene tensors, RGB optimization or held-out views."""
from pathlib import Path
import os, time, hashlib, json
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
R=W/'s1_surface_20261226/D/runtime'
P=R/'inputs'
J=W/'s1_nearfield_20261227'
M=J/'lidar'
O=W/ROOT.parent.name/'clone'
O.mkdir(exist_ok=True,parents=True)
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,d):
    q=Path(str(path)+'.tmp')
    q.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n');q.replace(path)
cfg=read(R/'config_C.json')
train=[i for i in range(199) if i%5!=4]
def main():
    import cv2
    cv2.setNumThreads(1)
    t=time.time()
    v=read(cfg['capture_box_receipt'])
    assert sha(cfg['capture_box_mask'])==v['native_mask_sha256'] and sha(P/'points3d.ply')==v['reference_static_sha256']
    with np.load(cfg['capture_box_mask']) as z:
        centers=z['xyz_model'].astype(float)
        keep=~z['remove']
    T=np.loadtxt(P/'transform_matrix.txt')
    inv=np.linalg.inv(T)
    allpts=centers@inv[:3,:3].T+inv[:3,3]
    n=v['ordinary_before']
    ids=np.arange(n)[keep[:n]]
    assert len(ids)==v['ordinary_after']
    q=allpts[ids]
    with (P/'points3d.ply').open('rb') as f:
        while f.readline().strip()!=b'end_header':pass
        ply=np.fromfile(f,dtype=[('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
    ds,indices=cKDTree(ply['xyz']).query(q,k=2,workers=2)
    assert ds[:,0].max()<1e-4
    raw=np.round((1.98+ply['time'][indices[:,0]])/.02).astype('i')
    assert set(raw)==set(train)
    unique=ds[:,1]>1e-4
    print('matched',len(q),sum(unique),ds[:,0].max(),flush=True)
    s=cKDTree(allpts).query(q,k=4,workers=2)[0][:,1:]
    sigma=np.sqrt((s**2).mean(1))
    road=np.load(R/'cache/road_map.npz')
    assert np.isin(road['source_raw'],train).all()
    reliable=(road['views']>=2)&(road['rmse_m']<.12)
    m=road['xyz'][reliable].astype(float)@inv[:3,:3].T+inv[:3,3]
    rraw=road['source_raw'][reliable]
    vct=cKDTree(m[:,:2])
    delta=np.full(len(ids),np.nan)
    nearest=np.full(len(ids),np.nan)
    count=np.zeros(len(ids),int)
    for j in range(0,len(ids),8192):
        ix=slice(j,j+8192)
        d,i=vct.query(q[ix,:2],k=16,workers=2)
        ok=(d<=.3)&(rraw[i]!=raw[ix,None])
        count[ix]=ok.sum(1)
        valid=ok.any(1)
        e=np.where(ok,q[ix,2,None]-m[i,2],np.nan)
        delta[ix][valid]=np.nanmedian(e[valid],axis=1)
        nearest[ix][valid]=np.min(np.where(ok,d,np.inf),axis=1)[valid]
    print('road map',len(m),sum(count>=3),flush=True)
    sem=np.full(len(ids),-1,int)
    edge=np.zeros(len(ids),int)
    road_core=np.zeros(len(ids),bool)
    pole=np.zeros(len(ids),bool)
    road_flag=np.zeros(len(ids),bool)
    optical=np.full(len(ids),np.nan)
    clock=read(cfg['front3_views'])
    for c in clock:
        if c['raw']%5==4:continue
        name=c['semantic']
        assert sha(name)==c['input_sha256']['semantic']
        ymap=np.load(name)
        core=cv2.erode((ymap==0).astype('B'),np.ones((9,9),'B'))>0
        ok=cv2.imread(c['valid'],0)>0
        T1=np.array(c['T_source_world_from_camera'])
        ii=np.flatnonzero(raw==c['raw'])
        xyz=(q[ii]-T1[:3,3])@T1[:3,:3]
        uvz=xyz@np.asarray(c['K']).T
        x,y=np.floor(uvz[:,:2]/np.maximum(uvz[:,2:],1e-6)+.5).astype(int).T
        good=(uvz[:,2]>.2)&(x>=0)&(x<480)&(y>=0)&(y<320)
        x,y,ii,z=x[good],y[good],ii[good],uvz[good,2]
        good=ok[y,x]
        x,y,ii,z=x[good],y[good],ii[good],z[good]
        labels=ymap[y,x]
        pole[ii]|=np.isin(labels,[5,6,7])
        road_flag[ii]|=labels==0
        edge_dist=np.minimum.reduce([x+1,480-x,y+1,320-y])
        better=edge_dist>edge[ii]
        idx=ii[better]
        edge[idx]=edge_dist[better]
        sem[idx]=labels[better]
        road_core[idx]=core[y[better],x[better]]
        optical[idx]=z[better]
    np.savez(O/'seeds.npz',ids=ids,xyz=q,raw=raw,unique=unique,sem=sem,edge=edge,road_core=road_core,pole=pole,road_flag=road_flag,
             sigma=sigma,delta=delta,count=count,nearest=nearest,optical=optical)
    print('done',time.time()-t,'road',sum(sem==0),'core',sum(road_core),'poles',sum(pole))
if __name__=='__main__':main()

