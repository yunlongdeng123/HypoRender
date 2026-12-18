"""Scene 065 CPU adapter. Geometry is in the source map frame, metres.
No rendered RGB, generated depth or translated view enters LiDAR paint.
"""
import hashlib, json, os, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
cv2.setNumThreads(1)
J=Path(__file__).resolve().parent.parent
W=J.parent
D=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065'
P=W/'scene065_edit_20261213/metric/progressive/full_right10_01'
VIEWS=W/'S1_full_scene_retrain_20261206/prepared/views.json'
MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
NAMES=('front','front_left','front_right')
FOUR=(39,51,58,77)
WINDOWS={**{'probe%d'%i:i-12 for i in FOUR},'clip':44}
R=J/'data'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert read(p)==v,p
        return
    t=p.with_suffix('.new')
    t.write_text(json.dumps(v,allow_nan=False,sort_keys=True)+'\n')
    os.replace(t,p)
def picture(path,bgr):
    if path.exists():
        assert np.array_equal(cv2.imread(str(path),-1),bgr)
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        t=path.with_suffix('.temp.png')
        assert cv2.imwrite(str(t),bgr,[cv2.IMWRITE_PNG_COMPRESSION,2])
        os.replace(t,path)
    return sha(path)
plan=read(P/'plan.json')
assert plan['checkpoint']==MODEL and plan['case']=='right10'
views={(v['raw'],v['camera'][4:].lower()):v for v in read(VIEWS)}
actors=read(D/'instances/instances_info.json')
ped=next(int(k) for k,v in actors.items() if v['id']=='hwjbzpqVKF5st6Cw21qCyg')
def boxes(i):
    for k,it in actors.items():
        a=it['frame_annotations']
        if i in a['frame_idx']:
            t=a['frame_idx'].index(i)
            yield int(k),np.array(a['obj_to_world'][t]),np.array(a['box_size'][t])
def cam(i,c):
    v=views[i,c]
    K=np.diag([4.,4.,1.])@np.array(v['K'])
    T=np.array(v['T_source_world_from_camera'])
    x=np.loadtxt(D/f'intrinsics/{NAMES.index(c)}.txt').ravel()
    Kraw=np.array([[x[0],0,x[2]],[0,x[1],x[3]],[0,0,1]])
    assert abs(Kraw-K).max()<1.e-4
    target=T.copy()
    if 27<=i<=89:
        r=read(P/f'native/right10/{c}/raw{i:03d}/receipt.json')
        delta=plan['rows'][i]['ego_delta_map_m']
        assert r['edit']['ego_delta']==delta and v['frame_timestamp_us']==plan['rows'][i]['timestamp_us']
        target[:3,3]+=delta
        assert np.max(np.abs(target[:3,:3]-np.array(r['camera'])[:3,:3]))<1e-8
    return K,Kraw,x[4:9],T,target
def zbuffer(world,T,K):
    xyz=(world-T[:3,3])@T[:3,:3]
    z=xyz[:,2]
    ids=np.flatnonzero(z>1.)
    uv=xyz[ids]@K.T
    uv=np.floor(uv[:,:2]/uv[:,2:]).astype(int)
    good=(uv[:,0]>=0)&(uv[:,0]<1920)&(uv[:,1]>=0)&(uv[:,1]<1280)
    ids,uv=ids[good],uv[good]
    pix=uv[:,1]*1920+uv[:,0]
    order=np.lexsort((z[ids],pix))
    order=order[np.r_[True,np.diff(pix[order])!=0]]
    return ids[order],uv[order]
def sweep(i):
    f=R/f'sweeps/{i:03}.npz'
    m=f.with_suffix('.json')
    if m.exists():
        r=read(m)
        assert sha(f)==r['sha'] and sha(__file__)==r['adapter']
        return r
    raw=D/f'lidar/{i:03}.bin'
    e=D/f'ego_pose/{i:03}.txt'
    lidar=np.fromfile(raw,np.float32).reshape(-1,14)
    pose=np.loadtxt(e)
    xyz=lidar[:,3:6]@pose[:3,:3].T+pose[:3,3]
    ids=np.full(len(xyz),-1,dtype='i')
    local=xyz.copy()
    rt=0.
    for k,p,size in sorted(boxes(i),key=lambda b:np.prod(b[2])):
        near=(np.abs(xyz-p[:3,3])<np.linalg.norm(size)*.5+.1).all(1)&(ids==-1)
        idx=np.flatnonzero(near)
        pt=(xyz[idx]-p[:3,3])@p[:3,:3]
        mask=(abs(pt)<=size*.5+.05).all(1)
        if not mask.any():continue
        idx=idx[mask]
        local[idx]=pt[mask]
        ids[idx]=k
        rt=max(rt,float(np.max(abs(pt[mask]@p[:3,:3].T+p[:3,3]-xyz[idx]))))
    assert rt<1e-5
    color=np.zeros((len(ids),3),np.uint8)
    best=np.full(len(ids),9999.)
    rows={}
    for c in NAMES:
        K,kr,dist,T,target=cam(i,c)
        orig=D/f'images/{i:03}_{NAMES.index(c)}.jpg'
        rgb=cv2.undistort(cv2.imread(str(orig)),kr,dist,None,K)
        assert rgb.shape==(1280,1920,3)
        hits,pix=zbuffer(xyz,T,K)
        cost=abs(pix[:,0]-K[0,2])
        use=cost<best[hits]
        h=hits[use];best[h]=cost[use]
        color[h]=rgb[pix[use,1],pix[use,0],::-1]
        if 27<=i<=89:
            photo=R/f'photo/{i:03}_{c}.png'
            affine=np.array([[1024/1920,0,-.5],[0,576/1080,-200*(576/1080)-.5],[0,0,1]])
            rows[c]=dict(photo=str(photo),source_sha=sha(orig),sha=picture(photo,rgb),
                         K=K.tolist(),K_out=(affine@K).tolist(),T_original=T.tolist(),T_target=target.tolist(),
                         timestamp_s=views[i,c]['timestamp_s'])
    painted=best<9999
    assert painted.sum()>1000
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.tmp.npz')
    np.savez(tmp,local=local[painted],actor=ids[painted],rgb=color[painted])
    os.replace(tmp,f)
    r=dict(raw=i,sha=sha(f),lidar=sha(raw),pose=sha(e),adapter=sha(__file__),views=rows,
           received=len(ids),colored=int(painted.sum()),actor_count=int((ids[painted]>=0).sum()),
           ped31_raw=int((ids==ped).sum()),ped31_colored=int((ids[painted]==ped).sum()),roundtrip_m=rt)
    write(m,r)
    return r
def cloud(i):
    # 21 measured sweeps, actor points live in object coordinates until this step.
    out=[]
    transforms={k:p for k,p,_ in boxes(i)}
    for t in range(i-10,i+11):
        f=R/f'sweeps/{t:03}.npz'
        assert sha(f)==read(f.with_suffix('.json'))['sha']
        with np.load(f) as a:
            xyz,tags,rgb=a['local'],a['actor'],a['rgb']
        keep=tags<0
        for k in np.unique(tags):
            if k<0 or k not in transforms:continue
            loc=tags==k
            p=transforms[k]
            xyz[loc]=xyz[loc]@p[:3,:3].T+p[:3,3]
            keep|=loc
        out.append((xyz[keep],rgb[keep],tags[keep]))
    return [np.concatenate(v) for v in zip(*out)]
def audit(i):
    xyz,rgb,tags=cloud(i)
    out={}
    for c,v in read(R/f'sweeps/{i:03}.json')['views'].items():
        K,T=np.array(v['K']),np.array(v['T_target'])
        idx,uv=zbuffer(xyz,T,K)
        ok=uv[:,1]>=200
        idx,uv=idx[ok],uv[ok]
        out[c]=dict(samples=len(idx),ped31=int((tags[idx]==ped).sum()),actor=int((tags[idx]>=0).sum()))
        assert len(idx)>5000
        # Point-only diagnostic. Never used for model inference.
        if i in FOUR:
            canvas=np.zeros((1080,1920,3),np.uint8)
            canvas[uv[:,1]-200,uv[:,0]]=rgb[idx,::-1]
            picture(R/f'diagnostic/{c}_{i}.png',canvas)
    return out
def main():
    rows=[]
    for i in range(17,100):
        r=sweep(i)
        rows.append(r)
        if i%5==0:print(i,r['colored'],r['ped31_colored'],flush=True)
    smoke={str(i):audit(i) for i in FOUR}
    windows={k:list(range(i,i+25)) for k,i in WINDOWS.items()}
    assert set(range(48,65))<=set(windows['clip'])
    info=dict(case='right10',adapter=sha(__file__),views=sha(VIEWS),instances=sha(D/'instances/instances_info.json'),
              plan=sha(P/'plan.json'),checkpoint=MODEL,windows=windows,
              sweep_hashes={str(i):sha(R/f'sweeps/{i:03}.json') for i in range(17,100)},
              native_photos=sum(len(x['views']) for x in rows),max_roundtrip_m=max(x['roundtrip_m'] for x in rows),
              colored=sum(x['colored'] for x in rows),ped31_colored=sum(x['ped31_colored'] for x in rows),
              key_geometry=smoke,scope='CPU geometry. No CUDA rasterization or generation. Rigid compensation for humans is approximate.')
    write(J/'checks/inputs.json',info)
    print('complete',info['native_photos'])
if __name__=='__main__':main()
