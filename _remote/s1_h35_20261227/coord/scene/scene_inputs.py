"""Build source-row exact coordinate inputs. Takes only the training fit and linearly interpolates held raw timestamps."""
from pathlib import Path
import os,sys,json,hashlib,shutil
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
import numpy as np
from scipy.spatial import cKDTree
A=Path(__file__).resolve().parent
B=A.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
D=W/B.name/'coord/scene'
R=W/'s1_surface_20261226/D/runtime'
P=R/'inputs'
O=D/'inputs'
C=D/'cache'
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
    if p.exists():assert sha(p)==sha(q),p
    q.replace(p)
def link(p,q):
    assert p.exists()
    if q.is_symlink():assert q.resolve()==p.resolve()
    else:q.symlink_to(p.resolve())
cfg=read(R/'config_C.json')
T=np.loadtxt(P/'transform_matrix.txt')
assert sha(P/'transform_matrix.txt')=='0c4731e2d3b60d88570ec9e9744fa5b518654fc9afcfe3afa20d2c5e3d700ce6'
scale=float(np.linalg.norm(T[:3,0]))
TRAIN=[i for i in range(199) if i%5!=4]
source=B/'clone/space.json'
assert sha(source)=='ce1b37c764f0484dc94433e7c6b309999fe40736ba58d0105b60f5e910c738ca'
rawdata=read(source)
assert rawdata['rank']==159 and set(map(int,rawdata['offset_m']))==set(TRAIN)
dz=-np.interp(np.arange(199),TRAIN,[rawdata['offset_m'][str(i)] for i in TRAIN])
assert dz[30]==0
delta=dz[:,None]*T[:3,2]
def load_ply(p):
    with p.open('rb') as f:
        header=b''
        while not header.rstrip().endswith(b'end_header'):
            row=f.readline()
            assert row
            header+=row
        z=np.fromfile(f,dtype=[('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
    assert len(header)+z.nbytes==p.stat().st_size
    assert np.array_equal(z['normal'][:,0],z['time'])
    r=np.rint((z['time']+1.98)/.02).astype(int)
    assert np.isin(r,TRAIN).all() and abs(z['time']-(.02*r-1.98)).max()<6e-8
    return header,z,r
def as_pose(v,i):
    p=np.asarray(v,dtype=float);m=p.reshape(4,4)
    assert np.allclose(m[-1],[0,0,0,1])
    m[2,3]+=dz[i]
    return p.tolist()
def main():
    for p in [D,O,C,D/'observations/observations',O/'pose']:p.mkdir(parents=True,exist_ok=True)
    doc=dict(version='S1.scene065.z.raw030.v1',source=sha(source),reference_raw=30,train_raw=TRAIN,
             dz_m=dz.tolist(),delta_model=delta.tolist(),transform_sha256=sha(P/'transform_matrix.txt'),
             map_offset_used=False,rule='World translations add dz_m[raw] in meters once; trained raw = negative of offset_m. Held raw linearly interpolated. Keep original T.')
    save(D/'offsets.json',doc)
    assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
    data=read(cfg['front3_views'])
    for v in data:
        i=v['raw']
        for k in ('T_source_world_from_camera','T_world_from_camera','T_world_from_ego_exposure'):v[k]=as_pose(v[k],i)
    save(D/'views.json',data)
    print('offsets',sha(D/'offsets.json'),'views',sha(D/'views.json'),flush=True)
    for p in P.iterdir():
        if p.name=='pose':continue
        if p.name in ('transform_matrix.txt','explicit_timeline.json'):
            q=O/p.name
            assert not q.is_symlink()
            if not q.exists():shutil.copyfile(p,q)
            assert sha(q)==sha(p)
        elif p.suffix!='.ply':link(p,O/p.name)
    pose_hash={};ob_hash={};srcobs=Path(cfg['editable_observations'])
    for i in range(199):
        name=f'{65000+i:07}.txt'
        a=O/'pose'/name
        m=np.loadtxt(P/'pose'/name)
        m[2,3]+=dz[i]
        if not a.exists():np.savetxt(a,m,fmt='%.17g')
        assert np.array_equal(np.loadtxt(a),m)
        pose_hash[name]=sha(a)
        path=Path(f'observations/{i:03}.json')
        ob=read(srcobs/path)
        assert ob['raw']==i
        for k in ('ego_world','camera_pose_world'):ob[k]=as_pose(ob[k],i)
        for b in ob['boxes']:
            b['world_from_actor']=as_pose(b['world_from_actor'],i)
            b['center_world'][2]+=float(dz[i])
            assert np.allclose(b['center_world'],np.array(b['world_from_actor']).reshape(4,4)[:3,3],rtol=0,atol=5.1e-7)
        dst=D/'observations'/path
        save(dst,ob);ob_hash[str(path)]=sha(dst)
    records={}
    for p in sorted(P.glob('points3d*.ply')):
        h,arr,r=load_ply(p)
        z=arr['xyz'][:,2].astype(float)+dz[r]
        arr['xyz'][:,2]=z
        q=O/p.name
        assert not q.is_symlink()
        if not q.exists():q.write_bytes(h+arr.tobytes())
        assert q.read_bytes()==h+arr.tobytes()
        records[p.name]=dict(n=len(r),old=sha(p),new=sha(q),float32_rounding_max_m=float(abs(arr['xyz'][:,2]-z).max()))
    save(D/'sources.json',dict(script=sha(A/'scene_inputs.py'),poses=pose_hash,observations=ob_hash,ply=records,offsets=sha(D/'offsets.json'),views=sha(D/'views.json')))
    print('DONE',len(records),len(ob_hash),sha(D/'sources.json'))
if __name__=='__main__':main()
