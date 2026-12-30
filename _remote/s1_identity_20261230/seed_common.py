"""Scene 065, CPU-only deterministic full-timeline initialization. See seed_check.py for replay."""
import os
import sys
import hashlib
import json
import math
import shutil
import resource
from collections import Counter, defaultdict
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{4,5})
sys.dont_write_bytecode=True
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
R=W/'s1_vehicle_full_20261230/runtime'
DATA=R/'inputs'
SCENE=W/'s1_h35_20261227/coord/scene'
MV=W/'s1_multiview_a9_20261204/data'
FOCUS=W/'s1_mask_roster_20261230/laser'
BASE=W/'s1_identity_20261230'
S=BASE/'seeds'
C=S/'cache'
O=S/'inputs'
RAW=list(range(199))
STATIC=482771
DYNAMIC=672078
CAP=997952
SEED=17065
DT=np.dtype([('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
def check(x,*args):
    if not x:raise ValueError(' '.join(map(str,args)))
def n(x):return int(np.count_nonzero(x))
def read(p):return json.loads(Path(p).read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def pin(p,h):
    check(digest(p)==h,'changed input',p)
    return p
def space(stage):
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    free=min(shutil.disk_usage(p).free for p in ('/',S))
    size=sum(p.stat().st_size for p in S.rglob('*') if p.is_file())
    print(stage,'free',free,'seed_bytes',size,'rss_peak',rss,flush=True)
    check(free>11_000_000_000 and rss<2_000_000_000 and size<6_000_000_000,'resource limit')
def safe(p):
    check(p.resolve()==p and (S in p.parents or (p.parent==HERE and p.name.startswith('seed'))),'write guard',p)
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
def save(p,obj):
    raw=json.dumps(obj,sort_keys=True,indent=1,allow_nan=False).encode()+b'\n'
    tmp=safe(p.with_suffix('.part'))
    tmp.write_bytes(raw);tmp.replace(safe(p))
def store(p,**fields):
    tmp=safe(p.with_suffix('.part'))
    with tmp.open('wb') as f:np.savez(f,**fields)
    tmp.replace(safe(p))
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def paths(a):
    return O/(f'points3d_dynamic_{a:03}.ply' if a else 'points3d.ply')
def header(count):
    lines=['ply','format binary_little_endian 1.0',f'element vertex {count}']
    for name in 'x y z nx ny nz red green blue time'.split():
        lines.append('property '+('uchar' if name in ('red','green','blue') else 'float')+' '+name)
    return ('\n'.join(lines+['end_header',''])).encode()
def load(p):
    with p.open('rb') as f:
        count=int(f.read(128).splitlines()[2].split()[-1]);f.seek(0)
        h=header(count);check(count>0 and f.read(len(h))==h and p.stat().st_size==len(h)+count*DT.itemsize,p)
        d=np.fromfile(f,dtype=DT)
    check(np.all(d['normal']==d['time'][:,None]) and not d['rgb'].any() and np.isfinite(d['xyz']).all(),p)
    raw=np.rint((d['time'].astype(float)+1.98)/.02).astype('i2')
    check(np.isin(raw,RAW).all() and np.max(abs(raw*.02-1.98-d['time']))<6e-8,'timeline',p)
    return d['xyz'].astype(float),raw
def frame_paths(i):
    return [DATA/f'{kind}/0065{i:03}.{ext}' for kind,ext in (('velodyne','bin'),('pose','txt'),('calib','txt'))]
def candidate(i):return S/f'sources/{i:03}.npz'
def mask(i,k):return BASE/f'masks/{i:03}_{k}.npz'
def labels(i,k):
    m=arrays(mask(i,k))
    for key in ('train','physical'):
        check(m[key].shape==(320,480) and m[key].dtype==np.uint8 and np.isin(m[key],[0,255]+act).all(),'labels',i,k)
    if k:check(np.array_equal(m['train'],m['physical']),'side grid',i,k)
    return m
def projection(i):
    f=frame_paths(i)[2]
    rec={k:np.fromstring(v,sep=' ') for k,v in (line.split(':',1) for line in f.read_text().splitlines())}
    tr=np.eye(4);tr[:3]=rec['Tr_velo_to_cam_0'].reshape(3,4)
    K=rec['P0'].reshape(3,4)[:,:3].copy();K[:2]/=4
    return tr,K
def model(x):return (np.pad(x,((0,0),(0,1)),constant_values=1)@T.T)[:,:3]
def world(pts,ego):return pts@ego[:3,:3].T+ego[:3,3]
cfg=read(pin(R/'config_C.json','a350681ec9e98f541361559cde0f2419126a605205d5f7f5256d72e4ceef1cda'))
act=cfg['dynamic_actor_ids']
roster={int(k):v for k,v in read(pin(R/'evidence/actor_roster.json','f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db')).items()}
links=read(pin(W/'hugsim_alignment_20261206/data/actor_mapping.json','5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1'))['owner_to_track']
check(len(act)==len(set(roster[a] for a in act))==16 and all(links[str(a)]==roster[a] for a in act),'track map')
lookup={v:k for k,v in roster.items()}
source=read(pin(SCENE/'sources.json','47957e4b3432e71ef2c0052a501c095883c0c22192a34870e6d58711c4b6966f'))
laser=read(pin(FOCUS/'index.json','26d91761f21d49018362b7451190b7daf3dc5b39db76ec8dac8d17705a587916'))
timeline=read(pin(DATA/'explicit_timeline.json','8bb9b7a114421ff8093a97343d0270d8e059d263645078157581b348b4774a3a'))
offsets=read(pin(DATA/'s1_dz.json',source['offsets']))
T=np.loadtxt(pin(DATA/'transform_matrix.txt',offsets['transform_sha256']))
scale=float(np.linalg.norm(T[:3,0]))
check(laser['actors']==act and not timeline['holdout_raws'] and len(timeline['frames'])==199,'train timeline')
check(np.array_equal(np.array(offsets['dz_m'])[:,None]*T[:3,2],offsets['delta_model']),'single offset')
for p,h in laser['inputs'].items():pin(Path(p),h)
def scan(i):
    lidar,pose,_=frame_paths(i)
    pts=np.fromfile(lidar,dtype='<f4').reshape(-1,6)[:,:3]
    return pts,np.loadtxt(pin(pose,source['poses'][pose.name]))
def box_audit(pts,frame):
    """Unexpanded acquisition OBB, no other OBB within 5 cm. Foreground excludes all object types."""
    tree=cKDTree(pts)
    blocked=np.zeros(len(pts),np.uint16)
    owner=np.zeros(len(pts),np.uint8)
    for b in frame['objects']:
        center=np.asarray(b['center_vehicle'])
        half=np.asarray(b['dimensions'])/2
        angle=b['heading_vehicle'];c=math.cos(angle);s=math.sin(angle)
        ids=np.asarray(tree.query_ball_point(center,np.linalg.norm(half+.05)+1.e-6),dtype=int)
        off=(pts[ids]-center)@np.array(((c,-s,0),(s,c,0),(0,0,1)))
        blocked[ids[(np.abs(off)<=half+.05).all(1)]]+=1
        if b['type']==1:
            core=(np.abs(off)<=half).all(1)&(off[:,2]>-half[2]+.20)
            owner[ids[core]]=lookup.get(b['track_id'],254)
    owner[blocked!=1]=0
    return blocked>0,owner

