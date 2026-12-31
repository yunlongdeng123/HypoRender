"""Frozen observation cohorts, CPU only. All labels resolved before reading predictions for attribution."""
import os,sys,shutil,hashlib,json,math
from pathlib import Path
from collections import Counter
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
N=W/HERE.name
S=W/'s1_scan_20261230'
OUT=N/'cohort'
F='CAM_FRONT'
L='CAM_FRONT_LEFT'
R='CAM_FRONT_RIGHT'
PINS={}
def sha(data):return hashlib.sha256(data).hexdigest()
def get(path,h=None):
    raw=path.read_bytes()
    digest=sha(raw)
    if h is not None:assert digest==h,path
    PINS[path.name]=digest
    return json.loads(raw)
def space():
    assert min(shutil.disk_usage(p).free for p in ('/',N))>1e10
def save(name,doc,verify=False):
    space()
    OUT.mkdir(exist_ok=True)
    p=OUT/name
    assert p.resolve()==p and p.parent==OUT
    data=(json.dumps(doc,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode()
    if verify or p.exists():assert p.read_bytes()==data
    else:
        with p.open('xb') as h:h.write(data)
    print(name,len(data),sha(data),flush=True)
    return sha(data)
def load(tag):
    base,h={'S10':(S,'7948b7750384478d5e93a6a3a32ae4eee1e97ee28494d00c114ffbdeaae8d652'),
            'G10':(N,'61807ca92086d523928c1e0e030141657b50b6b22a3bdbf2bac0e1d3d4714b7f')}[tag]
    summary=get(base/'score/summary.json',h)
    PINS[tag]=PINS.pop('summary.json')
    objects=[]
    for name,digest in sorted(summary['provenance']['blocks'].items()):
        if not name.startswith('block_'):continue
        objects.extend(get(base/'score'/name,digest)['objects'])
        PINS.pop(name)
    assert len(objects)==2517
    return objects,summary
def key(r):return r['actor'],r['raw'],r['camera']
def positions():
    data=get(W/'s1_multiview_a9_20261204/data/frames.json','b74b71ce838bd40b6195b2ff3eb2c4fcbaef15f5a22047a15ad38dd3ec53a6d0')
    roster=get(S/'runtime/evidence/actor_roster.json','f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db')
    alias={v:'a'+str(int(k)-1) for k,v in roster.items()}
    pose={}
    for i,t in enumerate(data):
        for o in t['objects']:
            if o['track_id'] not in alias:continue
            a=alias[o['track_id']]
            assert (a,i) not in pose and o['type']==1
            pose[a,i]=t['timestamp_us'],(np.asarray(t['T_world_from_ego'])@np.r_[o['center_vehicle'],1])[:3]
    return pose,alias
def velocity(v,a,i,l=0,r=1,dim=2,fixed=False):
    if any((a,j) not in v for j in range(i+l,i+r+1)):return None
    t,x=v[a,i+l];u,y=v[a,i+r]
    if abs((u-t)*1e-6/(r-l)-.1)>.005:return None
    return float(np.linalg.norm(x[:dim]-y[:dim])/((r-l)*.1 if fixed else (u-t)*1e-6))
def make():
    space()
    tags=get(HERE.parent/'s1_robust_20261230/common.json','60ca2b4ea01f9f4d9b9a407aebdc215694c724f0e81e976b4c3d82caef64a65c')['mapping']['common']
    objects,summary=load('G10')
    pose,alias=positions()
    meta={key(y):y for x in objects for y in [x['scores']] if y['actor'] in tags}
    rows=[]
    for (a,i,c),r in meta.items():
        if r['pixels_480']<128:continue
        speed=velocity(pose,a,i)
        area=meta.get((a,i,F),{}).get('pixels_480',0)
        fast=speed is not None and speed>=4
        group=('other' if not fast else 'front' if c==F else 'right' if c==R else
               'left_paired' if area>=128 else 'left_only')
        rows.append(dict(actor=a,raw=i,camera=c,pixels_480=r['pixels_480'],front_pixels=area,
                         speed_mps=speed,fast=fast,group=group))
    assert len(rows)==2079 and len(set(map(key,rows)))==2079
    assert Counter(r['group'] for r in rows)=={'front':405,'left_paired':75,'left_only':75,'other':1524}
    return rows
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    save('keys.json',make(),'--verify' in sys.argv)
