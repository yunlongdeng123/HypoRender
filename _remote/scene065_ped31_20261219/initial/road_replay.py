"""Recompute every selected road color from training frames. Exclude protected pixels."""
import hashlib
import json
import resource

import numpy as np
from scipy.ndimage import minimum_filter

import guard as g
import masks


def key(points, scale):
    # Same voxel quantization as joint_layers_shadow/ops/prepare_cpu.py.
    p = np.floor(points/(.2*scale)).astype(np.int64)
    g.require((np.abs(p)<4096).all(), 'voxel bounds')
    return (p[:,0]*8192+p[:,1])*8192+p[:,2]


def frame(root, raw, trans, scale, plane):
    g.require(raw in g.TRAIN, 'validation is never a road color witness')
    name = f'{65000+raw:07d}'
    calib = root/f'inputs/calib/{name}.txt'
    records = {k:np.fromstring(v,sep=' ') for k,v in (line.split(':',1) for line in calib.read_text().splitlines())}
    k = records['P0'].reshape(3,4)[:,:3].copy()
    k[:2] /= 4
    tr = records['Tr_velo_to_cam_0'].reshape(3,4)
    ego = np.loadtxt(root/f'inputs/pose/{name}.txt')
    lidar = np.fromfile(root/f'inputs/velodyne/{name}.bin',dtype=np.float32).reshape(-1,6)[:,:3]
    cam = lidar @ tr[:3,:3].T + tr[:3,3]
    z = cam[:,2]
    uv = cam @ k.T
    uv = uv[:,:2]/np.maximum(z[:,None],1.e-12)
    valid = (z>.5)&(z<80)&(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320)
    xy,pts = uv[valid].astype(int),lidar[valid]
    view = masks.view(root,raw,'CAM_FRONT',None,None,legacy=True)
    mask = g.protect(raw,view)
    with np.load(root/f'cache/camera_{raw:03d}.npz',allow_pickle=False) as f:
        gt,sky = f['gt'],f['sky']
    bg = minimum_filter((view.objects==0).astype(np.uint8),5,mode='constant',cval=1)>0
    world = pts @ ego[:3,:3].T + ego[:3,3]
    model = world @ trans[:3,:3].T + trans[:3,3]
    road = bg[xy[:,1],xy[:,0]] & ~sky[xy[:,1],xy[:,0]] & (abs(model@plane[:3]+plane[3])/scale<.25)
    x,y = xy[road].T
    return key(model[road].astype(np.float32),scale),gt[:,y,x].T,mask[y,x]


def run():
    root = g.OLD
    trans, scale, _ = g.geometry(root)
    ids = np.array(g._read(root/'evidence/road_initialization_latest.json')['road_ids'])
    with np.load(root/'cache/road_map.npz',allow_pickle=False) as z:
        plane = z['plane'].astype(np.float64)
        keys = key(z['xyz'][ids],scale)
        base = z['rgb'][ids]
    g.require(np.all(np.diff(keys)>0),'road voxel order')
    data = []
    raw_count = []
    for raw in sorted(g.TRAIN):
        vox,rgb,unsafe = frame(root,raw,trans,scale,plane)
        dest = np.searchsorted(keys,vox).clip(max=len(keys)-1)
        hit = keys[dest]==vox
        data.append((dest[hit].astype(np.int32),rgb[hit],unsafe[hit]))
        raw_count.append([raw,int(hit.sum()),int(unsafe[hit].sum())])
        if raw%20==0:print(raw,sum(s[1] for s in raw_count),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    owners,colors,blocked = [np.concatenate([row[i] for row in data]) for i in range(3)]
    del data
    order = np.argsort(owners,kind='stable')
    counts = np.bincount(owners,minlength=len(ids))
    g.require(counts.min()>0,'missing source voxels')
    begin = np.r_[0,np.cumsum(counts)]
    full = np.empty_like(base)
    fixes = {}
    fallbacks = []
    for i in range(len(ids)):
        ix = order[begin[i]:begin[i+1]]
        full[i] = np.median(colors[ix],0)
        clean = ix[~blocked[ix]]
        if len(clean)!=len(ix):
            if not len(clean):
                fallbacks.append(i)
            new = np.median(colors[clean],0) if len(clean) else np.full(3,.5,np.float32)
            if not np.array_equal(new,base[i]):
                fixes[i]=new.tolist()
    print('original diff rows',int(np.any(full!=base,1).sum()),'max',float(abs(full-base).max()),flush=True)
    g.require(np.array_equal(full,base),'replayed median differs')
    out = dict(status='TRAIN_ROAD_REPLAY', gate_sha256=g.digest(g.HERE/'gate.json'),
               code_sha256={n:g.digest(g.HERE/n) for n in ('road_replay.py','masks.py')},
               selected=len(ids), contributors=len(owners), excluded=int(blocked.sum()),
               affected_rows=int(np.unique(owners[blocked]).size), updated_rows=len(fixes),
               original_max_abs_rgb=float(abs(full-base).max()), fallback_zero_sh=sorted(fallbacks),
               raw_train_count=len(raw_count), raw_train_hash=hashlib.sha256(json.dumps(raw_count).encode()).hexdigest(),
               rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, corrections=fixes)
    print({k:v for k,v in out.items() if k not in ('corrections','fallback_zero_sh')},flush=True)
    with (g.HERE/'road_replay.json').open('x') as f:
        json.dump(out,f,allow_nan=False,separators=(',',':'))


if __name__=='__main__':
    run()
