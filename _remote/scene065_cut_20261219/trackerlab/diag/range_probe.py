"""Physical a17 range intervention. No image resize to synthesize a distance."""
import argparse
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parent
T = D.parent
J = T.parent
sys.path[:0] = [str(T), str(J)]
from world import Scene, read, write, unit, contacts, sat, ARM, TRACK
from benchmark import actors
from inputs import require, triplet, sha, CV_ORDER
from reuse import MODEL

TIMES = (60, 70, 75, 85)
GAPS = (1, 2, 4, 6, 8, 12, 15)
INDEX = '879c80b20c3ecc0cf12c76525837d31c08deb16b083154cb096070454c261791'
TID = 'YvA59bBZRRmPjWGrqz0zGg'
BOUND = np.array([[-.5, -.5], [479.5, -.5], [479.5, 319.5], [-.5, 319.5]], 'f')


def physics():
    root = J.parent/'hugsim_alignment_20261206'
    p = root/'data/physics/map_tracks.json.gz'
    if not p.exists():
        p = root/'restore_assets/data/physics/map_tracks.json.gz'
    require(sha(p) == TRACK, 'wrong physics')
    return json.loads(gzip.decompress(p.read_bytes()))['frames']


def hull(view, xyz):
    Tm, K = (np.asarray(view[n]) for n in ('T_map_camera', 'K'))
    require(np.allclose(Tm[:3,:3].T@Tm[:3,:3], np.eye(3), atol=1.e-5), 'nonrigid camera')
    xyz = (xyz-Tm[:3,3])@Tm[:3,:3]
    require(np.min(xyz[:,2]) > .02, 'near-plane crossing')
    proj = xyz@K.T
    poly = cv2.convexHull((proj[:,:2]/proj[:,2:]).astype('f'))
    area, cut = cv2.intersectConvexConvex(poly, BOUND)
    total = cv2.contourArea(poly)
    require(total > 0, 'degenerate projection')
    xy = None
    if area > .001:
        pts = cut.reshape(-1, 2)
        xy = np.round(np.r_[pts.min(0), pts.max(0)].astype('d'), 3).tolist()
    return dict(hull_px=round(total, 2), in_frame_px=round(max(0., area), 2),
                fraction=round(float(np.clip(area/total, 0, 1)), 6), xyxy=xy)


def state(sc, idx, i, archived):
    frame = idx['frames'][i//5]
    require(frame['raw']==i, 'image index')
    Tm = np.array(frame['T_map_ego'])
    center = Tm@[ARM, 0., .9, 1.]
    ego = [*center[:2], math.atan2(Tm[1,0], Tm[0,0])]
    derived = dict(ego=ego, a17=sc.cut[i].tolist(), a3=sc.log[i]['a3'])
    if archived is None:
        return derived
    a = archived[i]['actors']
    require(archived[i]['raw']==i and set(a)==set(derived), 'actor roster')
    require(all(np.max(np.abs(np.subtract(p, a[k]))) < 1e-8 for k,p in derived.items()),
            'ego/cut-in mismatch')
    p = J/idx['case']/('raw%03d'%i)/'sensor.json'
    require(sha(p)==frame['sensor_sha256'] and read(p)['actors']==a, 'sensor at base position')
    return a


def cases(sc, idx, i, fr, archived):
    base = state(sc, idx, i, archived)
    g0 = sc.metrics(i, base)
    rec = idx['frames'][i//5]
    require(fr['timestamp_us']==rec['timestamp_us'] and set(rec['rig'])==set(CV_ORDER), 'source time/rig')
    target, = [b for b in fr['boxes'] if b['track_id']==TID]
    z = target['xyz'][2]+fr['map_offset'][2]
    u = unit(base['ego'][2])
    c,s = unit(base['a17'][2])
    corners = np.array(list(itertools.product((-.5,.5),repeat=3))) * target['dimensions']
    corners = corners@np.array([[c,s,0],[-s,c,0],[0,0,1]])
    rows = []
    for g in [None, *GAPS]:
        off = float(g-g0['gap_m']) if g is not None else 0.
        pose = np.array(base['a17'])
        pose[:2] += off*u
        a = dict(base, a17=pose.tolist())
        roster = dict(sc.log[i], **a)
        metrics = sc.metrics(i, a)
        require(abs(metrics['lateral_m']-g0['lateral_m']) < 1e-9 and pose[2]==base['a17'][2], 'yaw/lateral')
        require(abs(metrics['gap_m']-g0['gap_m']-off) < 1e-9, 'wrong distance')
        require(not contacts(None, roster, sc.dims[i]), 'actor contact')
        def rect(k):
            return np.r_[roster[k], sc.dims[i][k][:2]]
        sep, actor = min((float(sat(rect('a17'),rect(k))),k) for k in roster if k!='a17')
        require(sep > 0., 'overlap')
        xyz = corners + [*pose[:2], z]
        views = {k:hull(rec['rig'][k], xyz) for k in CV_ORDER}
        require(views['front']['in_frame_px'] > 500, 'front missing')
        rows.append(dict(raw=i, name='origin' if g is None else 'gap%02d'%g, actors=a,
                         offset_m=off, gap_m=round(metrics['gap_m'],6), lateral_m=round(metrics['lateral_m'],6),
                         nearest_sep_axis_m=round(sep,6), nearest_actor=actor, projection=views))
    by_dist = sorted(rows,key=lambda x:x['gap_m'])
    areas = [r['projection']['front']['hull_px'] for r in by_dist]
    require(np.all(np.diff(areas)<0), 'nonmonotone front projection')
    return rows


def plan(require_archive=True):
    require(__debug__, 'enable validation')
    require(sha(T/'inputs.json') == INDEX, 'replay changed')
    idx, sc, frames = read(T/'inputs.json'), Scene(), physics()
    require(idx['checkpoint']==MODEL, 'different 35K checkpoint')
    archive = None
    if require_archive:
        roll = J/idx['case']/'rollout.json'
        require(sha(roll)==idx['rollout'], 'wrong history')
        archive = read(roll)['states']
    rows = [r for i in TIMES for r in cases(sc,idx,i,frames[i],archive)]
    require(len(rows)==len(TIMES)*(len(GAPS)+1), 'range probes incomplete')
    audit = J/'trackwhy/audit.json'
    logged = read(audit)['cases']['diff115/L1']
    require(logged['source']==idx['rollout'], 'wrong visibility audit')
    for r in rows:
        if r['offset_m']==0:
            i = r['raw']
            v = logged['steps'][i//5]
            require(v['raw']==i and abs(v['gap_m']-r['gap_m'])<=1.e-5 and
                    v['bgr']==idx['frames'][i//5]['variants']['actual']['bgr'] and
                    np.max(abs(actors(sc,r)['a17']-v['xy']))<1.e-5,'target in source audit')
            r['reference'] = dict(owner_px=dict(zip(('front_left','front','front_right'),v['px'])),
                                  front_owner_xyxy=v['roi'],bottom_margin_px=v['bottom_margin_px'])
    return dict(schema='a17-range-1',inputs_sha256=INDEX,rollout=idx['rollout'],audit=sha(audit),
                world_sha256=TRACK,checkpoint=MODEL,code=sha(Path(__file__)),
                archive_checked=archive is not None,source='native',rendered=False,
                times=TIMES,gaps_m=GAPS,rows=rows)


def render(proof):
    # Never import or initialize the CUDA service in preflight.
    from run import Service
    import subprocess
    subprocess.run(['nvidia-smi','-L'],check=True)
    idx = read(T/'inputs.json')
    out = D/'range_renders'
    out.mkdir(exist_ok=True)
    svc = Service('sensor',out,'launch.sh')
    try:
        for r in proof['rows']:
            i = r['raw']
            rec = idx['frames'][i//5]
            dst = out/('raw%03d'%i)/r['name']
            p = svc.call(dict(raw=i,actors=r['actors'],timestamp_us=rec['timestamp_us'],out=str(dst)))
            require(p['checkpoint']==MODEL and p['raw']==i and p['actors']==r['actors']
                    and p['timestamp_us']==rec['timestamp_us'] and not p['diffusion'], 'world mismatch')
            require(sha(dst/'sensor.json')==p['receipt_sha256'], 'sensor receipt')
            imgs,px = {},{}
            for k,rig in rec['rig'].items():
                v = p['views'][k]
                require(v['exposure_s']==rig['exposure_s'] and all(np.allclose(v[key],rig[key],atol=1e-8,rtol=0)
                        for key in ('K','T_map_camera')), 'camera drift')
                path = dst/(k+'.png')
                require(v['path']==str(path), 'unexpected image path')
                imgs[k] = (path,v['sha256'])
                px[k] = v['owner_px']['a17']
            require(px['front']>500,'no rendered foreground')
            v = triplet(imgs)
            if not r['offset_m']:
                require(v['bgr']==rec['variants']['native']['bgr'], 'zero shift not reproduced')
                require(px==r['reference']['owner_px'] and p['views']['front']['owner_boxes']['a17']==
                        r['reference']['front_owner_xyxy'],'target ownership at zero shift')
            r.update(variant=v,owner_px=px,sensor_sha256=p['receipt_sha256'])
            print(i,r['name'],px,flush=True)
    finally:
        svc.close()
    for i in TIMES:
        group = [r for r in proof['rows'] if r['raw']==i]
        require(len({r['variant']['bgr'] for r in group})==len(group), 'stale frame')
    proof.update(rendered=True,renderer='native_35k_gpu',origin_bgr_verified=len(TIMES))
    write(D/'range_ready.json',proof)


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--offline',action='store_true',help='projection only from archived ego poses without SSH')
    mode.add_argument('--render',action='store_true',help='requires GPU and a verified server preflight')
    a = p.parse_args()
    cv2.setNumThreads(1)
    result = plan(not a.offline)
    dest = D/('range_offline.json' if a.offline else 'range_probe.json')
    if a.render:
        require(read(dest)==json.loads(json.dumps(result)), 'regenerate preflight')
        render(result)
    else:
        write(dest,result)
    for r in result['rows']:
        if r['raw']==75 or not r['offset_m']:
            print(r['raw'],r['name'],r['gap_m'],[v['fraction'] for v in r['projection'].values()])
    print(len(result['rows']), 'snapshots')

if __name__ == '__main__':
    main()
