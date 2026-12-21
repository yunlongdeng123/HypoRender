"""Paired measured-camera and unedited S1-35K controls. No counterfactual labels in frames()."""
import argparse
import gzip
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parent
T = D.parent
J = T.parent
sys.path[:0] = [str(J), str(T)]
import world
from inputs import triplet, CV_ORDER, MODEL, sha, read, require
import benchmark

GEO = "bbebabefee31bd2de35cc56b8a76bfdca64e5725324d95ef2a12aa1e9d84a8fe"
VIEWS = "193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4"
MANIFEST = "3fae7267bd9ad9ece9f036894fdcdd87c90978a8fd6d1f45694a37888f44aeed"
V35 = J.parent/'S1_front3_vehicle_box_only_20261210'
TRAIN = J.parent/'S1_full_scene_retrain_20261206/prepared/views.json'
STRIPS = V35/'extension40/media/step_035000'
DATA = J.parent/'hugsim_alignment_20261206/data'
if not DATA.exists():
    DATA = DATA.parent/'restore_assets/data'
REGISTRY = J.parent/'scene065_edit_20261213/candidates.json'
if not REGISTRY.exists():
    REGISTRY = REGISTRY.parent/'metric/candidates.json'
KEYS = ('front_left', 'front', 'front_right')
TAG = {'a17':18, 'a3':4, 'a9':10}
PHASES = (0,4)
CACHE = D/'real_data'
INDEX = CACHE/'pairs.json'
cv2.setNumThreads(1)


@lru_cache(None)
def scene():
    return world.Scene()


def truth(raw):
    """Evaluation only. Return [right,forward] in the common benchmark frame."""
    require(type(raw) is int and 0 <= raw < 199, 'raw')
    return benchmark.actors(scene(), {'raw':raw,'actors':{'ego':scene().log[raw]['ego']}})


def score(step, target='a17'):
    """Use the original assignment rule with the names exchanged, not duplicated."""
    xy = truth(step['raw'])
    xy['a17'], xy[target] = xy[target], xy['a17']
    return benchmark.classify(step, xy)


def paths():
    p = DATA/'physics/map_tracks.json.gz'
    v = DATA/'geometry/views.json'
    require(sha(v)==GEO and sha(p)==world.TRACK,'camera poses/tracks')
    ls = json.loads(gzip.decompress(p.read_bytes()))['frames']
    source = read(v)
    require(len(source)==597 and len(ls)==199,'roster')
    views = {(x['raw'],x['camera'][4:].lower()):x for x in source}
    owners = read(DATA/'actor_mapping.json')['track_to_owner']
    aliases = read(REGISTRY)['aliases']
    require(all(owners[aliases[a]]==tag for a,tag in TAG.items()),'identity')
    return ls, views, aliases


def pose(raw, name, log, v):
    require((v['W'], v['H'])==(480,320) and v['camera']=='CAM_'+name.upper()
            and (raw%5!=4 or not v['train']) and v['raw']==raw==log['raw']
            and v['frame_timestamp_us']==log['timestamp_us'],'geometry')
    K = np.array(v['K'])
    K[:2,2] -= .5
    A = np.array(v['T_source_world_from_camera'])
    A[:3,3] += log['map_offset']
    return dict(K=K.tolist(), T_map_camera=A.tolist(), exposure_s=v['timestamp_s'])


def points(raw, logs, a, cam):
    """Projection proxy only. Interpolate a log 3-D box at one exposure, no segmentation."""
    def center(frame):
        b = next(x for x in frame['boxes'] if x['track_id']==a)
        return np.r_[np.add(b['xyz'],frame['map_offset']),b['yaw'],b['dimensions']]
    p,q = logs[raw:raw+2]
    u = (cam['exposure_s']*1e6-p['timestamp_us'])/(q['timestamp_us']-p['timestamp_us'])
    require(0<u<1, 'exposure time')
    b = center(p)
    delta = center(q)-b
    delta[3] = world.wrap(delta[3])
    b = b+u*delta
    A = np.eye(3)
    A[:2,:2] = world.rot(b[3])
    return b, A


def projection(b, A, cam):
    # Exact ray-box intersection on a fixed 4 px grid including near-plane clipping.
    K = np.asarray(cam['K'])
    P = np.asarray(cam['T_map_camera'])
    y,x = np.mgrid[1:320:4,1:480:4]
    rays = np.stack([x,y,np.ones_like(x)],-1) @ (P[:3,:3]@np.linalg.inv(K)).T @ A
    origin = (P[:3,3]-b[:3]) @ A
    with np.errstate(divide='ignore'):
        t = (np.array([-1.,1.])[:,None,None,None]*b[4:]/2 - origin)/rays
    mask = np.minimum(*t).max(-1).clip(.01) < np.maximum(*t).min(-1)
    return int(mask.sum())


def geometry(raw, logs, views, aliases):
    log = logs[raw]
    rig = {name:pose(raw,name,log,views[raw,name]) for name in CV_ORDER}
    speed,rate = scene().motion(raw)
    entry = dict(raw=raw,timestamp_us=log['timestamp_us'],T_map_ego=scene().poses[raw].tolist(),
                 speed=speed,yaw_rate=rate,rig=rig)
    centers = truth(raw)
    check = {}
    for key in TAG:
        check[key] = dict(xy_m=np.round(centers[key],4).tolist(),
            box_rays={n:projection(*points(raw,logs,aliases[key],cam),cam) for n,cam in rig.items()})
    return entry,check


def preflight():
    logs, views, aliases = paths()
    prefix = read(T/'inputs.json')['frames'][:3]
    output = []
    for phase in PHASES:
        for raw in range(phase, 131+phase, 5):
            entry, check = geometry(raw, logs, views, aliases)
            if raw in [0,5,10]:
                q = prefix[raw//5]
                require(q['timestamp_us']==entry['timestamp_us'] and q['rig']==entry['rig']
                         and np.allclose(q['T_map_ego'],entry['T_map_ego'],rtol=0,atol=1e-8),
                         'unmodified prefix')
            output.append((entry, check))
    return output


def png(path, data):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.partial')
        tmp.write_bytes(data)
        tmp.replace(path)
    require(path.read_bytes()==data,'cache drift')
    return path,sha(path)


def load(view, field):
    path = Path(view[field])
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest()==view['input_sha256'][field], 'archived '+field)
    return content


def pixels(raw, pack, strip_row):
    require(strip_row['raw']==raw and strip_row['file']==f'raw{raw:03}.png', 'strip ID')
    strip_path = STRIPS/strip_row['file']
    require(sha(strip_path)==strip_row['sha256'],'35K digest')
    bgr = cv2.imread(str(strip_path))
    require(bgr.shape==(320,1440,3),'strip resolution')
    folder = CACHE/f'raw{raw:03}'
    paths = {'real':{}, 'native':{}}
    measures = {}
    for i,name in enumerate(KEYS):
        v = pack[raw,name]
        src = load(v,'image')
        require(hashlib.sha256(src).hexdigest()==v['sha256'],'camera digest')
        real = cv2.imdecode(np.frombuffer(src,np.uint8),cv2.IMREAD_COLOR)
        native = np.ascontiguousarray(bgr[:,480*i:480*(i+1)])
        require(real.shape==native.shape==(320,480,3) and not np.array_equal(native,real), 'pair raster')
        paths['real'][name] = png(folder/('real_'+name+'.png'),src)
        ok,buf = cv2.imencode('.png',native,[cv2.IMWRITE_PNG_COMPRESSION,1])
        require(ok and np.array_equal(native,cv2.imdecode(buf,cv2.IMREAD_COLOR)), 'PNG crop')
        paths['native'][name] = png(folder/('native_'+name+'.png'),buf.tobytes())
        # Post-hoc diagnostics only. Instance masks never appear in the sensor index.
        m = cv2.imdecode(np.frombuffer(load(v,'instance'),np.uint8),cv2.IMREAD_UNCHANGED)
        require(m.shape==(320,480), 'mask')
        diff = np.abs(real.astype('f')-native)
        gray = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (real,native)]
        grad = [np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1)) for g in gray]
        for a,tag in TAG.items():
            mask = m==tag
            region = cv2.erode(mask.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
            met = dict(px=int(mask.sum()))
            if region.sum()>=100:
                met.update(mae=round(float(diff[region].mean()),3),
                           grad=[round(float(v[region].mean()),3) for v in grad])
            measures.setdefault(a,{})[name] = met
    variants = {arm:triplet(q) for arm,q in paths.items()}
    return variants,measures


def build():
    require(sha(STRIPS/'manifest.json')==MANIFEST and sha(TRAIN)==VIEWS,'source pins')
    base = read(STRIPS/'manifest.json')
    require(base['sha256']==MODEL and base['step']==35000 and base['engineering'] is False
            and base['size']==[1440,320] and base['cameras']==['CAM_'+k.upper() for k in KEYS], '35K')
    _, geometry_views, _ = paths()
    pack = {(x['raw'],x['camera'][4:].lower()):x for x in read(TRAIN)}
    require(len(pack)==597,'original cameras')
    for key,v in pack.items():
        g = geometry_views[key]
        require(all(g[k]==v[k] for k in g if k!='image'),'real and rendered rig')
    data = preflight()
    prefix = read(T/'inputs.json')['frames'][:3]
    for entry,check in data:
        raw = entry['raw']
        variants,measures = pixels(raw,pack,base['frames'][raw])
        entry['variants'] = variants
        if raw in (0,5,10):
            require(variants['native']['bgr']==prefix[raw//5]['variants']['native']['bgr'],'native prefix')
        for key in check:
            check[key]['mask'] = measures[key]
        check['raw'] = raw
    index = dict(schema='scene065-log-pairs-v1',frames=[x for x,y in data])
    world.write(INDEX,index)
    return dict(schema=index['schema'],source_views_sha256=VIEWS,geometry_sha256=GEO,manifest_sha256=MANIFEST,
                tracks_sha256=world.TRACK,checkpoint=MODEL,phases=list(PHASES),ticks_per_phase=27,
                matched_prefix_raw=[0,5,10],cameras=list(CV_ORDER),raster=[480,320],policy_resize=[1600,900],
                camera_pairs=len(data)*3,box_ray_grid_px=4,code_sha256=sha(Path(__file__)),
                index_sha256=sha(INDEX),steps=[y for x,y in data])


def frames(phase=0):
    """27 ticks at 2 Hz. phase=0 is raw000..130. phase=4 is the held-out raw004..134."""
    require(phase in PHASES, 'phase')
    report = read(D/'real.json')
    require(sha(INDEX)==report['index_sha256'] and report['code_sha256']==sha(Path(__file__)), 'index/code')
    result = [r for r in read(INDEX)['frames'] if r['raw']%5==phase]
    require([r['raw'] for r in result]==list(range(phase,phase+131,5)), 'chronology')
    require(np.max(np.abs(np.diff([r['timestamp_us'] for r in result])-500000))<10000,'cadence')
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--geometry-only',action='store_true')
    if p.parse_args().geometry_only:
        for e,c in preflight():
            print(e['raw'],c['a17'],c['a3'],c['a9'])
    else:
        receipt = build()
        world.write(D/'real.json',receipt)
        for phase in PHASES:
            print(phase,len(frames(phase)),receipt['index_sha256'])
