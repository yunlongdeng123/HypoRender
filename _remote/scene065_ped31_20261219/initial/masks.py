"""Stream S1 camera calibration and training masks, never loading CUDA or heldout images."""
import json
import resource
from types import SimpleNamespace

import numpy as np
from PIL import Image

import guard as g

CAMS = ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')


def view(root, r, name, row, actors, legacy=False):
    trans, scale, _ = g.geometry(root)
    if legacy:
        with np.load(root/f'cache/camera_{r:03d}.npz',allow_pickle=False) as z:
            k, w2c, labels, depth = z['k'], z['w2c'], z['labels'], z['depth']
            timestamp = float(z['timestamp'])
            g.require(int(z['raw']) == r, 'legacy time')
    else:
        k = np.array(row['K'])
        pose = trans @ np.array(row['T_source_world_from_camera'])
        pose[:3,:3] /= scale
        w2c = np.linalg.inv(pose).astype(np.float32)
        timestamp = row['model_timestamp']
        # Mirror PhysicalViews, including its vehicle/semantic gate.
        with Image.open(row['instance']) as f:
            labels = np.array(f)
        with Image.open(row['valid']) as f:
            valid = np.array(f) > 0
        semantic = np.load(row['semantic'],allow_pickle=False)
        valid &= (np.isin(labels,actors) & np.isin(semantic,[13,14,15,16,17,18])) | ((labels==0) & (semantic<=10))
        labels = np.where(valid,labels,255)
        with np.load(row['depth'],allow_pickle=False) as z:
            depth = np.where(valid,z['depth'] * scale,0)
    return SimpleNamespace(raw=r, camera_name=name, legacy_front=legacy, world_view_transform=w2c.T,
                           timestamp=timestamp, fx=k[0,0], fy=k[1,1], cx=k[0,2], cy=k[1,2],
                           objects=labels, pts_depth=depth)


def check():
    root = g.OLD
    cfg = g._read(root/'config_C.json')
    poses = g._read(cfg['front3_views'])
    rows = {(q['raw'],q['camera']):q for q in poses}
    with np.load(g.HERE.parent/'observations/train.npz',allow_pickle=False) as z:
        labels = {k:z[k] for k in ('sup_raw','sup_camera','sup_x','sup_y','sup_semantic')}
    g.require(set(labels['sup_raw'].tolist()) <= g.TRAIN,'pedestrian holdout labels')
    totals = {}
    selected = {}
    differing = 0
    frames = sorted(g.TRAIN)
    for r in frames:
        prev = None
        for name in ('legacy_front',*CAMS):
            key = 'CAM_FRONT' if name=='legacy_front' else name
            camera = view(root,r,key,rows[r,key],cfg['dynamic_actor_ids'],name=='legacy_front')
            mask, gross, measured = g._project(r,camera,root)
            g.require(mask.shape == (320,480) and mask.dtype == bool,'mask ABI')
            if r in (51,58,77):
                g.require(np.array_equal(mask,g.protect(r,camera)), 'public API mismatch')
            positive = (camera.objects>0) & (camera.objects<255)
            g.require(not (mask & positive).any(),'nearer vehicle ownership')
            visible = int(mask.sum())
            if name == 'legacy_front':
                prev = mask
            elif name == 'CAM_FRONT':
                differing += int(not np.array_equal(prev,mask))
            item = totals.setdefault(name,dict(frames=0,visible_frames=0,pixels=0,
                excluded_labels_or_depth=0,excluded_by_vehicle_boxes=0,
                measured_person_points=0, protected_person_points=0))
            item['frames'] += 1
            item['visible_frames'] += int(visible>0)
            item['pixels'] += visible
            item['excluded_labels_or_depth'] += measured
            item['excluded_by_vehicle_boxes'] += gross - measured - visible
            if name!='legacy_front':
                take = (labels['sup_raw']==r) & (labels['sup_camera']==CAMS.index(key))
                x,y = labels['sup_x'][take], labels['sup_y'][take]
                item['measured_person_points'] += len(x)
                item['protected_person_points'] += int(mask[y,x].sum())
            if 48<=r<=64 or r in (20,77,96,145,198):
                selected.setdefault(str(r),{})[name]=[gross,visible]
        if r%40==0: print('checked through',r,flush=True)
    g.require(differing>0,'camera conventions collapsed')
    blocked = 0
    for r in sorted(set(range(199))-g.TRAIN):
        try:
            g.protect(r,SimpleNamespace(raw=r))
        except ValueError as exc:
            if 'holdout' in str(exc):
                blocked += 1
    g.require(blocked==39,'holdouts not rejected')
    out = dict(status='CPU_MASK_GEOMETRY_CHECKED', source_gate=g.digest(g.HERE/'gate.json'),
               test_sha256=g.digest(__file__), calibration_masks=totals, rejected_holdouts=blocked,
               legacy_physical_front_different_raws=differing, assigned_vehicle_conflicts=0,
               selected_pre_and_post_occlusion=selected,
               rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (g.HERE/'masks.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(totals,indent=2))


if __name__ == '__main__':
    check()
