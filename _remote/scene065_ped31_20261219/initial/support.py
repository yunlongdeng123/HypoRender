"""Check selected road witnesses and the raw-time positive labels in both front cameras."""
import json
import resource
import numpy as np
import guard as g
import masks


def check():
    root = g.OLD
    cfg = g._read(root/'config_C.json')
    rows = {q['raw']:q for q in g._read(cfg['front3_views']) if q['camera']=='CAM_FRONT'}
    with np.load(g.HERE.parent/'observations/train.npz',allow_pickle=False) as z:
        labels = {k:z[k] for k in ('raw','local','offsets','sup_raw','sup_x','sup_y','sup_semantic')}
    t,scale,frames = g.geometry(root)
    with np.load(g.HERE.parent/'observations/poses.npz',allow_pickle=False) as z:
        pose = z['T_source_actor']
    with np.load(root/'cache/road_map.npz',allow_pickle=False) as z:
        ids = np.array(g._read(root/'evidence/road_initialization_latest.json')['road_ids'])
        xyz = z['xyz'][ids]
        witness = z['source_raw'][ids]
    g.require(set(witness.tolist())<=g.TRAIN,'heldout witness')
    g.require(set(labels['raw'].tolist())==g.TRAIN,'heldout seed')
    totals = dict(legacy_points=0,legacy_protected=0,legacy_excluded_vehicle=0,
                  physical_excluded_vehicle_label=0,physical_excluded_vehicle_box=0,physical_excluded_measured_depth=0,
                  physical_positive=0,physical_protected=0, physical_semantic_person=0,physical_semantic_person_protected=0,
                  road_witness_projects_in_guard=0, elevated_road_contact_witness_projects_in_guard=0,
                  elevated_road_contact_witness_in_volume=0)
    elevated = np.zeros(len(ids),bool)
    for raw, (_,boxes) in frames.items():
        if g.TRACK not in boxes: continue
        box = boxes[g.TRACK]
        center = t[:3,:3] @ box['xyz'] + t[:3,3]
        q = (xyz-center) @ (t[:3,:3]/scale) @ box['rotation']/scale
        half = np.array(box['dimensions'])/2
        near = (q[:,2] > -half[2]+.12) & (np.abs(q) <= half+[.16,.16,.09]).all(1)
        elevated |= near
        totals['elevated_road_contact_witness_in_volume'] += int((near & (witness==raw)).sum())
    for n,r in enumerate(labels['raw']):
        if g.TRACK not in frames[r][1]: continue
        take = labels['sup_raw']==r
        x,y = labels['sup_x'][take], labels['sup_y'][take]
        if len(x):
            cam = masks.view(root,r,'CAM_FRONT',rows[r],cfg['dynamic_actor_ids'])
            mask = g.protect(r,cam)
            known = np.isin(labels['sup_semantic'][take], [11,12])
            totals['physical_positive']+=len(x)
            totals['physical_protected']+=int(mask[y,x].sum())
            totals['physical_semantic_person']+=int(known.sum())
            totals['physical_semantic_person_protected']+=int(mask[y[known],x[known]].sum())
            misses = ~mask[y,x]
            veh = (cam.objects[y,x]>0) & (cam.objects[y,x]<255)
            totals['physical_excluded_vehicle_label']+=int((misses&veh).sum())
            cam.objects = None
            cam.pts_depth = None
            box_reject = ~g.protect(r,cam)[y,x]
            totals['physical_excluded_vehicle_box']+=int((misses & ~veh & box_reject).sum())
            totals['physical_excluded_measured_depth']+=int((misses & ~veh & ~box_reject).sum())
        cam = masks.view(root,r,'CAM_FRONT',rows[r],cfg['dynamic_actor_ids'],True)
        mask = g.protect(r,cam)
        def project(points):
            a = points @ cam.world_view_transform[:3,:3] + cam.world_view_transform[3,:3]
            uv = np.floor(a[:,:2] / np.maximum(.0001,a[:,2:]) * [cam.fx,cam.fy] + [cam.cx,cam.cy]).astype(int)
            ok = (a[:,2]>0) & (uv>=0).all(1) & (uv<[480,320]).all(1)
            return uv[ok,0],uv[ok,1],ok
        a,b=labels['offsets'][n:n+2]
        transform=t@pose[r]
        pts=labels['local'][a:b]@transform[:3,:3].T+transform[:3,3]
        x,y,_ = project(pts)
        totals['legacy_points']+=len(x)
        totals['legacy_protected']+=int(mask[y,x].sum())
        totals['legacy_excluded_vehicle']+=int(((cam.objects[y,x]>0)&(cam.objects[y,x]<255)).sum())
        x,y,ok = project(xyz[witness==r])
        totals['road_witness_projects_in_guard'] += int(mask[y,x].sum())
        totals['elevated_road_contact_witness_projects_in_guard'] += int((mask[y,x]&elevated[witness==r][ok]).sum())
    out = dict(status='CHECKED_TRAIN_WITNESSES', source_gate=g.digest(g.HERE/'gate.json'),
               test_sha256=g.digest(__file__), train_seed_sha256=g.digest(g.HERE.parent/'observations/train.npz'),
               elevated_road_contacts=int(elevated.sum()), total_road_seeds=len(ids), counts=totals,
               scope='Nearest-color training witness only. Individual contributors to each road median are not indexed.',
               rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (g.HERE/'support.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    check()
