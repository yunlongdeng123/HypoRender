"""Independent, evaluation-only geometry checks for the ST-P3 adapter."""
from score import np, D, J, Scene, read, h, json, rot, sys, math
from sensor.check_four import clipped
import gzip
import cv2
cv2.setNumThreads(1)
CAMS=('front_left','front','front_right')
ACTORS=('a17','a9','a3','a20')

def points(T,p):
    return np.asarray(p)@T[:3,:3].T+T[:3,3]

def flat(T):
    a=np.eye(4)
    a[:2,:2]=rot(math.atan2(T[1,0],T[0,0]))
    a[:3,3]=T[:3,3]
    return a

def iou(x,y):
    if x is None or y is None:
        return None
    b,c=np.array(x),np.array(y)
    area=np.maximum(0,np.minimum(b[2:],c[2:])-np.maximum(b[:2],c[:2])).prod()
    return round(float(area/((b[2:]-b[:2]).prod()+(c[2:]-c[:2]).prod()-area)),4)

def geometry():
    src=read(D.parent/'inputs.json')
    root=J.parent/'hugsim_alignment_20261206/data'
    ph=root/'physics/map_tracks.json.gz'
    frame=json.loads(gzip.decompress(ph.read_bytes()))['frames']
    vpath=root/'geometry/views.json'
    views={(v['raw'],v['camera']):v for v in read(vpath)}
    aliases=read(J.parent/'scene065_edit_20261213/metric/candidates.json')['aliases']
    sc=Scene()
    max_error=0.
    max_k=0.
    cams={k:[] for k in CAMS}
    Ts=[]
    m=[]
    for f in src['frames']:
        i=f['raw']
        sensor=J/src['case']/f'raw{i:03}'/'sensor.json'
        assert h(sensor.read_bytes())==f['sensor_sha256']
        v=read(sensor)
        row=frame[i]
        T=np.array(f['T_map_ego'])
        assert np.allclose(T,sc.rear(i,v['actors']['ego']),atol=1e-7,rtol=0)
        Ts.append(T)
        goal=np.array(v['actors']['ego'])
        E=np.array(row['ego'])
        off=np.array(row['map_offset'])
        ref=(E@[1.458,0,.9,1])[:2]+off[:2]
        R=rot(goal[2]) @ rot(math.atan2(E[1,0],E[0,0])).T
        box={b['track_id']:b for b in row['boxes']}
        for name in CAMS:
            r=views[i,'CAM_'+name.upper()]
            B=np.array(r['T_source_world_from_camera'])
            B[:3,3]+=off
            B[:2,:3]=R@B[:2,:3]
            B[:2,3]=goal[:2]+R@(B[:2,3]-ref)
            K=np.array(r['K'])
            K[:2,2]-=.5
            meta=f['rig'][name]
            assert abs(meta['exposure_s']-r['timestamp_s'])<1e-8
            max_error=max(max_error,float(np.abs(B-meta['T_map_camera']).max()))
            max_k=max(max_k,float(np.abs(K-meta['K']).max()))
            local=np.linalg.inv(T)@B
            optical=math.degrees(math.atan2(local[1,2],local[0,2]))
            cams[name].append([*local[:3,3],optical,(r['timestamp_s']-f['timestamp_us']*1e-6)*1000.])
            if name=='front' and i in (45,60,75,95):
                stat={}
                for actor in ACTORS:
                    q=clipped(B,K,box[aliases[actor]],off,v['actors'].get(actor))
                    obs=v['views'][name]['owner_boxes'][actor]
                    stat[actor]=dict(projected=q,owner=obs,iou=iou(q,obs))
                m.append(dict(raw=i,actors=stat))
    assert max_error<1e-7 and max_k<1e-7
    # Static point consistency. ST-P3 train-time extrinsics use horizontal ego,
    # while historical egomotion uses full 6DoF between neighboring samples.
    warp=[]
    for j,T in enumerate(Ts[2:],2):
        grid=np.array([[12,0,1.],[25,0,1.],[25,5,1.],[25,-5,1.]])
        world=points(flat(T),grid)
        err=0.
        drift=[]
        for b in (j-2,j-1,j):
            p=points(np.linalg.inv(flat(Ts[b])),world)
            ideal=p.copy()
            for t in range(b,j):
                ideal=points(np.linalg.inv(flat(Ts[t+1]))@flat(Ts[t]),ideal)
                p=points(np.linalg.inv(Ts[t+1])@Ts[t],p)
            err=max(err,float(np.abs(ideal-grid).max()))
            drift.append(float(np.linalg.norm((p-grid)[:,:2],axis=1).max()))
        warp.append(dict(raw=j*5,flat_error_m=err,training_6dof_error_m=drift))
    # Scene-065 uses the projected forward axis for yaw. pyquaternion's
    # yaw_pitch_roll[0] in official nuScenes uses atan2(-R01, R00).
    max_yaw=max(abs(math.atan2(-T[0,1],T[0,0])-math.atan2(T[1,0],T[0,0])) for T in Ts)
    rec=dict(sensor_views=sum(map(len,cams.values())),calibration_src=h(vpath.read_bytes()),
             yaw_convention_max_deg=math.degrees(max_yaw),
             yaw_convention_error_bound_at_50m_m=50.*max_yaw,
             tracks_src=h(ph.read_bytes()),T_max_abs=max_error,K_max_abs=max_k,
             camera_fields=['forward_m','left_m','height_m','bearing_deg','exposure_ms'],
             cameras={k:dict(min=np.min(v,axis=0).round(5).tolist(),max=np.max(v,axis=0).round(5).tolist(),
                             raw075=np.round(v[15],5).tolist()) for k,v in cams.items()},
             comparisons=m,static_probe_points='x=12,25,25,25 y=0,0,5,-5 z=1 m',
             warp=warp)
    (D/'rig_check.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('geometry',rec['sensor_views'],max_error,max_k,rec['cameras']['front'])
    print('warp max m',np.max([z['training_6dof_error_m'] for z in warp]))
    print('raw075',m[2])

def cluster_errors(path):
    sc=Scene()
    trial=read(path)
    assert trial['ok']
    src=read(D.parent/'inputs.json')
    logs=read(J/src['case']/'rollout.json')['states']
    states={s['raw']:s for s in logs if 'plan' in s}
    out=[]
    for item in trial['steps']:
        i=item['raw']
        f=src['frames'][i//5]
        sensor=J/src['case']/f'raw{i:03}'/'sensor.json'
        assert h(sensor.read_bytes())==f['sensor_sha256']
        v=read(sensor)
        T=flat(np.array(f['T_map_ego']))
        roster={**sc.log[i],**states[i]['actors']}
        assert h((D/item['path']).read_bytes())==item['sha256']
        with np.load(D/item['path']) as z:
            car=z['vehicle'].astype('uint8')
        n,lab,stat,cent=cv2.connectedComponentsWithStats(car,connectivity=8)
        entries={}
        for name in ACTORS:
            p=(np.array(roster[name][:2])-T[:2,3])@T[:2,:2]
            found=[(np.linalg.norm(p-(cent[k,::-1]*.5-49.75)),k) for k in range(1,n) if stat[k,-1]>=6]
            e=dict(truth=p.round(3).tolist(),owner_px=v['views']['front']['owner_px'][name])
            if found:
                dist,k=min(found)
                c=cent[k,::-1]*.5-49.75
                e.update(label=k,cells=int(stat[k,-1]),nearest=c.round(3).tolist(),
                         offset=(c-p).round(3).tolist(),error=round(float(dist),3))
                aligned=[(dist,k) for dist,k in found if abs(cent[k,0]*.5-49.75-p[1])<=1.]
                if aligned:
                    dist,k=min(aligned)
                    c=cent[k,::-1]*.5-49.75
                    e['within_1m_lateral']=dict(label=k,cells=int(stat[k,-1]),
                            nearest=c.round(3).tolist(),offset=(c-p).round(3).tolist())
            entries[name]=e
        out.append(dict(raw=i,actors=entries))
    doc=dict(source=path.name,source_sha256=h(path.read_bytes()),
        method='Nearest independent vehicle-region centroid (8-neighbors, >=6 cells), also reported within a lateral band of +/-1m. The same region can be nearest for several actors. Distances are descriptive only. Coordinates are [forward,left] m.',
        steps=out)
    path.with_name(path.stem+'_nearest.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('raw075',next(r for r in out if r['raw']==75))

if __name__=='__main__':
    geometry()
    for p in sys.argv[1:]:
        cluster_errors(D/p)
