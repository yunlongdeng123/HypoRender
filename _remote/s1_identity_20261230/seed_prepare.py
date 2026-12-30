"""Recover full-timeline seed candidates before consuming any new identity label."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seed_common import *
pin(HERE.parent/'s1_blackcar_20261230/continuity.py',laser['continuity'])
pin(HERE.parent/'s1_mask_roster_20261230/laser.py',laser['source'])
sys.path.insert(0,str(HERE.parent/'s1_mask_roster_20261230'))
import laser as geometry
import cv2
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)

def candidates(i,frames,tracks,views,cal):
    frame=frames[i]
    xyz,ego=scan(i)
    t=timeline['frames'][i]
    ann=f'observations/{i:03}.json'
    obs=read(pin(Path(cfg['editable_observations'])/ann,source['observations'][ann]))
    check(obs['raw']==frame['raw']==t['raw']==i and t['timestamp_micros']==frame['timestamp_us']==obs['timestamp_micros'],'time',i)
    check(abs(t['model_time']-(i*.02-1.98))<1e-7 and np.isfinite(xyz).all(),'inputs',i)
    adjusted=np.array(frame['T_world_from_ego']);adjusted[2,3]+=offsets['dz_m'][i]
    check(np.max(abs(ego-adjusted))<1e-7,'pose',i)
    observed={b['track']:b for b in obs['boxes']}
    for b in frame['objects']:
        if lookup.get(b['track_id']) in act:
            box=observed[b['track_id']]
            expected=ego[:3,:3]@b['center_vehicle']+ego[:3,3]
            check(np.max(abs(np.asarray(box['world_from_actor']).reshape(4,4)[:3,3]-expected))<1e-5,'track center',i)
    blocked,who=box_audit(xyz,frame)
    memberships,core=geometry.prep(xyz,frame)
    check(np.array_equal(who,core),'exposure / source mismatch',i)
    view=views[i,geometry.CAMS[0]]
    ids,z,uv,native=geometry.project(view,frames,tracks,xyz,memberships,cal)
    # Use the same exposure and guard as the audit. Preserve independent LiDAR
    # returns sharing an image pixel when each lies within the visibility band.
    x,y,valid=geometry.c.xy_indices(native)
    ids,z,x,y=(a[valid] for a in (ids,z,x,y))
    depth=np.full((320,480),np.inf,'f')
    np.minimum.at(depth,(y,x),z)
    nearest=cv2.erode(depth,geometry.c.K3)[y,x]
    allow=np.isin(who[ids],act)&(z<=nearest+.15+.025*z)
    good=ids[allow]
    data=dict(count=np.array(len(xyz)),blocked=np.flatnonzero(blocked).astype('i4'),
        front=good.astype('i4'),owner=who[good],x=x[allow].astype('i2'),y=y[allow].astype('i2'))
    check(len(good)==len(np.unique(good)),'duplicate return',i)
    for k in range(3):
        path=FOCUS/f'{i:03}_{k}.npz'
        v=arrays(pin(path,laser['files'][path.name]))
        for mode in ('tr_','ev_'):
            idx=v[mode+'id'];owner=v[mode+'track']
            check(np.array_equal(who[idx],owner),'visible source',i,k)
        if k==0:
            take=np.isin(v['tr_track'],act)
            idx=v['tr_id'][take];pos=np.searchsorted(good,idx)
            check(np.array_equal(good[pos],idx) and np.array_equal(data['x'][pos],v['tr_x'][take])
                 and np.array_equal(data['y'][pos],v['tr_y'][take]),'native coordinates',i)
    store(candidate(i),**data)
    return len(xyz),len(data['blocked']),np.bincount(data['owner'],minlength=256)

def build():
    space('before')
    frames=read(MV/'frames.json')
    views={(v['raw'],v['camera']):v for v in read(MV/'views.json')}
    cal=read(MV/'calibration.json')
    tracks=defaultdict(dict)
    for i,fr in enumerate(frames):
        for obj in fr['objects']:tracks[obj['track_id']][i]=obj
    check(len(views)==597 and len(frames)==199,'views')
    total=np.zeros(256,int);scans=0;blocked=0
    h=hashlib.sha256()
    files={}
    for i in RAW:
        h.update(frame_paths(i)[0].read_bytes())
        a,b,c=candidates(i,frames,tracks,views,cal)
        scans+=a;blocked+=b;total+=c
        files[candidate(i).name]=digest(candidate(i))
        if i%50==0:space(i)
    check(h.hexdigest()==laser['scans'],'LiDAR hash')
    rec=dict(scans=scans,blocked=blocked,front_by_owner={a:int(total[a]) for a in act},
        total=int(total.sum()),scan_sha256=h.hexdigest(),files=files,source=digest(__file__),
        common=digest(HERE/'seed_common.py'),laser=digest(FOCUS/'index.json'))
    save(S/'sources.json',rec)
    print('prepared',scans,blocked,rec['total'],rec['front_by_owner'])
    space('after')
if __name__=='__main__':build()

