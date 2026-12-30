"""Scene 065. Audit raw 3D identities, time-consistent relative poses and box-raster conflicts.
CPU only. --write publishes clusters.json alongside this program. No model or image writes.
"""
import os,sys,json,hashlib,math,shutil,argparse
from collections import Counter,defaultdict
from itertools import product,combinations
from pathlib import Path
if not __debug__:raise RuntimeError("Assertions required")
os.environ["CUDA_VISIBLE_DEVICES"]=""
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode=True
if os.nice(0)<19:os.nice(19-os.nice(0))
cpus=sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0,{cpus[max(0,len(cpus)-6)]})
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from PIL import Image
cv2.setNumThreads(1)
HERE=Path('/root/HypoRender/_remote/s1_mask_roster_20261230')
W=Path('/root/autodl-tmp/_wsjob')
D=W/'s1_h35_20261227/coord/D/runtime'
B=(D/'inputs/velodyne').resolve().parent
MV=W/'s1_multiview_a9_20261204/data'
TARGET=(25,23,22,20,9,12)
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
F=read(MV/'frames.json')
R=read(B/'track_registry.json')['actors']
ID={k:int(v['alias'][1:]) for k,v in R.items()}
BY={v:k for k,v in ID.items()}
tracks=defaultdict(dict)
for i,f in enumerate(F):
    E=np.asarray(f['T_world_from_ego'])
    for obj in f['objects']:
        a=obj['track_id']
        u=obj['heading_vehicle'];cs,sn=np.cos(u),np.sin(u)
        rot=E[:3,:3]@np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
        c=E[:3,:3]@obj['center_vehicle']+E[:3,3]
        tracks[a][i]=(rot,c,np.asarray(obj['dimensions']),obj)
def nice(a):return "a"+str(ID[a]) if a in ID else "~"+a[:5]

J=W/HERE.name
CAND=(9,12,19,20,22,23,25)
CONFIG=read(D/'config_C.json')
LIVE=CONFIG['dynamic_actor_ids']
OLD=Path(CONFIG['front3_views'])
VIEWS={(v['raw'],v['camera']):v for v in read(OLD)}
SRC={(v['raw'],v['camera']):v for v in read(MV/'views.json')}
COR=np.array(list(product([-1,1],repeat=3)))
PINS={
 MV/'frames.json':'b74b71ce838bd40b6195b2ff3eb2c4fcbaef15f5a22047a15ad38dd3ec53a6d0',
 MV/'views.json':'54ccebb3d7a16b93173430d8e8bf8e26b95177941bd870b5b6ba87480e5761ba',
 MV/'calibration.json':'5b35e188afe80a86fb306733217b10af2e82eee7d3c18df21e7f368f0b04197a',
 MV/'receipt.json':'b1b5d0ebaf1dc7a66ac090cdc280b671215949ee0f4f7640fc1a5aee658df509',
 B/'track_registry.json':'788d74a6916c84dc4375078ef17a77ef6ff732ef4857e61b00f0b4049cf04a58',
 D/'config_C.json':'d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578',
 D/'evidence/actor_roster.json':'f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db',
 OLD:'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
 MV.parent/'code/prepare_masks.py':'b2ef95859127b76eef10a6c40e3d8cb7d08ae4f5b9f622424565f1c9ad074d87',
 MV.parent/'code/prepare_views.py':'d65436ad2e6cdc0c296828fa40c412c82b65eb2d10c32467518251bd11a829d6',
 D/'base_code/front3_data.py':'0ecdf4460ddac5d63483df7967e66bcafacb9d1540ad1b7d410fc4b285021d2d'}
def verify():
    for d in (HERE,J,Path('/')):assert shutil.disk_usage(d).free>11_000_000_000,d
    for p,v in PINS.items():assert digest(p)==v,p
    assert len(tracks)>=len(BY)==len(ID)==29 and set(BY)==set(range(29))
    assert len(F)==199 and set(SRC)==set(VIEWS)==set(product(range(199),CAMS))
    assert read(D/'evidence/actor_roster.json')=={str(k+1):v for k,v in BY.items()}
    assert all(v+1 in LIVE for v in CAND)
    assert {k for k,t in tracks.items() if t[min(t)][3]['type']==1}==set(ID)
    for i,f in enumerate(F):
        assert i==f['raw']
        keys=[o['track_id'] for o in f['objects']]
        assert keys==sorted(set(keys))
        for c in CAMS:
            v=VIEWS[i,c];s=SRC[i,c]
            assert v['timestamp_s']==s['timestamp_s'] and v['K']==s['K']
    assert all(len({r[3]['type'] for r in t.values()})==1 for t in tracks.values())
def quant(x):return np.round(np.asarray(x,dtype='d'),4).tolist()
def stats(x):return quant(np.percentile(x,[5,50,95],axis=0))
def track_info(a):
    key=BY[a];T=tracks[key];ids=sorted(T)
    world=np.array([T[i][1] for i in ids])
    z=np.diff(world,axis=0)
    times=np.array([F[i]['timestamp_us'] for i in ids])*1e-6
    speeds=np.linalg.norm(z,axis=1)/np.diff(times)
    heading=np.unwrap([np.arctan2(T[i][0][1,0],T[i][0][0,0]) for i in ids])
    observe=set([ids[0],ids[-1],55,79,100,120,139,145,150,155,160,165,170,180,190])
    return dict(track=key,alias=nice(key),mask_id=a+1,trained=(a+1 in LIVE),waymo_type=T[ids[0]][3]['type'],
                raw_range=[ids[0],ids[-1]],observations=len(ids),gaps=sorted(set(range(ids[0],ids[-1]+1))-set(ids)),
                median_lwh_m=quant(np.median([T[i][2] for i in ids],0)),
                world_displacement_m=quant(np.linalg.norm(world[-1]-world[0])),max_speed_m_s=quant(np.max(speeds)),
                max_translation_step_m=quant(np.linalg.norm(z,axis=1).max()),max_abs_yaw_step_deg=quant(max(abs(np.rad2deg(np.diff(heading))))),
                ego_xyz_m={str(i):quant(T[i][3]['center_vehicle']) for i in ids if i in observe})
def relation(a,b):
    A=tracks[BY[a]];B0=tracks[BY[b]]
    shared=sorted(A.keys()&B0.keys())
    if not shared:return dict(shared=0)
    rel=np.array([(B0[i][1]-A[i][1])@A[i][0] for i in shared])
    rotations=[A[i][0].T@B0[i][0] for i in shared]
    ang=np.unwrap([np.arctan2(r[1,0],r[0,0]) for r in rotations])
    norm=np.linalg.norm(rel,axis=1)
    gap=np.abs(rel[:,2])-np.array([(A[i][2][2]+B0[i][2][2])/2 for i in shared])
    residual=np.linalg.norm(rel-np.median(rel,0),axis=1)
    mid=np.array([np.linalg.norm(A[shared[-1]][1]-A[shared[0]][1]),np.linalg.norm(B0[shared[-1]][1]-B0[shared[0]][1])])
    return dict(shared=len(shared),raw_range=[shared[0],shared[-1]],nearest_raw=shared[int(norm.argmin())],
        min_distance_m=quant(norm.min()),distance_m=stats(norm),local_median_m=quant(np.median(rel,0)),
        local_std_m=quant(rel.std(0)),local_fit_error_m=stats(residual),relative_yaw_deg=stats(np.degrees(ang)),
        vertical_face_gap_m=stats(gap),shared_displacement_m=quant(mid))
def hull(pc,K):
    points=list(pc[pc[:,2]>.2])
    for i in range(8):
        for bit in (1,2,4):
            j=i^bit
            if j<i:continue
            a,b=pc[i],pc[j]
            if (a[2]>.2)!=(b[2]>.2):points.append(a+(.2-a[2])/(b[2]-a[2])*(b-a))
    if len(points)<3:return None
    z=np.array(points)@K.T
    uv=z[:,:2]/z[:,2:]
    return cv2.convexHull(np.clip(uv,-20000,20000).astype('float32')).astype('int32')
def boxes(i,c):
    v=SRC[i,c]
    K=np.asarray(v['K'])
    T=np.linalg.inv(v['T_world_from_camera'])
    dt=(F[min(i+1,198)]['timestamp_us']-F[i]['timestamp_us'])*1e-6
    w=float(np.clip((v['timestamp_s']-F[i]['timestamp_us']*1e-6)/max(dt,1e-6),0,1))
    detected=[];old=np.zeros((320,480),'B')
    for o in F[i]['objects']:
        key=o['track_id']
        rot,center,dims,_=tracks[key][i]
        if i+1 in tracks[key] and dt>0:
            u,t,*_=tracks[key][i+1]
            rot=Slerp([0,1],Rotation.from_matrix(np.stack([rot,u])))([w]).as_matrix()[0]
            center=(1-w)*center+w*t
        half=dims/2
        xyz=(COR*(half+.25))@rot.T+center
        pc=xyz@T[:3,:3].T+T[:3,3]
        q=hull(pc,K)
        if q is None:continue
        a=ID.get(key,254)
        cv2.fillConvexPoly(old,q,a+1)
        x,y,l,h=cv2.boundingRect(q)
        bound=(max(0,x),max(0,y),min(480,x+l),min(320,y+h))
        if bound[2]<=bound[0] or bound[3]<=bound[1]:continue
        detected.append((a,q,bound,T[:3,:3]@rot,T[:3,:3]@center+T[:3,3],half))
    view=VIEWS[i,c]
    for k in ('instance','semantic','valid'):
        assert digest(Path(view[k]))==view['input_sha256'][k],(i,c,k)
    actual=cv2.imread(view['instance'],-1)
    assert np.array_equal(actual,old),(i,c,'old raster mismatch',int((actual!=old).sum()))
    sem=np.load(view['semantic'],allow_pickle=False)
    valid=cv2.imread(view['valid'],0)>0
    assert sem.shape==valid.shape==old.shape
    return old,sem,valid,detected,K
def gate(ids,sem,valid):
    known=np.isin(ids,LIVE)&(sem>=13)&(sem<=18)
    return np.where(valid&(known|((ids==0)&(sem<=10))),ids,255).astype('B')
def sample(i,c,aggregate,peaks,totals):
    old,sem,valid,detections,_=boxes(i,c)
    historical=gate(old,sem,valid)
    valid_car=valid&(sem>=13)&(sem<=18)
    index={a:(q,b,z[2]) for a,q,b,_,z,_ in detections if a!=254}
    for a in CAND:
        totals[c]['a'+str(a)]+=int((historical==a+1).sum())
    for a,b in combinations(sorted(index),2):
        if not ({a,b}&set(CAND)):continue
        qa,ba,za=index[a];qb,bb,zb=index[b]
        x0=max(ba[0],bb[0]);x1=min(ba[2],bb[2])
        y0=max(ba[1],bb[1]);y1=min(ba[3],bb[3])
        if x1<=x0 or y1<=y0:continue
        k=f'a{a}_a{b}';u=aggregate[k][c]
        sl=np.s_[y0:y1,x0:x1]
        u['rectangle_overlap_views']+=1;u['rectangle_overlap_px']+=(y1-y0)*(x1-x0)
        h,w=y1-y0,x1-x0
        def mask(q):return cv2.fillConvexPoly(np.zeros((h,w),'B'),q-np.int32([x0,y0]),1)>0
        # Clipping a polygon to the overlap rectangle can alter integer border pixels.
        def exact(q):return cv2.fillConvexPoly(np.zeros_like(old),q,1)[sl]>0
        both=exact(qa)&exact(qb)
        if not both.any():continue
        u['hull_overlap_views']+=1;u['hull_overlap_px']+=int(both.sum())
        on=both&valid_car[sl];n=int(on.sum())
        if not n:continue
        winner=int((on&(historical[sl]==b+1)).sum())
        u['vehicle_semantic_overlap_px']+=n
        u['later_label_visible_px']+=winner
        if za+.1<zb:u['later_center_farther_px']+=winner
        if winner and (k not in peaks or peaks[k]['later_label_px']<winner):
            peaks[k]=dict(raw=i,camera=c,later_label_px=winner,earlier_center_z_m=quant(za),later_center_z_m=quant(zb),
                earlier_rect=list(ba),later_rect=list(bb))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    verify()
    roster={f'a{a}':track_info(a) for a in sorted(BY)}
    nearby={}
    for a in CAND:
        pairs=[(r['min_distance_m'],b,r) for b in sorted(BY) if b!=a and (r:=relation(a,b))['shared']]
        nearby[f'a{a}']={f'a{b}':r for _,b,r in sorted(pairs)[:3]}
    pairs={f'a{a}_a{b}':relation(a,b) for a,b in combinations(CAND,2)}
    aggregate=defaultdict(lambda:defaultdict(Counter));peaks={};totals=defaultdict(Counter)
    for i,c in product(range(199),CAMS):
        sample(i,c,aggregate,peaks,totals)
        if i%50==49 and c==CAMS[-1]:print('PROJECTED',i+1,flush=True)
    stacked=pairs['a19_a23']
    assert stacked['shared']==142 and stacked['vertical_face_gap_m'][1]<.06
    assert min(stacked['shared_displacement_m'])>45 and stacked['local_fit_error_m'][2]<.25
    result=dict(status='PASS',scene='065',source=digest(Path(__file__)),views=597,raster_mismatch_px=0,
        inputs={str(p):h for p,h in PINS.items()},source_record=read(MV/'receipt.json')['source_sha256'],
        vehicle_tracks=roster,nearest_3=nearby,relations=pairs,projected_overlaps=aggregate,
        peak_overlaps=peaks,semantic_vehicle_px=totals,focus=list(CAND),
        findings=['a19 and a23 are two Waymo vehicle boxes with a stable vertical stack over their shared motion. Their physical coupling is strongly supported.',
        'a22 and a25 remain distant from a19/a23 in 3D. Similar image coordinates do not imply the same object.',
        'a9 and a20 have distinct nearly collinear centers. Padded projected boxes are drawn in track order without comparing depth.',
        'Alias aN maps to PNG ID N+1. All 29 vehicle tracks agree with the roster.'],
        definitions=dict(order='Pixel overwrite follows the exact stored frame order, sorted by track_id here. A later label can occlude a nearer earlier one.',
          statistics='Triples of scalar quantiles are [p05,p50,p95]; vectors are XYZ. Ego X forward, Y left, Z up, metres. Box dimensions are length, width, height.',
          paired='The second center is expressed in the first moving object frame. Positive vertical_face_gap_m indicates a vertical gap between horizontal faces.',
          projection='All 597 physical 480x320 views. 25 cm padding each side. Rectangle = clipped integer hull bounds. Valid vehicle semantic IDs 13 through 18.',
          scope='Front physical labels are diagnostics. Historical front training uses a separate native PNG. Side training uses gated physical labels. Center-depth order is a warning, not pixel visibility.',
          references=['prepare_views.py:30-33','prepare_masks.py:29-40','front3_data.py:74-89']))
    payload=(json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if args.write:
        p=HERE/'clusters.json'
        if p.exists():assert not p.is_symlink() and payload==p.read_bytes()
        else:
            with p.open('xb') as f:f.write(payload)
    print('PASS',len(payload),hashlib.sha256(payload).hexdigest(),stacked,flush=True)
if __name__=='__main__':main()

