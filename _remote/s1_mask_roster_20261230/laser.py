"""Independent full-roster LiDAR sample checks on physical and training grids.
One first visible, unique elevated object return per (track, pixel).
Raw LiDAR samples and per-view locations stay on the experiment host.
"""
import os,sys,hashlib,json,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'s1_blackcar_20261230'))
import continuity as c
import numpy as np, cv2
from scipy.spatial import cKDTree
from PIL import Image
from collections import Counter
W=c.W; M=W/ROOT.name; F=W/'s1_vehicle_full_20261230'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    raw=json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if p.is_file():assert p.read_bytes()==raw,p
    else:
        t=p.with_suffix(p.suffix+'.part')
        t.write_bytes(raw);t.replace(p)
CFG=read(F/'runtime/config_C.json')
ACT=CFG['dynamic_actor_ids']
TAGS={v:int(k) for k,v in read(c.R/'evidence/actor_roster.json').items()}
CAMS=c.CAMS
def prep(xyz,frame):
    tree=cKDTree(xyz)
    memberships=[];seen=np.zeros(len(xyz),'i2')
    for obj in frame['objects']:
        half=np.asarray(obj['dimensions'])/2
        center=obj['center_vehicle']
        idx=np.array(tree.query_ball_point(center,np.linalg.norm(half+.15)+.001),dtype=np.int64)
        if not len(idx):continue
        loc=c.local_points(xyz[idx],obj)
        abs_loc=abs(loc)
        seen[idx[(abs_loc<=half+.05).all(1)]]+=1
        if obj['type']!=1:continue
        guard=(abs_loc<=half+.15).all(1)
        core=(abs_loc<=half).all(1)&(loc[:,2]>-half[2]+.2)
        memberships.append((obj,idx[guard],loc[guard],core[guard]))
    label=np.zeros(len(xyz),'i2')
    for obj,idx,loc,core in memberships:
        code=TAGS.get(obj['track_id'],254)
        label[idx[core&(seen[idx]==1)]]=code
    return memberships,label
def project(row,frames,tracks,xyz,memberships,cal):
    raw=row['raw']; cam=row['camera']; T=np.array(row['T_world_from_camera'])
    E=np.array(frames[raw]['T_world_from_ego'])
    K=np.array(row['K']); dist=np.array(cal[cam]['source_distortion'])
    pc=xyz@(E[:3,:3].T@T[:3,:3])+(E[:3,3]-T[:3,3])@T[:3,:3]
    moving=[]
    for obj,idx,loc,_ in memberships:
        t=tracks[obj['track_id']]
        if raw+1 not in t:
            continue
        axes,center=c.exposure(frames,t,raw,row['timestamp_s'])
        pts=(loc@axes.T+center-T[:3,3])@T[:3,:3]
        moving.append((idx,pts))
    for idx,pts in moving:pc[idx]=pts
    z=pc[:,2]
    ids=np.flatnonzero((z>.5)&(z<80)&(abs(pc[:,0])<.57*z)&(abs(pc[:,1])<.4*z))
    p=pc[ids]@K.T
    uv=p[:,:2]/p[:,2:]
    return ids,z[ids],uv,c.native_front(uv,K,dist) if cam==CAMS[0] else None
def select(ids,depth,uv,labels,valid):
    x,y,inframe=c.xy_indices(uv)
    if valid is not None:inframe[inframe]=valid[y[inframe],x[inframe]]
    x,y=x[inframe],y[inframe]
    ids=ids[inframe];z=depth[inframe]; owner=labels[ids]
    grid=np.full((320,480),np.inf,'f')
    np.minimum.at(grid,(y,x),z)
    p=np.flatnonzero(owner>0)
    u=(owner[p].astype('i8')*320+y[p])*480+x[p]
    s=np.lexsort((z[p],u));p=p[s];u=u[s]
    if len(p):
        p=p[np.r_[True,np.diff(u)!=0]]
        near=cv2.erode(grid,c.K3)[y[p],x[p]]
        p=p[z[p]<=near+.15+.025*z[p]]
    return dict(id=ids[p].astype('i4'),x=x[p].astype('i2'),y=y[p].astype('i2'),track=owner[p].astype('B'),z=z[p].astype('f'))
def views():
    p=Path(CFG['front3_views'])
    assert sha(p)==CFG['front3_views_sha256']
    return {(r['raw'],r['camera']):r for r in read(p)}
def raw_labels(i,kind):
    root={'u':c.R,'f':F/'runtime'}[kind]
    p=root/f'inputs/mask/mask_0/Annotations/0065{i:03}.png'
    with Image.open(p) as im:return np.asarray(im)[::4,::4].copy().astype('B')
def labels(v):
    inst=cv2.imread(v['instance'],-1)
    sem=np.load(v['semantic'],allow_pickle=False)
    valid=cv2.imread(v['valid'],0)>0
    known=np.isin(inst,ACT)&(sem>=13)&(sem<=18)
    evaluation=np.where(valid&known,inst,0).astype('B')
    side=np.where(valid&(known|((inst==0)&(sem<=10))),inst,255).astype('B')
    return evaluation,side,valid,inst,sem
def path(i,k):return M/'laser'/f'{i:03}_{k}.npz'
def build():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(ACT)==16 and __debug__
    for p in ('/',M,ROOT):assert shutil.disk_usage(p).free>12e9
    paths=[c.D/x for x in ('frames.json','calibration.json','views.json')]
    frames,cal,raw=map(read,paths)
    raw={(r['raw'],r['camera']):r for r in raw}
    grid=views();tracks={}
    for i,r in enumerate(frames):
        for obj in r['objects']:
            tracks.setdefault(obj['track_id'],{})[i]=obj
    assert len(grid)==597
    out=M/'laser';out.mkdir(exist_ok=True)
    log={};dig=hashlib.sha256()
    for i,fr in enumerate(frames):
        b=(c.B/f'velodyne/0065{i:03}.bin').read_bytes()
        dig.update(b)
        xyz=np.frombuffer(b,dtype='<f4').reshape(-1,6)[:,:3]
        members,owner=prep(xyz,fr)
        for k,cam in enumerate(CAMS):
            v=grid[i,cam]
            assert v['K']==raw[i,cam]['K'] and v['timestamp_s']==raw[i,cam]['timestamp_s']
            for key in ('instance','semantic','valid'):assert sha(Path(v[key]))==v['input_sha256'][key]
            ev,side,valid,inst,sem=labels(v)
            ids,z,uv,native=project(raw[i,cam],frames,tracks,xyz,members,cal)
            rect=select(ids,z,uv,owner,valid)
            alt=select(ids,z,native,owner,None) if k==0 else rect
            values={'ev_'+name:a for name,a in rect.items()}
            values.update({'tr_'+name:a for name,a in alt.items()})
            p=path(i,k)
            if p.exists():
                with np.load(p,allow_pickle=False) as h:assert all(np.array_equal(h[n],a) for n,a in values.items())
            else:
                tmp=p.with_suffix('.part')
                with tmp.open('xb') as w:np.savez(w,**values)
                tmp.replace(p)
            log[p.name]=sha(p)
        if i%20==0:print('PROGRESS',i,shutil.disk_usage(M).free,flush=True)
    assert len(log)==597
    save(out/'index.json',dict(source=sha(Path(__file__)),continuity=sha(Path(c.__file__)),views=CFG['front3_views_sha256'],
            inputs={str(p):sha(p) for p in paths},scans=dig.hexdigest(),actors=ACT,files=log))
    print('PASS',sha(out/'index.json'),flush=True)
if __name__=='__main__':build()
