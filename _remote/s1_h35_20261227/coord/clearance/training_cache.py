"""Training-only clearance witnesses. No image reads outside the 160 training times.
Internal SSD cache contains only measured returns near the training camera path.
"""
from audit import *
assert sha(HOME/'audit.py')=='41b6c48abb4fbfcf255d7c0e1c18fd752f89558ed752d12fb961ced8f7e6f85c'
ROOT=J/'coord/clearance'
CACHE=ROOT/'train160'
cfg=read(R1/'config_C.json')
tr=views(R1)
xyz0=np.array([np.array(tr[i,c]['T_source_world_from_camera'])[:3,3] for i in TRAIN for c in cams])-anchor
assert xyz0.shape==(480,3)
def write(p,data):
    p=Path(p)
    assert p.parent==HOME or ROOT in p.parents
    if p.exists():
        assert p.read_bytes()==data,p
        return
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.parent/(p.name+f'.{os.getpid()}.part')
    with tmp.open('xb') as f:f.write(data)
    os.link(tmp,p)
    tmp.unlink()
def dump(p,value):
    write(p,(json.dumps(value,indent=1,allow_nan=False)+'\n').encode())
def array(p,**data):
    import io
    tmp=io.BytesIO()
    np.savez(tmp,**data)
    write(p,tmp.getvalue())
def signatures():
    return dict(source=sha(__file__),audit=sha(HOME/'audit.py'),common=sha(HERE/'cpu_data.py'),
        offset=sha(S/'offsets.json'),camera_centres=digest(xyz0),raw_source=X['source'],top=sha(L/'sweeps.json'),
        config=sha(R1/'config_C.json'),road_map=sha(R1/'cache/road_map.npz'),times=TRAIN)
def tracks():
    data={};pin=hashlib.sha256()
    for i in TRAIN:
        path=Path(cfg['editable_observations'])/'observations'/f'{i:03d}.json'
        obj=read(path)
        assert obj['raw']==i
        pin.update(path.read_bytes())
        for v in obj['boxes']:
            if v.get('measured_lidar_points',0)>=3:
                data.setdefault(v['track'],[]).append(v['center_world'][:2])
    allowed={key for key,v in data.items() if len(v)>=3 and pdist(v).max()>=3.}
    return allowed,pin.hexdigest()
def make():
    evidence=CACHE/'manifest.json'
    if evidence.exists():return
    ptr=cKDTree(xyz0[:,:2])
    allow,tag=tracks()
    total=np.zeros((5,2),int);clouds=[];rr=[];mobile=[]
    for i,frame in frames():
        p=L/'top'/f'{i:03d}.npz'
        entry=X['frames'][len(rr)]
        assert entry['raw']==i and entry['sha']==sha(p)
        with np.load(p) as f:
            u=f['unit'].astype(float);u/=np.linalg.norm(u,axis=1,keepdims=True)
            o=f['origin'].astype(float)
            live=[o[r>0]+r[r>0,None]*u[r>0] for r in (f['r'],f['r2'])]
            ego=f['ego']
        extra,cnt=peripheral(frame)
        cnt[0]=entry['first'],entry['second']
        total+=cnt
        points=np.concatenate([*live,extra])
        assert len(points)==cnt.sum()
        points[:,2]+=dz[i]
        # An overinclusive cylinder: 0.5 + max(.15+3*.5, .12+2*.5) = 2.15 m in XY.
        points=points[np.all((points[:,:2]>xyz0[:,:2].min(0)-2.16)&(points[:,:2]<xyz0[:,:2].max(0)+2.16),1)]
        points=points[ptr.query(points[:,:2],distance_upper_bound=2.16)[0]<=2.16]
        veh=(points-[0.,0.,dz[i]]-ego[:3,3])@ego[:3,:3]
        move=np.zeros(len(points),bool);other=move.copy()
        for obj in frame.laser_labels:
            b=obj.box;c,s=np.cos(b.heading),np.sin(b.heading)
            local=(veh-[b.center_x,b.center_y,b.center_z])@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
            inside=(abs(local)<=(np.array([b.length,b.width,b.height])*.5+.15)).all(1)
            if obj.id in allow and obj.type==1:move|=inside
            else:other|=inside
        rr.append(np.full(len(points),i,np.uint8));mobile.append(move&~other);clouds.append(points.astype('f'))
        if len(rr)%40==0:print('scan',len(rr),sum(map(len,rr)),flush=True)
    assert len(rr)==160
    # Also cache independent road/pole support. Use runtime-pinned training semantics only.
    d=identity(R1)
    m=road_flags(R1,d)
    array(CACHE/'clouds.npz',xyz=np.concatenate(clouds),raw=np.concatenate(rr),mobile=np.concatenate(mobile),
        road=d['pt'][m['core']]-anchor,pole=d['pt'][m['pole']]-anchor)
    dump(evidence,dict(signatures(),evidence=sha(CACHE/'clouds.npz'),source_tracks=tag,counts=total.tolist(),
            retained=sum(map(len,rr)),mobile=int(np.concatenate(mobile).sum()),road=int(m['core'].sum()),pole=int(m['pole'].sum())))
def records():
    make()
    p=CACHE/'manifest.json'
    rec=read(p)
    assert all(rec[k]==v for k,v in signatures().items())
    assert tracks()[1]==rec['source_tracks'] and sha(CACHE/'clouds.npz')==rec['evidence']
    with np.load(CACHE/'clouds.npz',allow_pickle=False) as f:
        assert set(f['raw'])<=set(TRAIN)
        return {k:f[k] for k in f.files},rec
if __name__=='__main__':print('TRAIN_CACHE_OK',records()[1])

