"""Export only the median right-camera training geometry in the existing static RGB mask.
Training-only temporal leave-neighborhood-out. Direct rays are for auditing, never for selecting a target.
"""
from pixel import targets, m, np, HERE, Path, count, s
import hashlib,io,json
cam='CAM_FRONT_RIGHT'
out=m.W/HERE.name/'median_targets'
def load(p,sha):
    b=Path(p).read_bytes()
    assert hashlib.sha256(b).hexdigest()==sha
    return np.load(io.BytesIO(b),allow_pickle=False)
def build():
    algorithm='9db2c812ba0e99bcdcce9ae8a2c4c2030c5b3be2788b095ed0efde86f927e2e5'
    assert m.sha(HERE/'pixel.py')==algorithm
    path=m.H/'world_support.npz'
    cloud_sha='c001df31b8af518aed27602111f6d103a29f58bbd6f2b91e77f137b9eeb5dc99'
    with load(path,cloud_sha) as d:cloud,frames=d['xyz'],d['raws']
    train=set(i for i in range(199) if i%5!=4)
    assert set(np.unique(frames))==train
    V=next(p for p in s.PINS if p.name=='views.json')
    assert m.sha(V)==s.PINS[V]
    # The metadata file has the older 140-time split. Match the actual 5K training observations.
    used=[]
    traces=['668f285f0473f1680ba0a8eecc4484c642f6e59705a659cb4a6d92e1a4351d9a','774f2c72d68106712fbe25b86aece76a4abab4a7d477668801748063ed9569a5']
    for stage,digest in zip(['formal_R','formal_SH'],traces):
        f=m.ROOT/'job'/stage/'steps.jsonl'
        assert m.sha(f)==digest
        used.extend((v['raw'],v['camera_name']) for v in map(json.loads,f.read_text().splitlines()))
    assert len(used)==5000 and set(used)=={(i,c) for i in train for c in m.CAM.values()}
    views={d['raw']:d for d in m.read(V) if d['camera']==cam and (d['raw'],cam) in set(used)}
    assert set(views)==train
    maskfile=HERE.parent/'s1_side_audit_20261225/records/road.json'
    rayfile=HERE.parent/'s1_visibility_loss_20261225/records/rays.json'
    assert m.sha(maskfile)=='3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb'
    assert m.sha(rayfile)=='b5d724f892a3abf6deb22d19313f142e2185a8224c4c8e16a540f9754302b531'
    masks,signals=map(m.read,(maskfile,rayfile))
    assert signals['actors'][2]==4 and signals['train_only']
    out.mkdir(exist_ok=True)
    record=dict(folder=str(out),source=m.sha(Path(__file__)),camera=cam,algorithm=algorithm,
        traces=traces,masks=m.sha(maskfile),rays=m.sha(rayfile),world=cloud_sha,train_only=True,steps=0,rows={})
    audit=[]
    for i in sorted(train):
        v=views[i]
        key=f'{i:03}_{cam}.npy'
        mask=np.unpackbits(load(Path(masks['folder'])/key,masks['masks'][key])).reshape(320,480)>0
        label=Path(v['instance'])
        assert m.sha(label)==v['input_sha256']['instance']
        owner=m.cv2.imdecode(np.frombuffer(label.read_bytes(),np.uint8),-1)
        area=mask&(owner==4)
        if area.any():
            _,d=targets(cloud,frames,i,v,0.)
            pix=np.flatnonzero(area&(d>0))
            z=d.ravel()[pix]
        else:pix,z=np.empty(0,np.int64),np.empty(0)
        assert np.isfinite(z).all() and ((z>1)&(z<65)).all()
        pack=np.column_stack((pix,z)).astype('f')
        p=out/key
        if p.exists():assert np.array_equal(np.load(p),pack)
        else:np.save(p,pack)
        q=load(Path(signals['folder'])/key,signals['rows'][key]['sha'])
        rays=q[q[:,1]==2]
        uv=rays[:,0].astype(int)
        assert area.ravel()[uv].all()
        _,a,b=np.intersect1d(uv,pix,assume_unique=True,return_indices=True)
        e=abs(pack[b,1]-rays[a,2])
        hit=e<=s.tol(rays[a,2])
        audit.append(np.stack((e,hit)))
        record['rows'][key]=dict(raw=i,mask=count(area),n=len(pack),direct=len(uv),shared=len(e),
            correct=count(hit),sha=m.sha(p))
        if i%25==0:print(i,len(pack),flush=True)
    rec=list(record['rows'].values())
    row={k:sum(r[k] for r in rec) for k in ['mask','n','direct','shared','correct']}
    row['active']=sum(r['n']>0 for r in rec)
    e,h=np.concatenate(audit,axis=1)
    row['mae']=m.summary(e)
    row['sha_manifest']=hashlib.sha256(''.join(r['sha'] for r in rec).encode()).hexdigest()
    assert row['direct']==232623 and row['correct']==int(h.sum())
    record['totals']=row
    m.save(HERE/'records/targets.json',record)
    print(row,flush=True)
if __name__=='__main__':build()
