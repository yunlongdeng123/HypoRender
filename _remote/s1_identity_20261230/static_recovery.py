"""CPU preflight only. Disentangle background geometry evidence from 2-D region approval.
Each recovered raster sample names a real source beam and an independent witness.
No synthetic densification and no modification of masks, checkpoints or training.
"""
from pathlib import Path
from functools import lru_cache
import sys,os,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seed_road import *
from build_runtime import save as seal,put
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
OUT=BASE/'recovery'
PLANE=np.array(read(S/'plane.json')['plane_model'])
KEY=cc.CAMS[0]
def erode(x):
    return cv2.erode(x.astype('B'),np.ones((5,5),'B'),borderValue=1,borderType=0)>0
def lookup(native,raw,i):
    # Independently veto foreground in the exposure-corrected native grid.
    v=VIEWS[i,KEY];A=np.array(v['T_world_from_camera']);K=np.array(v['K'])
    E=np.array(FRAMES[i]['T_world_from_ego'])
    q=raw@(E[:3,:3].T@A[:3,:3])+(E[:3,3]-A[:3,3])@A[:3,:3]
    p=q@K.T
    xy=cc.native_front(p[:,:2]/np.maximum(.01,p[:,2:]),K,np.array(CAL[KEY]['source_distortion']))
    x,y,ok=cc.xy_indices(xy)
    return ok&(q[:,2]>.5)&native[y.clip(0,319),x.clip(0,479)]
@lru_cache(8)
def exposure(i):
    pts,ego=scan(i);tr,K=projection(i)
    d=arrays(R/f'cache/camera_{i:03}.npz')
    m=labels(i,0)
    xy,z,inside=project(pts,tr,K)
    # Match the training loader's final write when beams collide. Reject a
    # farther return behind the closest depth or a blocked first hit.
    src=np.flatnonzero(inside);u,v=xy[inside].T
    last=np.full((320,480),-1,'i4')
    np.maximum.at(last,(v,u),src)
    dep=np.where(last<0,0,z[last]*scale).astype('f')
    check(np.array_equal(dep,d['depth'][0]),'raster ordering',i)
    depth=(dep>.5*scale)&(dep<80*scale)
    old=erode(d['labels'].reshape(320,480)==0)&depth
    interior=erode(m['train']==0)&depth
    current=interior&m['static_ok']
    new=interior&(m['reason_train']==6)&old&~d['sky'].astype(bool).reshape(320,480)
    check(not (new&current).any(),'overlap')
    blocked=np.zeros(len(pts),bool);p=candidate(i)
    blocked[arrays(pin(p,PROOF['files'][p.name]))['blocked']]=True
    near=np.full((320,480),np.inf)
    np.minimum.at(near,(v,u),z[src])
    danger=np.zeros_like(depth);danger[v[blocked[src]],u[blocked[src]]]=True
    valid=(current|new)&~danger&~blocked[last]&(z[last]<=near+.15)
    ids=last[valid]
    good=lookup(m['train']==0,pts[ids],i)
    valid[valid]=good
    ids=last[valid]
    xyz=world(pts[ids],ego)
    plane_dist=abs(model(xyz)@PLANE[:3]+PLANE[3])/scale
    return dict(tree=cKDTree(xyz),xyz=xyz,ids=ids,new=new[valid],flat=np.flatnonzero(valid).astype('i4'),
                road=plane_dist<.25,old=old,current=current,available=new)
def proposal(i):
    d=exposure(i)
    choice=np.flatnonzero(d['new'])
    pts=d['xyz'][choice];road=d['road'][choice]
    best=np.full(len(pts),np.inf);other=np.full(len(pts),-1,'i2');beam=np.full(len(pts),-1,'i4')
    for j in range(max(i-3,0),min(i+4,199)):
        if i==j:continue
        peer=exposure(j)
        dist,idx=peer['tree'].query(pts,k=1,distance_upper_bound=.20,workers=1)
        ok=dist<best
        ok[ok]=peer['road'][idx[ok]]==road[ok]
        best[ok]=dist[ok];other[ok]=j;beam[ok]=peer['ids'][idx[ok]]
    good=other>=0;choice=choice[good]
    rows=np.zeros(len(choice),dtype=[('pixel','<i4'),('beam','<i4'),('witness_raw','<i2'),('witness_beam','<i4'),('distance_m','<f4'),('ground','?')])
    for name,value in zip(rows.dtype.names,[d['flat'][choice],d['ids'][choice],other[good],beam[good],best[good],road[good]]):
        rows[name]=value
    assert np.all(rows['witness_raw']!=i) and np.all(rows['distance_m']<=.2)
    new=np.zeros_like(d['old']);new.ravel()[rows['pixel']]=True
    assert n(new)==len(rows) and not np.any(new&(~d['available']|d['current']))
    return rows,dict(previous=d['old'],current=d['current'],rgb_only=d['available'],recovered=new,proposed=d['current']|new)
def main(mode):
    assert mode in ('--write','--verify')
    space('start');m=bind()
    assert m==read(HERE/'seed_audit.json')['mask_manifest_sha256']
    out=OUT/'beams';out.mkdir(exist_ok=True,parents=True)
    assert out.resolve()==out
    reports=read(BASE/'score/panels/manifest.json')['rows']
    K=np.array(CAL[KEY]['K']);dist=np.array(CAL[KEY]['source_distortion'])
    yy,xx=np.indices((320,480));uv=np.stack([xx,yy],2).reshape(-1,1,2).astype('d')
    xy=cv2.undistortPoints(uv,K,dist,P=K).reshape(320,480,2)
    counter=Counter();local={};evidence={}
    for i in RAW:
        rows,ms=proposal(i);p=out/f'{i:03}.npy'
        if mode=='--write':
            import io
            b=io.BytesIO();np.save(b,rows,allow_pickle=False);put(p,b.getvalue())
        assert np.array_equal(np.load(p,allow_pickle=False),rows)
        counts={k:n(v) for k,v in ms.items()};counts['recovered_ground']=n(rows['ground']);counter.update(counts)
        evidence[p.name]=dict(sha=digest(p),**counts)
        for r in reports:
            if r['raw']!=i or r['camera']!=KEY:continue
            x,y,u,v=r['xyxy'];xq,yq=2*xy[...,0],2*xy[...,1]
            area=(xq>=x)&(xq<u)&(yq>=y)&(yq<v)
            local[r['actor']+'_'+str(i)]={k:n(v&area) for k,v in ms.items()}
        if i%50==0:space(i)
    assert len(evidence)==199 and counter['recovered']>0
    result=dict(scope='native CAM_FRONT only, 199 times. Depth samples only, no seed/road-map or RGB changes.',
        witness='Existing RGB-only class 6, old and new 5x5 static interiors, no projected blocked beam, dual projection, closest surface within 15 cm, second scan within 3 times and 20 cm, same ground classification.',
        training_permitted=False,mask_manifest=m,script=digest(Path(__file__)),source_proof=digest(S/'sources.json'),
        per_frame=evidence,totals=dict(counter),panels=local)
    if mode=='--write':seal(OUT/'proposal.json',result)
    assert result==read(OUT/'proposal.json')
    print(dict(counter),local,flush=True);space('complete')
if __name__=='__main__':main(*sys.argv[1:])
