"""Partition Waymo points, colour one skinned instance and build split-safe supervision."""
from pathlib import Path
import numpy as np
import cv2, json, argparse, hashlib
from scipy.spatial import cKDTree
B=Path(__file__).resolve().parent
FOUR=[70,80,90,96]
CLIP=list(range(80,97))
CROSS=[115,120,125,130]
TRAIN=[n for n in range(198) if n%5!=4]
VALID=list(range(4,198,5))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):
    p.write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
def coalesce(a,step):
    key=np.floor(a[:,:3]/step).astype(np.int64)+500000
    assert (key>=0).all() and (key<1000000).all()
    code=key[:,0]*10**12+key[:,1]*10**6+key[:,2]
    _,idx=np.unique(code,return_index=True)
    return a[idx]
def partition(x,T,size,avail):
    # owner -1 static, -2 uncertain, 0 articulated, other positive IDs independent rigid.
    ids=np.full(len(x),-1,np.int16)
    local=x.copy()
    for j in np.flatnonzero(avail):
        half=size[j]*.5
        t=T[j]
        sel=np.flatnonzero(np.abs(x[:,0]-t[0,3])<np.linalg.norm(half)+.3)
        y=(x[sel]-t[:3,3])@t[:3,:3]
        inside=(np.abs(y)<half).all(1)
        loose=(np.abs(y)<(half+[.12,.12,.06])).all(1)
        z=y[:,2]+half[2]
        # Exclude near-ground returns from the body. Keep road only below the foot plane.
        floor=.08 if j==0 else .05
        keep=inside & (z>floor)
        reject=sel[loose&(z>-.035)&(~keep)]
        take=sel[keep]
        ids[reject]=-2
        local[take]=y[keep]
        ids[take]=np.where(ids[take]==-1,j,-2)
    return ids,local
def load(n,corrected):
    z=np.load(B/'data'/f'{n:03d}.npz')
    c=np.load(B/'corrected'/f'{n:03d}.npz') if corrected else z
    return z,c

def make(n,m,corrected,out):
    z,c=load(n,corrected)
    xyz=z['xyz']-m['origin']
    rgb=c['rgb']
    K=z['K']
    view=z['view']
    view[:,:3,3]+=view[:,:3,:3]@m['origin']
    depth=c['depth']
    valid=c['valid'].astype(bool)
    uv=c['uv'].astype(int)
    cams=z['cam'].astype(int)
    ok=(uv>=0).all(1)&(uv<[480,320]).all(1)
    xyz=xyz[ok];cams=cams[ok];x,y=uv[ok].T
    good=valid[cams,y,x] & (depth[cams,y,x]>.4)
    xyz=xyz[good];cams,x,y=[a[good] for a in (cams,x,y)]
    ids,local=partition(xyz,m['T'][n],m['size'][n],m['avail'][n])
    colors=rgb[cams,y,x]
    mask=np.zeros((3,320,480),np.uint8)
    guard=np.zeros_like(mask)
    ignore=np.zeros_like(mask)
    human=ids==0
    mask[cams[human],y[human],x[human]]=1
    unsure=ids==-2
    ignore[cams[unsure],y[unsure],x[unsure]]=1
    for cam in range(3):
        guard[cam]=cv2.dilate(mask[cam],np.ones((9,9),np.uint8))
        ignore[cam]=cv2.dilate(ignore[cam],np.ones((3,3),np.uint8))
    item=dict(n=n,hits=mask.sum((1,2)).tolist(),static=int((ids==-1).sum()),
        dynamic=int((ids>0).sum()),dropped=int(unsure.sum()),person=int(human.sum()))
    if out:
        sub=out/('holdout' if n%5==4 else 'train')
        dst=sub/f'{n:03}.npz'
        np.savez(dst,K=K,view=view,rgb=rgb,valid=valid,depth=depth,mask=mask,guard=guard,ignore=ignore)
        item['packet']=sha(dst)
    if n%5==4:return item,None,None
    points=np.column_stack([local,colors/255.,ids,np.full(len(ids),n)]).astype('f')
    return item,points[(ids==-1)|(ids>0)],points[human]

def main(stage,original):
    cv2.setNumThreads(1)
    motion=dict(np.load(B/'motion.npz'))
    stages={'four':FOUR,'clip':CLIP,'cross':CROSS,'all':TRAIN+VALID}
    out=B/'prepared' if stage=='all' else None
    assert stage!='all' or not original
    if out:
        assert not (B/'runs').exists()
        for k in ('holdout','train'):(out/k).mkdir(parents=True,exist_ok=True)
    stats=[]; static=[]; rigid=[];body=[]
    for n in stages[stage]:
        item,cloud,human=make(n,motion,not original,out)
        stats.append(item)
        if n%5==4:continue
        body.append(human)
        if not out:continue
        static.append(coalesce(cloud[cloud[:,6]==-1],.075))
        rigid.append(cloud[cloud[:,6]>0])
        if len(static)>=20:
            static=[coalesce(np.vstack(static),.075)]
            print(n,len(static[0]),flush=True)
    hits=np.array([s['hits'] for s in stats])
    result=dict(stage=stage,corrected=not original,frames=len(stats),views=3*len(stats),
        positive_views=(hits>0).sum(0).tolist(),target_hits=hits.sum(0).tolist(),samples=stats)
    if stage in ('four','clip'): assert hits[:,0].min()>30
    if stage=='cross':assert hits[0,0]>30 and hits[-1,1]>30
    if out:
        a=coalesce(np.vstack(static),.075)
        # Remove residual above-road seeds in the training target's entire swept volume.
        tree=cKDTree(a[:,:3])
        remove=np.zeros(len(a),bool)
        for r in TRAIN:
            t=motion['T'][r,0]
            d=motion['size'][r,0]*.5
            ix=np.asarray(tree.query_ball_point(t[:3,3],np.linalg.norm(d)+.3),int)
            loc=(a[ix,:3]-t[:3,3])@t[:3,:3]
            remove[ix[((np.abs(loc)<d+[.09,.09,.05]).all(1))&(loc[:,2]>-d[2]+.12)]]=True
        a=a[~remove]
        rng=np.random.default_rng(692)
        if len(a)>490000:a=a[rng.choice(len(a),490000,replace=False)]
        groups=[]
        b=np.vstack(rigid)
        for j in np.unique(b[:,6]):
            groups.append(coalesce(b[b[:,6]==j],.043))
        rigid=np.vstack(groups)
        h=np.vstack(body)
        cloud=np.vstack([a,rigid])
        for q in (cloud,h):assert np.isin(q[:,7],TRAIN).all()
        assert len(a)>60000 and len(h)>1000 and (h[:,6]==0).all()
        scales=[]
        for q in [a]+groups:
            dist=cKDTree(q[:,:3]).query(q[:,:3],k=2)[0][:,1]
            scales.append(np.clip(.69*dist,.018,.24 if q is a else .12))
        np.savez(out/'seed.npz',cloud=cloud,scales=np.concatenate(scales).astype('f'),human=h)
        result.update(seed_sha256=sha(out/'seed.npz'),static=len(a),swept_removed=int(remove.sum()),
            rigid=len(rigid),rigid_instances=len(groups),person_train=len(h),train=159,validation=39)
    dest=B/(('original_' if original else 'init_')+stage+'.json')
    dump(dest,result)
    print({k:v for k,v in result.items() if k!='samples'})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['four','clip','cross','all'])
    ap.add_argument('--original',action='store_true')
    args=ap.parse_args()
    main(args.stage,args.original)
