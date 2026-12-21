"""Training-only upper-scene tracks. Validate against a separate LiDAR overlap strip."""
import argparse, json
import numpy as np
import cv2
from scipy.spatial import cKDTree
from initialize import B,TRAIN,FOUR,CLIP,sha,coalesce,dump
cv2.setNumThreads(1)
def sample(n,c):
    assert n in TRAIN
    with np.load(B/'prepared/train'/f'{n:03d}.npz') as p:
        return dict(rgb=p['rgb'][c],valid=p['valid'][c],depth=p['depth'][c],k=p['K'][c],v=p['view'][c],
            bad=p['guard'][c]|p['ignore'][c])
def rays(s,uv):
    h=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(s['k']).T@s['v'][:3,:3]
    return h/np.linalg.norm(h,axis=1)[:,None]
def center(s):return -s['v'][:3,:3].T@s['v'][:3,3]
def gray(s):return cv2.cvtColor(s['rgb'],cv2.COLOR_RGB2GRAY)
def tracks(gray0,uv,dest):
    other=gray(dest)
    options=dict(winSize=(17,17),maxLevel=3,criteria=(3,22,.01),minEigThreshold=.00015)
    new,f,e=cv2.calcOpticalFlowPyrLK(gray0,other,uv,None,**options)
    prior,b,_=cv2.calcOpticalFlowPyrLK(other,gray0,new,None,**options)
    valid=(f[:,0]>0)&(b[:,0]>0)&(np.linalg.norm(prior-uv,axis=1)<.45)&(e[:,0]<16)
    u,v=np.rint(new).astype(int).T
    valid&=(u>7)&(v>7)&(u<472)&(v<312)
    valid&=(dest['valid']&~dest['bad'].astype(bool))[v.clip(0,319),u.clip(0,479)]
    return new,valid
def run(n,c,base):
    s=sample(n,c)
    # Select partners by measured translation, not elapsed time while stopped.
    d=np.linalg.norm(base-base[n],axis=1)
    candidates=np.array([i for i in TRAIN if i!=n])
    partners=[int(candidates[np.argmin(abs(d[candidates]-m))]) for m in [1.35,2.85,4.7]]
    assert len(set(partners))==3
    a,b,test=[sample(i,c) for i in partners]
    u,v=np.meshgrid(np.arange(10,470,3),np.arange(10,155,3))
    uv=np.column_stack([u.ravel(),v.ravel()]).astype('f')
    gray0=gray(s)
    texture=cv2.cornerMinEigenVal(gray0,5)
    keep=s['valid']&~s['bad'].astype(bool)&(texture>.00023)
    uv=uv[keep[v.ravel(),u.ravel()]]
    ab=[tracks(gray0,uv,p) for p in (a,b,test)]
    directions=np.stack([rays(t,x) for t,x in zip([s,a,b],[uv,ab[0][0],ab[1][0]])])
    cameras=np.stack([center(t) for t in (s,a,b)])
    projector=np.eye(3)-directions[:,:,:,None]*directions[:,:,None,:]
    lhs=projector.sum(0)
    rhs=(projector@cameras[:,None,:,None]).sum(0)
    xyz=np.linalg.solve(lhs+np.eye(3)*1e-10,rhs)[:,:,0]
    good=ab[0][1]&ab[1][1]&ab[2][1]
    good&=np.linalg.eigvalsh(lhs)[:,0]>.00023
    errors=[]
    for t,q in zip([s,a,b,test],[uv]+[p[0] for p in ab]):
        cam=xyz@t['v'][:3,:3].T+t['v'][:3,3]
        z=cam[:,2]
        px=(cam@t['k'].T)[:,:2]/z[:,None].clip(.01)
        err=np.linalg.norm(px-q,axis=1)
        good&=(z>3)&(z<125)&(err<(.95 if t is test else .60))
        errors.append(err)
    x,y=uv.astype(int).T
    depth=s['depth'][y,x]
    z0=xyz@s['v'][2,:3]+s['v'][2,3]
    # Compare before depth rejection. This check never supplies a triangulation constraint.
    overlap=good&(depth>0)&(y>=110)
    rel=abs(z0[overlap]/depth[overlap]-1)
    upper=good&(y<127)&(xyz[:,2]>center(s)[2]+1)&(depth==0)
    q=np.flatnonzero(upper)
    size=(z0[q]*1.65/s['k'][0,0]).clip(.032,.40)
    out=np.column_stack([xyz[q],s['rgb'][y[q],x[q]]/255.,np.full(len(q),-1),
        np.full(len(q),n),size]).astype('f')
    return out,rel,dict(raw=n,cam=c,partners=partners,count=len(q),overlap=int(len(rel)),
       fourth_view_median_px=float(np.median(errors[-1][q])) if len(q) else None)
def main(stage):
    ids={'four':FOUR,'clip':[i for i in CLIP if i in TRAIN],'all':[i for i in TRAIN if i%3==0]}[stage]
    base=np.zeros((198,3))
    for i in TRAIN:
        with np.load(B/'prepared/train'/f'{i:03d}.npz') as z:
            base[i]=center(dict(v=z['view'][0]))
    a=[];r=[];meta=[]
    for n in ids:
        for c in range(3):
            cloud,rel,row=run(n,c,base)
            a.append(cloud);r.append(rel);meta.append(row)
    rel=np.concatenate(r)
    pts=coalesce(np.vstack(a),.12)
    metrics=dict(stage=stage,anchors=ids,count=len(pts),overlap=len(rel),median_rel=float(np.median(rel)),
        within_10pct=float((rel<.1).mean()),fourth_median_px=float(np.median([x['fourth_view_median_px'] for x in meta if x['count']])),
        script=sha(B/'facade.py'))
    print(metrics,flush=True)
    assert len(rel)>=40 and metrics['median_rel']<.10 and metrics['within_10pct']>.6 and metrics['fourth_median_px']<.6
    assert len(pts)>500 and np.isin(pts[:,7],TRAIN).all()
    if stage=='all':
        np.save(B/'prepared/facade.npy',pts)
        metrics['sha']=sha(B/'prepared/facade.npy')
    dump(B/('facade_'+stage+'.json'),dict(**metrics,rows=meta))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['four','clip','all'])
    main(p.parse_args().stage)
