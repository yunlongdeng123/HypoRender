"""Recover actual visible static surfaces without changing an instance label.
All distances are in metres. Each accepted return is paired with another acquisition.
"""
import os,sys,shutil,hashlib,json,resource
from pathlib import Path
from functools import lru_cache
from collections import Counter
HERE=Path(__file__).resolve().parent
if not __debug__ or os.getenv('CUDA_VISIBLE_DEVICES')!='': raise RuntimeError('CPU only, assertions required')
sys.path.insert(0,str(HERE.parent/'s1_identity_20261230'))
import seed_road as sr
from seed_road import np,cv2,cKDTree,scale,T,digest,read,arrays,labels,scan,projection,model,world,FRAMES
N=sr.W/HERE.name/'cover'
I=sr.BASE
R=I/'runtime'
assert N.resolve()==N and HERE.name=='s1_geometry_20261231'
def space():
    free=min(shutil.disk_usage(p).free for p in ['/',HERE,N])
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert free>10_000_000_000 and peak<3_000_000_000
    print(dict(free=free,rss=peak),flush=True)
space()
CAMS=sr.cc.CAMS
V={(v['raw'],v['camera']):v for v in read(R/'views.json')}
assert len(V)==597
PL=np.array(read(I/'seeds/plane.json')['plane_model'])
PL[3]/=scale
old=read(I/'bound.json')['files']
sha=lambda b:hashlib.sha256(b).hexdigest()
def pin(p):
    assert old[str(p)]==digest(p),p
def write(p,data):
    p=N/p
    assert N in p.parents and p.resolve()==p
    if p.exists():assert p.read_bytes()==data,p
    else:
        with p.open('xb') as f:f.write(data)
    return sha(data)
def save(p,**kw):
    import io
    b=io.BytesIO();np.savez(b,**kw)
    return write(p,b.getvalue())
def report(p,d):return write(p,(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
ROC=N.parent/'rolling/rolling.json'
assert digest(ROC)=='e3f71f4af43a968301c7b1addc30999a43c119f160cc78778263cb04dbd41be9'
SENS={(s['raw'],s['camera']):s for s in read(ROC)['rows']}
def geom(i,k):
    v=V[i,CAMS[k]]
    P=T@np.array(v['T_source_world_from_camera'])
    P[:3,:3]/=scale
    np.testing.assert_allclose(P,SENS[i,CAMS[k]]['c2w'],atol=1.e-10,rtol=0)
    P[:3,3]/=scale
    return np.array(v['K']),P
def solve(x,s,native):
    # NumPy replay of rolling.solve for static returns. Coordinates already in metres.
    v,w=np.array(s['v']),np.array(s['omega'])
    rate=-v-np.cross(w,x)
    k1,k2,p1,p2,k3=s['dist']
    def lens(q,both):
        a,b=np.clip(q[:,:2]/np.maximum(.05,q[:,2:]),-.65,.65).T
        r=a*a+b*b
        u=r*(k1+r*(k2+r*k3))
        ab=2*a*b
        du=a*u+p1*ab+p2*(r+2*a*a)
        if not both:return a+du
        dv=b*u+p2*ab+p1*(r+2*b*b)
        return np.stack((du,dv),1)*q[:,2:]
    q=x
    for _ in range(3):
        frac=1-(lens(q,False)*s['fx']+s['cx']+.5)/s['width']
        dt=s['wait']+s['duration']*np.clip(frac[:,None],0.,1.)
        q=x+rate*dt
    q+=np.cross(w,v)*dt**2
    if native:q[:,:2]+=lens(q,True)
    return q
def inside(a,r=1):
    return cv2.erode(a.astype('B'),np.ones((2*r+1,)*2,'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
@lru_cache(maxsize=3)
def eligibility(i,k):
    v=V[i,CAMS[k]]
    for key in ['semantic','quality','valid','image']:
        assert digest(v[key])==v['input_sha256'][key]
    sem=np.load(v['semantic'],allow_pickle=False)
    ok=cv2.imread(v['valid'],0)>0
    m=labels(i,k)
    lab=m['train']
    if k==0:
        y,x=np.indices(lab.shape,dtype='f')
        K=np.array(v['K']);D=np.array(sr.CAL[CAMS[k]]['source_distortion'])
        uv=cv2.undistortPoints(np.stack([x,y],-1).reshape(-1,1,2),K,D,P=K).reshape(320,480,2)
        warp=lambda z:cv2.remap(z,uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
        sem=warp(np.where(ok,sem,255).astype('B'))
        p=R/f'cache/camera_{i:03}.npz';pin(p)
        with np.load(p,allow_pickle=False) as z:
            assert np.array_equal(z['labels'],lab)
            im=np.rint(z['gt'].transpose(1,2,0)*255).clip(0,255).astype('B')
    else:im=cv2.imread(v['image'])[:,:,::-1]
    road=inside((sem==0)&((lab==0)|(lab==255)),2)
    clear=inside((lab==0)&(sem<10),1)
    # Unknown is never made a background label. Only a grounded road return can witness it.
    safe=road|clear
    if k:safe&=ok
    assert not (safe&(lab>0)&(lab<255)).any()
    return safe,road,im,lab,m['static_ok']
def beams(i,k,pts,blocked):
    K,P=geom(i,k)
    safe,road,img,lab,ok=eligibility(i,k)
    q=(pts-P[:3,3])@P[:3,:3]
    z=q[:,2]
    ids=np.flatnonzero((z>.5)&(z<80)&(abs(q[:,0])<z*.56)&(abs(q[:,1])<z*.4))
    q[ids]=solve(q[ids],SENS[i,CAMS[k]],not k)
    ids=ids[(z[ids]>.5)&(z[ids]<80)]
    uv=q[ids]@K.T
    x,y=np.floor(uv[:,:2]/uv[:,2:]).astype('i4').T
    a=(x>=0)&(x<480)&(y>=0)&(y<320)
    ids=ids[a];x=x[a];y=y[a]
    pixel=y*480+x
    near=np.full(lab.shape,1e4)
    np.minimum.at(near.ravel(),pixel,z[ids])
    danger=np.zeros_like(safe);danger.ravel()[pixel[blocked[ids]]]=True
    danger=cv2.dilate(danger.astype('B'),np.ones((3,3),'B'))!=0
    # First unoccluded return per source pixel. Veto discontinuities along foreground silhouettes.
    a=(z[ids]==near.ravel()[pixel]) & (z[ids]<=cv2.erode(near,np.ones((3,3),'B')).ravel()[pixel]+.2+.015*z[ids])
    a&=(safe&~danger).ravel()[pixel]
    assert not blocked[ids[a]].any()
    ids=ids[a];u=x[a];v=y[a];p=pixel[a]
    xyz=pts[ids]
    ground=abs(xyz@PL[:3]+PL[3])<.25
    a=(lab[v,u]==0)|(ground&road[v,u])
    a&=(~road[v,u]|ground)
    ids,u,v,p,ground=[arr[a] for arr in (ids,u,v,p,ground)]
    d=np.zeros(len(ids),dtype=DT)
    d['beam']=ids;d['raw']=i;d['cam']=k;d['pix']=p
    d['xyz']=pts[ids];d['rgb']=img[v,u]
    d['depth']=z[ids];d['ground']=ground;d['unknown']=lab[v,u]==255;d['new']=~ok[v,u]
    assert not np.any(d['unknown']&~d['ground'])
    return d
DT=np.dtype([('raw','i2'),('cam','u1'),('beam','i4'),('pix','i4'),('xyz','f4',3),('rgb','u1',3),('depth','f4'),('ground','?'),('unknown','?'),('new','?'),('ref','i2'),('other','i4'),('dist','f4')])
@lru_cache(maxsize=6)
def frame(i):
    cloud,ego=scan(i)
    p=sr.candidate(i);assert digest(p)==sr.PROOF['files'][p.name]
    blocked=np.zeros(len(cloud),bool)
    blocked[arrays(p)['blocked']]=True
    xyz=model(world(cloud,ego))/scale
    a=np.concatenate([beams(i,k,xyz,blocked) for k in range(3)])
    return a,cKDTree(a['xyz'])
def supported(i):
    a=frame(i)[0].copy();a['dist']=np.inf
    # Bracket the source by independent adjacent acquisitions. Reject unsupported points.
    for j in (i-1,i+1):
        if j<0 or j>=199:continue
        b,tree=frame(j)
        dist,idx=tree.query(a['xyz'],k=1,distance_upper_bound=.20,workers=1)
        keep=dist<a['dist']
        keep[keep]=b['ground'][idx[keep]]==a['ground'][keep]
        a['ref'][keep]=j;a['other'][keep]=b['beam'][idx[keep]];a['dist'][keep]=dist[keep]
    a=a[np.isfinite(a['dist'])]
    assert np.all(np.abs(a['raw']-a['ref'])==1) and np.all(a['dist']<=.2)
    return a
def main():
    assert sys.argv[1:] in (['--write'],['--verify'])
    sources=hashlib.sha256()
    files={};totals={c:Counter() for c in CAMS}
    for i in range(199):
        sources.update(sr.frame_paths(i)[0].read_bytes())
        a=supported(i)
        for k,c in enumerate(CAMS):
            d=a[a['cam']==k]
            totals[c].update(accepted=len(d),unknown=int(d['unknown'].sum()),ground=int(d['ground'].sum()),new=int(d['new'].sum()),possible=int((frame(i)[0]['cam']==k).sum()))
        name=f'rays_{i:03}.npz'
        if sys.argv[1]=='--verify': assert (N/name).is_file()
        files[name]=save(name,hits=a)
        if i%30==0:print('raw',i,totals,flush=True);space()
    assert sources.hexdigest()==sr.laser['scans']
    result=dict(files=files,scans=sources.hexdigest(),source=digest(__file__),views=digest(R/'views.json'),pins=digest(I/'bound.json'),totals=totals)
    result['sensor']=digest(ROC)
    report('rays.json',result)
    print(totals);space()
if __name__=='__main__':main()
