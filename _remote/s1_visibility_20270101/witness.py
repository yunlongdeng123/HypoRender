"""Generate supervision without any prediction, checkpoint or held-out result."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import os, sys, time, hashlib
from prepare import G,N,X,H,CAMS,read,sha,load,blob,space,cv2,np
sys.path.insert(0,str(G))
import cover_beams as cb

ROOT=X/'witness'
SHAPE=(320,480)
cv2.setNumThreads(1)
views={(v['raw'],CAMS.index(v['camera'])):v for v in read(N/'runtime/views.json')}
masks={v['file']:v['sha256'] for v in read(N/'masks/manifest.json')['rows']}
fields=read(N/'masks/fields/index.json')['files']
rays=read(N/'cover/manifest.json')['files']
clock=read(N/'rolling/rolling.json')
sens={(r['raw'],CAMS.index(r['camera'])):r for r in clock['rows']}
uv=np.stack(np.indices(SHAPE,dtype='f')[::-1],-1)
def filename(i,k,native=False):
    assert k==0 or not native
    return f"{i:03}_{k}{'_native' if native else ''}.npz"
def erode(x):
    return cv2.erode(x.astype('B'),np.ones((3,3),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
def sample(a,xy,fill=0):
    return cv2.remap(a,xy,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=fill)

@lru_cache(9)
def current(i,k,native):
    v=views[i,k]; name=filename(i,k)
    for key in ['valid','image','semantic','depth']:assert sha(v[key])==v['input_sha256'][key]
    lab=load(N/'masks'/name,masks[name])
    f=load(N/'masks/fields'/name,fields[name])
    sem=np.load(v['semantic'],allow_pickle=False).astype('B')
    valid=cv2.imread(v['valid'],0)>0
    risk=f['conflict']|f['inactive']|(f['exact']!=0)
    img=cv2.imread(v['image'])[:,:,::-1].copy()
    with np.load(v['depth']) as zz:z=zz['depth'].astype('f')
    if native:
        K=np.array(v['K']);D=np.array(sens[i,k]['dist'])
        xy=cv2.undistortPoints(uv.reshape(-1,1,2),K,D,P=K).reshape(*SHAPE,2)
        valid=sample(valid.astype('B'),xy)>0
        sem=sample(sem,xy,255)
        risk=(sample(risk.astype('B'),xy,1)>0)|(sample(lab['physical'],xy,1)!=255)
        z=sample(z,xy)
        with np.load(N/'runtime/cache'/f'camera_{i:03}.npz') as a:
            img=np.rint(a['gt'].transpose(1,2,0)*255).clip(0,255).astype('B')
            assert np.array_equal(a['labels'],lab['train'])
    ids=lab['train' if native else 'physical']
    if k:assert np.array_equal(lab['physical'],lab['train'])
    body=(ids>0)&(ids<255)
    safe=valid&~risk&(sem<=10)&~body
    trust=erode(safe)
    dist=cv2.distanceTransform((~body).astype('B'),cv2.DIST_L2,5)
    # One-cell uncertainty at an annotated edge. Current laser can still supervise outside it.
    contour=np.minimum(dist/3.,1.)**2
    return dict(ids=ids,valid=valid,z=z,sem=sem,trust=trust,safe=safe,dist=dist,contour=contour,
                img=img,gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY))

@lru_cache(6)
def cloud(i):
    key=f'rays_{i:03}.npz'
    h=load(N/'cover'/key,rays[key])['hits']
    assert (h['raw']==i).all() and (abs(h['ref']-i)==1).all() and (h['dist']<=.2).all()
    return h

def reproject(i,k,native,j,frame):
    h=cloud(j);h=h[h['cam']==k]
    if i==j and (k or native):
        pix,z=h['pix'],h['depth']
    else:
        s=sens[i,k];P=np.array(s['c2w'])
        q=cb.solve((h['xyz']-P[:3,3]/clock['scale'])@P[:3,:3],s,native)
        proj=q@np.array(views[i,k]['K']).T
        x,y=np.floor(proj[:,:2]/np.maximum(.05,proj[:,2:])).astype('i4').T
        ok=(q[:,2]>.5)&(x>=0)&(x<480)&(y>=0)&(y<320)
        pix=y[ok]*480+x[ok]; z=q[ok,2];h=h[ok]
    ix=np.lexsort((z,pix))
    sel=ix[np.r_[True,np.diff(pix[ix])!=0]] if len(ix) else ix
    zmap=np.full(SHAPE,np.inf,'f')
    if i!=j:
        # Nearest sample first. A color failure never exposes a farther surface.
        diff=abs(h['rgb'][sel].astype('f')-frame['img'].reshape(-1,3)[pix[sel]]).mean(1)
        sel=sel[diff<18]
    zmap.ravel()[pix[sel]]=z[sel]
    return zmap

def flow_vote(f,g):
    def flow(x,y):return cv2.calcOpticalFlowFarneback(x['gray'],y['gray'],None,.5,3,15,3,5,1.2,0)
    a=flow(f,g);xy=uv+a
    fb=a+cv2.remap(flow(g,f),xy,None,cv2.INTER_LINEAR)
    delta=cv2.absdiff(f['img'],cv2.remap(g['img'],xy,None,cv2.INTER_LINEAR)).mean(2)
    return (sample(g['trust'].astype('B'),xy)>0)&(sample(g['sem'],xy,255)==f['sem'])&((fb*fb).sum(2)<1.5**2)&(delta<18)

def evidence(i,k,native):
    f=current(i,k,native);ids=f['ids']
    direct=reproject(i,k,native,i,f)
    outside=(ids==255)&f['valid']
    # Depth and RGB votes have different roles. Never multiply a repeat beam by its support count.
    hit=outside&np.isfinite(direct)&f['safe']
    extra=np.zeros_like(hit);weak=extra.copy();z=np.where(hit,direct,0.)
    if 0<i<198:
        donors=[i-1,i+1]
        ns=[cv2.erode(reproject(i,k,native,j,f),np.ones((3,3),'B')) for j in donors]
        small,large=np.minimum(*ns),np.maximum(*ns)
        stable=outside&f['trust']&~np.isfinite(direct)
        raw=np.where(f['z']>.1,f['z'],np.inf)
        veto=cv2.erode(np.minimum(raw,direct),np.ones((3,3),'B'))
        nearest=np.where(small<100,small,0.)
        tol=.25+.015*nearest
        extra=stable&(large<100)&(large<nearest+tol)&(veto>=nearest-tol)&((~np.isfinite(raw))|(raw<=nearest+tol))
        z[extra]=small[extra]
        # A tracking vote supplies only a silhouette constraint on visible alpha, never synthetic depth.
        weak=stable&~extra
        for j in donors:weak&=flow_vote(f,current(j,k,native))
        # A rejected or contradictory two-frame depth is not replaced by a weaker vote.
        weak&=(small>=100)
    typ=np.where(hit,1,np.where(extra,2,np.where(weak,3,0))).astype('B')
    conf=(f['contour']*np.take(np.array([0.,1.,.5,.12],'f'),typ)).astype('f')
    assert np.all((conf>0)==(typ>0)) and not np.any((typ>0)&(ids!=255))
    assert z.max()<100 and np.all((z>0)==((typ==1)|(typ==2))) and np.isfinite(z).all()
    return dict(typ=typ,weight=conf,z=z,ids=ids,valid=f['valid'])

def part(job):
    l,r,k,native=job;files={}
    for i in range(l,r):
        space();f=filename(i,k,native)
        v=evidence(i,k,native)
        cnt=np.bincount(v['typ'].ravel(),minlength=4)
        dest=ROOT/f
        np.savez_compressed(dest,**v)
        files[f]=dict(sha=sha(dest),direct=int(cnt[1]),transfer=int(cnt[2]),visible=int(cnt[3]),
                      unknown=int(((v['ids']==255)&v['valid']).sum()))
    return files

def main():
    space();ROOT.mkdir(exist_ok=True)
    files={};start=time.time()
    jobs=[(i,min(i+25,199),k,n) for i in range(0,199,25) for k,n in [(0,False),(1,False),(2,False),(0,True)]]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for r in pool.map(part,jobs):
            files.update(r);print(len(files),round(time.time()-start,1),flush=True)
    assert len(files)==796
    pins={str(q.relative_to(N)):sha(q) for q in (N/'runtime/views.json',N/'masks/manifest.json',N/'masks/fields/index.json',
            N/'cover/manifest.json',N/'rolling/rolling.json')}
    blob(ROOT/'manifest.json',dict(source=sha(H/'witness.py'),projection=sha(G/'cover_beams.py'),files=files,inputs=pins))
if __name__=='__main__':main()
