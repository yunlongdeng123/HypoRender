"""scene-065 L1 camera-pair audit. Run on the server, CPU only, independent of policy.
Camera poses are at exposure. The LiDAR holdout metric never enters the repair.
"""
from pathlib import Path
import cv2, numpy as np
import hashlib, json, gzip, argparse, itertools

M = Path(__file__).resolve().parent
J = M.parent
W = J.parent
FR = 'front'
SIDE = ('front_left','front_right')
CAM = (FR,SIDE[1],SIDE[0])
PILOT = (60,70,85,95)
H, B = 320,480
cv2.setNumThreads(1)
sha = lambda b: hashlib.sha256(b).hexdigest()
read = lambda p: json.loads(p.read_bytes())
rnd = lambda x: round(float(x),4)
grid = np.indices((H,B),dtype='f')[::-1]

def save(p,data):
    data=json.dumps(data,allow_nan=False,separators=(',',':')).encode()+b'\n'
    if p.exists():
        assert p.read_bytes()==data,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f: f.write(data)

def img(path, digest):
    assert sha(path.read_bytes())==digest,path
    x=cv2.imread(str(path))
    assert x.shape==(H,B,3)
    return x

def bgr(arr):
    return sha(b''.join(cv2.resize(arr[k],(1600,900)).tobytes() for k in CAM))

def exclusions(rectangles):
    # Only boxes were persisted. Exclude their padded regions from static checks.
    # Use unambiguous box interiors as dynamic hypotheses, not owner masks.
    count=np.zeros((H,B),'i')
    labels=count.copy()
    for name,r in rectangles.items():
        if r:
            x,y,u,v=r
            count[y:v,x:u]+=1
            labels[y:v,x:u]=int(name[1:])+1
    labels[count>1]=-1
    near=cv2.dilate((count>0).astype('uint8'),np.ones((9,9),'uint8'))
    labels[(count==0)&(near>0)]=-1
    return labels

def load(run,i,extra=None):
    src=J/'work'/run/'L1'
    base=src/f'raw{i:03}'
    receipt=base/'sensor.json'
    meta=read(receipt)
    row=read(src/'states'/f'{i:03}.json')
    assert row['raw']==i==meta['raw'] and meta['actors']==row['actors']
    assert row['sensor']['receipt']==sha(receipt.read_bytes())
    assert meta['camera_error']<3e-5 and meta['rig_error']<1e-8
    vs=meta['views']
    clean={k:img(base/(k+'.png'),vs[k]['sha256']) for k in CAM}
    shown=clean.copy()
    if 'uniad' in row and 'diffused_front' in row['uniad']:
        f=read(base/'diffusion.json')
        assert f['inputs']==list(range(i-16,i+1)) and f['sha256']==row['uniad']['diffused_front']
        shown[FR]=img(base/'recam.png',f['sha256'])
    if 'uniad' in row:
        assert bgr(shown)==row['uniad']['bgr_sha256'],i
    else:
        assert extra
    if extra:
        shown=clean.copy()
        for k,d in extra.items():
            assert k in CAM and d['raw']==i and d['input_sha256']==vs[k]['sha256']
            shown[k]=img(J/d['path'],d['sha256'])
    for k in CAM:
        v=vs[k]
        assert abs(v['exposure_s']*1e6-meta['timestamp_us']-1000*v['exposure_offset_ms'])<3
        v['T']=np.array(v['T_map_camera'])
        v['K']=np.array(v['K'])
        v['region']=exclusions(v['owner_boxes'])
        v['base']=clean[k]
        v['image']=shown[k]
    return meta,row

def projection(v,p):
    T=v['T']
    q=(p-T[:3,3])@T[:3,:3]@v['K'].T
    return q[:,:2]/np.maximum(q[:,2:],1.e-5),q[:,2]

class Checks:
    def __init__(self):
        cfg=read(W/'S1_front3_vehicle_box_only_20261210/config_C.json')
        self.bank={(v['raw'],v['camera'][4:].lower()):v for v in read(Path(cfg['front3_views']))}
        self.frames=json.loads(gzip.decompress((W/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz').read_bytes()))['frames']
        self.tid=read(W/'scene065_edit_20261213/metric/candidates.json')['aliases']['a17']
    def rig(self,i,vs):
        poses=[]
        for k in CAM:
            v=self.bank[i,k]
            assert abs(v['timestamp_s']-vs[k]['exposure_s'])<1.e-6
            K=np.array(v['K'])
            K[:2,2]-=.5
            assert np.max(abs(K-vs[k]['K']))<1.e-6
            T=np.array(v['T_source_world_from_camera'])
            T[:3,3]+=self.frames[i]['map_offset']
            poses.append(vs[k]['T']@np.linalg.inv(T))
        err=np.max(np.abs(np.stack(poses)-poses[0]))
        assert err<1.e-7,err
        return float(err)
    def target(self,i,meta):
        frame=self.frames[i]
        a=next(x for x in frame['boxes'] if x['track_id']==self.tid)
        x,y,yaw=meta['actors']['a17']
        c,s=np.cos(yaw),np.sin(yaw)
        corner=np.array(list(itertools.product((-.5,.5),repeat=3)))*a['dimensions']
        p=corner@np.array([[c,s,0],[-s,c,0],[0,0,1]])+[x,y,a['xyz'][2]+frame['map_offset'][2]]
        stats={}
        for k,v in meta['views'].items():
            uv,z=projection(v,p)
            visible=None
            if np.all(z>0):
                hull=cv2.convexHull(uv.astype('f'))
                area,_=cv2.intersectConvexConvex(hull,np.array([[0,0],[B,0],[B,H],[0,H]],'f'))
                visible=rnd(area/max(.0001,cv2.contourArea(hull)))
            stats[k]=dict(projected_fraction=visible,owner_px=v['owner_px']['a17'],box=v['owner_boxes']['a17'])
        return stats
    def road(self,i):
        # Independent of RGB patch matching, using same-time sparse road samples
        # in original cameras. Reproject into both edited views with exposure poses.
        p=[]
        for k in CAM:
            v=self.bank[i,k]
            with np.load(v['depth'],allow_pickle=False) as src:
                z=src['depth']
            road=(np.load(v['semantic'],allow_pickle=False)==0)&(cv2.imread(v['valid'],0)>0)
            ok=cv2.erode(road.astype('uint8'),np.ones((5,5),'uint8'))>0
            y,x=np.where(ok&(z>2)&(z<60))
            T=np.array(v['T_source_world_from_camera'])
            rays=np.column_stack([x+.5,y+.5,np.ones(len(x))])@np.linalg.inv(v['K']).T
            xyz=(rays*z[y,x,None])@T[:3,:3].T+T[:3,3]
            h=xyz[:,2]-(-20.6-.008*(xyz[:,0]-2295)+.015*(xyz[:,1]-1363))
            p.append(xyz[abs(h)<.30]+self.frames[i]['map_offset'])
        return np.concatenate(p)

def geom(a,b):
    t=np.linalg.solve(b['T'],a['T'])
    return b['K']@t[:3,:3]@np.linalg.inv(a['K']),b['K']@t[:3,3]

def match(a,b,right):
    # tri_audit_vision adapted for 480x320, measured per-exposure K, no 16:9 crop.
    x,y=np.meshgrid(np.arange(3,72,2),np.arange(16,H-3,3))
    x,y=x.ravel(),y.ravel()
    if right:x=B-1-x
    x=x[:,None]+[0,-2,2,0,0]
    y=y[:,None]+[0,0,0,-2,2]
    A,d=geom(a,b)
    inv=np.linspace(0.,1/3.,17)[:,None,None]
    X,Y,Z=[k[0]*x+k[1]*y+k[2]+j*inv for k,j in zip(A,d)]
    sx=np.rint(X/Z).astype('i')
    sy=np.rint(Y/Z).astype('i')
    ok=((Z>0)&(sx>=0)&(sx<B)&(sy>=0)&(sy<H)).all(-1)
    sx=np.clip(sx,0,B-1)
    sy=np.clip(sy,0,H-1)
    label=a['region'][y[:,0],x[:,0]]
    ok&=((a['region'][y,x]==label[:,None]).all(-1)&(label>=0))
    ok&=(b['region'][sy,sx]==label[:,None]).all(-1)
    x0=a['base'][y,x].astype('f')
    x1=b['base'][sy,sx]
    ok&=(np.ptp(x0,axis=1).max(-1)>=6)|(y[:,0]>=192)
    cost=np.abs(x0-x1).mean((-1,-2))
    cost[~ok]=np.inf
    j=cost.argmin(0)
    g=np.flatnonzero(cost.min(0)<=22)
    return (y[g],x[g]),(sy[j[g],g],sx[j[g],g]),label[g]

def smooth(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)

def weight(a,b):
    # Mark only the overlap strip. Finite depth parallax is not uniform.
    A,d=geom(a,b)
    x,y=grid
    best=np.zeros((H,B),'f')
    for inv in (0.,1/14.,1/7.,1/4.,1/3.):
        u,v,w=[r[0]*x+r[1]*y+r[2]+j*inv for r,j in zip(A.astype('f'),d.astype('f'))]
        u/=np.maximum(w,.01)
        v/=np.maximum(w,.01)
        room=np.minimum.reduce([u,B-1-u,v,H-1-v])
        best=np.maximum(best,smooth((room+8.)/12.)*(w>.2))
    return best

def refine(v,peers,protect_all=True):
    # Same-exposure regularization adapted from full_overlap_refine_core.refine.
    # No peer RGB, depth, future frames, or control signal enter this function.
    src,gen=v['base'],v['image']
    if np.array_equal(src,gen):
        return gen.copy(),0
    overlap=np.maximum.reduce([weight(v,k) for k in peers])
    safe=np.ones((H,B),'uint8')
    for name,rect in v['owner_boxes'].items():
        if rect and (protect_all or name=='a17'):
            x,y,u,t=rect
            safe[max(y-4,0):t+4,max(x-4,0):u+4]=0
    if not safe.all():
        overlap*=smooth(cv2.distanceTransform(safe,cv2.DIST_L2,3)/7.)
    blur=lambda f,k:cv2.GaussianBlur(f,(0,0),k)
    a,b=src.astype('f'),gen.astype('f')
    ga,gb=[blur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),1.) for im in (src,gen)]
    def flow(x,y):
        return blur(cv2.calcOpticalFlowFarneback(x,y,None,.5,3,21,4,7,1.5,0),1.7)
    f,g=flow(ga,gb),flow(gb,ga)
    x,y=grid+f.transpose(2,0,1)
    sample=lambda z:cv2.remap(z,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    static=(v['region']==0).astype('f')
    trust=(static>0)&(sample(static)>.99)&(x>=0)&(x<B-1)&(y>=0)&(y<H-1)
    trust=trust*smooth((2.2-np.linalg.norm(f+sample(g),axis=2))/1.85)
    trust*=smooth((9.-np.linalg.norm(f,axis=2))/3.)
    reg=sample(b)
    err=lambda z:blur(np.abs(z-a).mean(2),3.)
    mix=trust*smooth((err(b)-err(reg)-.25)/3.)
    delta=b+mix[...,None]*(reg-b)-a
    coarse=blur(delta,4.)
    fine=delta-blur(delta,1.1)
    clamp=lambda z,k:z/np.sqrt(1.+np.square(z/k).max(2,keepdims=True))
    change=clamp(coarse,5.)+clamp(delta-coarse-fine,8.)+clamp(fine,20.)
    out=np.rint(b+.93*overlap[...,None]*(a+change-b)).clip(0,255).astype('uint8')
    changed=(out!=gen).any(-1)
    assert not changed[:,100:-100].any() and not changed[overlap==0].any() and not changed[safe==0].any()
    return out,int(changed.sum())

def stats(m):
    if not len(m):return dict(n=0)
    return dict(n=len(m),base=rnd(m[:,0].mean()),before=rnd(m[:,1].mean()),after=rnd(m[:,2].mean()),
                before_p95=rnd(np.percentile(m[:,1],95)),after_p95=rnd(np.percentile(m[:,2],95)))

def pair(a,b,right,xyz,swap):
    idx0,idx1,tag=match(a,b,right)
    keys=('base','image','fixed')
    err=np.stack([np.abs(a[k][idx0].astype('f')-b[k][idx1]).mean((1,2)) for k in keys],axis=1)
    swapped=np.abs(a['image'][idx0].astype('f')-swap['image'][idx1]).mean() if len(err) else None
    loc=[]
    good=np.ones(len(xyz),bool)
    for v in (a,b):
        uv,d=projection(v,xyz)
        x,y=uv.T
        ok=(d>2)&(x>=2)&(x<B-2)&(y>=2)&(y<H-2)
        p=np.flatnonzero(ok)
        ok[p]&=v['region'][np.rint(y[p]).astype('i'),np.rint(x[p]).astype('i')]==0
        good&=ok
        loc.append(uv)
    g=np.flatnonzero(good)
    # One sample per 2x2 front cell, without photometric or output filtering.
    if len(g):
        g=g[np.unique((loc[0][g]/2).astype('i'),axis=0,return_index=True)[1]]
        def pixel(v,uv,k):
            return cv2.remap(v[k].astype('f'),uv[g,None].astype('f'),None,cv2.INTER_LINEAR)[:,0]
        road=np.stack([np.abs(pixel(a,loc[0],k)-pixel(b,loc[1],k)).mean(1) for k in keys],axis=1)
    else:road=[]
    return dict(background=stats(err[tag==0]),box_candidates=stats(err[tag>0]),
                vehicle_names=['a'+str(int(n)-1) for n in np.unique(tag[tag>0])],
                road=stats(road),swapped_mae=rnd(swapped) if swapped is not None else None)

def run_one(check,run,i,out,extra=None,protect_all=True):
    meta,row=load(run,i,extra)
    vs=meta['views']
    target=check.target(i,meta)
    rig_error=check.rig(i,vs)
    road=check.road(i)
    changed={}
    for c,v in vs.items():
        peers=SIDE if c==FR else [FR]
        v['fixed'],changed[c]=refine(v,[vs[k] for k in peers],protect_all)
        if changed[c]:
            path=out/f'raw{i:03}'/(c+'.png')
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.exists():
                assert cv2.imwrite(str(path),v['fixed'])
            assert np.array_equal(cv2.imread(str(path)),v['fixed'])
    pairwise={k:pair(vs[FR],vs[k],k==SIDE[1],road,vs[SIDE[1-n]]) for n,k in enumerate(SIDE)}
    hashes={t:bgr({k:v[t] for k,v in vs.items()}) for t in ('image','fixed')}
    if extra:
        save(out/f'raw{i:03}'/'bindings.json',extra)
    return dict(raw=i,source=run,state=row['state'],measured_bgr=hashes['image'],fixed_bgr=hashes['fixed'],
                policy_input=not extra,recam_in_policy=not extra and 'diffused_front' in row['uniad'],
                pose_err=rig_error,exposure_delta_ms={k:rnd(vs[k]['exposure_offset_ms']-vs[FR]['exposure_offset_ms']) for k in SIDE},
                target=target,changed=changed,pairs=pairwise)

def summarize(rows):
    ret=dict(n=len(rows),uses_recam=sum(r["recam_in_policy"] for r in rows),
             trigger_pixels=sum(sum(r['changed'].values()) for r in rows),
             co_visible_a17=sum(any(r['target'][k]['owner_px']>0 for k in SIDE) and r['target'][FR]['owner_px']>0 for r in rows),
             a17_bottom_clip=[r['raw'] for r in rows if r['target'][FR]['box'] and r['target'][FR]['box'][-1]==H])
    ret['metrics']={}
    for name in ('background','road','box_candidates'):
        v=[r['pairs'][k][name] for r in rows for k in SIDE if r['pairs'][k][name]['n']]
        result={'supported':len(v),'total':2*len(rows),'samples':sum(a['n'] for a in v)}
        if v:
            for key in ('base','before','after'):
                result[key]=rnd(sum(a[key]*a['n'] for a in v)/result['samples'])
            result['improved']=sum(a['after']<a['before'] for a in v)
        ret['metrics'][name]=result
    return ret

def clip_inputs():
    r=next(v for v in map(json.loads,(J/'recam/temporal.jsonl').read_text().splitlines()) if v['grid']=='hold121' and len(v['inputs'])==17)
    assert r['inputs']==list(range(44,61))
    assert [t['raw'] for t in r['review_only']]==r['inputs']
    return {i:{FR:dict(raw=i,input_sha256=h,path=f'recam/clip121/review/review{i:03}.png',sha256=s['sha256'])}
            for i,s,h in zip(r['inputs'],r['review_only'],r['input_sha256'])}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['four','clip','policy','custom'])
    p.add_argument('name')
    p.add_argument('--a17-only',action='store_true',help='Earlier ablation without protecting peer vehicle boxes')
    p.add_argument('--manifest',type=Path)
    a=p.parse_args()
    assert a.name.isidentifier()
    ds=M/a.name
    check=Checks()
    if a.stage=='four':
        seq=[('diff115',i,None) for i in PILOT]
    elif a.stage=='clip':
        seq=[('clean115',i,s) for i,s in clip_inputs().items()]
    elif a.stage=='custom':
        seq=[(t['run'],t['raw'],t['replacements']) for t in read(a.manifest)]
    else:
        seq=[(run,i,None) for run in ['clean115','diff115'] for i in range(0,96,5)]
    data=[]
    for r,i,ext in seq:
        row=run_one(check,r,i,ds/r,ext,not a.a17_only)
        data.append(row)
        print(i,*(row['pairs'][k]['background'] for k in SIDE),flush=True)
    summary={r:summarize([v for v in data if v['source']==r]) for r in sorted(set(t[0] for t in seq))}
    if a.stage=='policy':
        summary['diffused_only']=summarize([v for v in data if v['recam_in_policy']])
    report=dict(stage=a.stage,name=a.name,protect_all=not a.a17_only,summary=summary,rows=data,script=sha(Path(__file__).read_bytes()),
                offline=True,policy_replayed=False,units='8-bit RGB MAE, matched sample weighted',
                notes='No pair support is not a pass. Background excludes owner boxes with margin. Box candidates use rectangle interiors, not owner masks. Road geometry uses original LiDAR and is evaluation only.')
    save(ds/'metrics.json',report)
    print(json.dumps(summary,allow_nan=False))

if __name__=='__main__':main()
