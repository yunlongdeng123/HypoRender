"""Paired cold evaluation, native RGB and composited ownership at 960x640.
Caller owns the GPU slot and enters phase(True, ...) and torch.no_grad().
No training or selection uses the frozen diagnostic coordinates.
"""
from pathlib import Path
import hashlib, json, math, runpy, shutil, time
from functools import lru_cache
import cv2
import numpy as np

CAMS = ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
FIXED = 'bae586f8398630d182f39f939ebc86bc1432d1041f874ce3e9ae5a5cb5229dac'
PLAN = '6420e8c5998704185c120fc01af93917548aae53dcd20c865f1b01228d358f50'
FROZEN = '084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
CASES = {'a1':(172,1,196,758),'a17':(58,2,209,524)}
H,W = 640,960
K5 = np.ones((5,5),'B')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def free(root):
    n = min(shutil.disk_usage(q).free for q in ('/',root))
    assert n > 10_000_000_000,n
    return n

def arrays(p,sha):
    assert digest(p)==sha,p
    with np.load(p,allow_pickle=False) as d:
        return dict(d)

def up(a):
    return a.repeat(2,axis=0).repeat(2,axis=1)

@lru_cache(None)
def prefix_policy():
    import child597 as ch
    path=ch.HERE.parent/'s1_visibility_20270101/policy.py'
    assert digest(path)=='a22f4dfc91305bd0c083e863ef764ea5392259f3806fe2335a9e73a3da9aa1bb'
    policy=runpy.run_path(str(path))
    return policy['BINS'],policy['bucket']

def contract():
    import child597 as ch
    root = ch.J
    prefix_policy()
    free(root)
    cv2.setNumThreads(1)
    fixed = root.parent/'s1_visibility_20270101/fixed.json'
    plan = ch.HERE.parent/'s1_robust_20261230/edit_plan.json'
    coords = root.parent/'s1_conflict_20270101/coordinates/manifest.json'
    assert digest(fixed)==FIXED and digest(plan)==PLAN
    cfg=ch.read(fixed)
    m=root/'masks/manifest.json'
    assert digest(m)==cfg['masks']
    pins={r['file']:r['sha256'] for r in ch.read(m)['rows']}
    edits={r['actor']:r for r in ch.read(plan)['requests']}
    jobs=[]
    for name,actor in cfg['actors'].items():
        req=edits[name]
        assert int(name[1:])+1==req['ours_owner']
        jobs.extend((name,v,req) for v in actor['views'] if not v['fit'])
    coord=ch.read(coords)
    coordpins={r['file']:r['sha'] for r in coord['rows']}
    assert coord['code']==digest(ch.HERE.parent/'s1_conflict_20270101/coordinates.py')
    assert len(coordpins)==14 and len(cfg['actors'])==14 and len(jobs)==90
    assert len({(a,v['i'],v['k']) for a,v,_ in jobs})==len(jobs)
    return dict(root=root,base=fixed.parent,pins=pins,jobs=jobs,coord=coords.parent,
                coordpins=coordpins,sources=dict(fixed=FIXED,plan=PLAN,coordinates=digest(coords),
                masks=cfg['masks'],frozen=FROZEN,code=digest(Path(__file__))))

def prepare(ctx,name,v,req):
    from native_rgb import get_physical_rgb,get_physical_valid
    i,k,f=v['i'],v['k'],v['file']
    assert f==f'{i:03}_{k}.npz'
    c=CAMS[k]
    data=arrays(ctx['base']/name/f,v['sha'])
    lab=arrays(ctx['root']/'masks'/f,ctx['pins'][f])['physical']
    valid=get_physical_valid(c).detach().cpu().numpy().reshape(H,W).astype(bool)
    real=get_physical_rgb(i,c).detach().cpu().permute(1,2,0).numpy()
    assert real.shape==(H,W,3) and real.min()>=-1.e-5 and real.max()<=1.00001
    gt=np.rint(real*255).astype('B')
    body=data['body']
    code=req['ours_owner']
    assert body.shape==lab.shape==(320,480) and body.dtype==np.bool_
    assert body.sum()==v['body'] and np.all(lab[body]==code)
    core=cv2.erode(body.astype('B'),K5,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    masks=dict(full=body,rim=body & ~core,core=core,exterior=data['scene'],
               beam_visible=data['beam'],near=data['near'],unknown=data['unknown'])
    masks={n:up(a)&valid for n,a in masks.items()}
    assert masks['full'].any() and not (masks['full']&masks['near']).any()
    shifts={}
    for op in ('left','right'):
        if op+'_old' not in data:continue
        delta=np.array(req['offsets_world_m'][op],dtype='d')
        assert abs(np.linalg.norm(delta)-.75)<1.e-6 and v['edit']
        groups={z:data[op+'_'+z] for z in ('old','arrive','blocked')}
        for ix in groups.values():
            assert ix.ndim==1 and np.issubdtype(ix.dtype,np.integer)
            assert np.all((ix>=0)&(ix<320*480))
        shifts[op]=(delta,groups)
    case=None
    file=name+'_'+f
    if file in ctx['coordpins']:
        r=arrays(ctx['coord']/file,ctx['coordpins'][file])
        with np.load(ctx['root']/'review20/edges20'/('edge_'+f),allow_pickle=False) as q:
            assert str(q['checkpoint'])==FROZEN
            rect=x,y,w,h=tuple(map(int,q['rect']))
        assert (w,h)==(256,176) and 0<=x<=W-w and 0<=y<=H-h
        crop=np.s_[y:y+h,x:x+w]
        gray=np.zeros((H,W),bool)
        gray[r['yn'],r['xn']]=True
        assert gray[crop].sum()==gray.sum()==len(r['yn'])
        outside=(lab==0)|(lab==255)
        ext=up(outside)&valid
        assert not np.any(gray&~ext)
        dist=cv2.distanceTransform(outside.astype('B'),cv2.DIST_L2,5)
        lo=cv2.erode(lab,K5,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        hi=cv2.dilate(lab,K5)
        edge=up((lab==code)&((lo!=code)|(hi!=code)))&valid
        regions=dict(gray=gray,near=ext&(up(dist)<=6),rim=edge,full=up(lab==code)&valid)
        case=(crop,rect,{key:m[crop] for key,m in regions.items()})
        anchor,camera,n,_=CASES[name]
        assert camera==k and (anchor!=i or n==gray.sum())
    assert bool(v['anchor'])==(case is not None)
    return gt,masks,data,shifts,case

def check():
    import torch
    assert not torch.cuda.is_initialized()
    ctx=contract()
    counts={name:[] for name in CASES}
    shifts=0
    for name,v,req in ctx['jobs']:
        _,_,_,ops,case=prepare(ctx,name,v,req)
        shifts+=len(ops)
        if case:counts[name].append(int(case[2]['gray'].sum()))
    assert not torch.cuda.is_initialized() and shifts>0
    assert all(len(r)==7 and sum(r)==CASES[key][3] for key,r in counts.items())
    return dict(views=len(ctx['jobs']),shifts=shifts,gray=counts,sources=ctx['sources'])

def stat(a):
    return dict(n=int(a.size),sum=float(a.sum(dtype='d')))

def average(records):
    keys=sorted({k for r in records for k in r})
    out={}
    for k in keys:
        n=sum(r[k]['n'] for r in records if k in r)
        total=math.fsum(r[k]['sum'] for r in records if k in r)
        out[k]=dict(n=n,sum=total,mean=total/n if n else None)
    return out

def compare(rgb,gt,owner,masks):
    err=cv2.absdiff(rgb,gt).mean(2)
    m={}
    for key,keep in masks.items():
        m[key]=stat(owner[keep])
        m[key+'_mae']=stat(err[keep])
    return m

def before_return(b,cam,j,data):
    # Independent target mass before a conservative depth bin, on the same
    # 21-channel physical raster as training. A 480 cell contributes its four
    # native subpixels equally. No depth claims are made from beam_visible.
    import torch
    BINS,bucket=prefix_policy()
    beam=data['beam']
    idx=bucket(np,data['depth'])
    y,x=np.nonzero(beam&(idx>=0))
    if not len(y):
        return stat(np.empty(0))
    _,d=b.states(cam)
    f=d['features']
    assert f.shape[1]==len(BINS)+2
    z=f[:,-2:-1]/b.scale
    flags=(z<f.new_tensor(BINS)).to(f.dtype)
    assert d['mask'].shape==f[:,5+j].shape
    a=dict(d,mask=d['mask']&(f[:,5+j]>.5),features=torch.cat((flags,f[:,-2:]),1).contiguous())
    prefix=b._pass(cam,a)[1]
    ix,row,col=[torch.as_tensor(v,device=f.device,dtype=torch.long) for v in (idx[y,x],2*y,2*x)]
    values=torch.cat([prefix[ix,row+r,col+c] for r in (0,1) for c in (0,1)])
    assert torch.isfinite(values).all()
    return stat(values.cpu().numpy())

def pressure(ctx,b,name,v):
    """Evaluate the actual low-resolution hinge on the original 20K coordinates.
    Canonical timestamp, with no stochastic training time shift. Count cells once.
    """
    import sys,torch
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'s1_visibility_20270101'))
    import visibility_runtime as old
    i,k=v['i'],v['k']
    assert k in (1,2)
    f=name+'_'+v['file']
    a=arrays(ctx['coord']/f,ctx['coordpins'][f])
    uid=np.unique(480*a['y']+a['x'])
    if not len(uid):return dict(cells=0,eligible=0,active=0,by_type=[0]*5)
    cam=b.scene.get(i,CAMS[k])
    assert (cam.image_height,cam.image_width)==(320,480) and not cam.legacy_front
    lab,kind,idx,w,valid,allow=[m.to('cuda') for m in old.maps(i,k,False)]
    assert torch.equal(lab,torch.as_tensor(cam.objects,device='cuda').reshape_as(lab))
    p=b.render(cam,aux=False)
    _,dynamic=b.states(cam)
    aux=dict(dynamic,features=old.prefix_features(dynamic['features'],b.scale))
    prefix=b._pass(cam,aux)[1]
    front=prefix.gather(0,idx.clamp_min(0)[None])[0]
    mass=torch.where(kind>=3,p['feature'][5:].sum(0),front)
    assert torch.isfinite(mass).all()
    pos=torch.as_tensor(uid,device=mass.device,dtype=torch.long)
    eligible=(w.flatten()[pos]>0)
    above=(old.penalty(mass.flatten()[pos])>old.penalty(allow.flatten()[pos]))&eligible
    bins=np.bincount(kind.flatten()[pos][above].cpu().numpy(),minlength=5)
    return dict(cells=len(uid),eligible=int(eligible.sum()),active=int(above.sum()),by_type=bins.tolist())

def run(tr,cap,b,rows,T,out):
    import torch
    assert __debug__ and not torch.is_grad_enabled() and b.handoff is None and not b.shadow_enabled
    out=Path(out)
    ctx=contract()
    assert out.is_dir() and out.resolve().is_relative_to(ctx['root']) and not (out/'metrics.json').exists()
    start=time.monotonic()
    step=int(b.step)
    tracked=[a for model in (b.static,b.dynamic) for a in
             (model._xyz,model._opacity,model._scaling,model._rotation,model._features_dc)]
    tracked.extend([b.dynamic._actor_id,b.bank.residual])
    versions=[a._version for a in tracked]
    grid=torch.stack(torch.meshgrid(torch.arange(H,device='cuda',dtype=torch.float32),
        torch.arange(W,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
    assert list(tr.ACTORS)==list(b.bank.actor_ids) and abs(np.linalg.norm(T[:3,0])-b.scale)<1.e-8
    rot=T[:3,:3]/b.scale
    np.testing.assert_allclose(rot.T@rot,np.eye(3),rtol=0,atol=1.e-7)
    records={}
    samples={}
    (out/'rgb').mkdir(exist_ok=True)
    cases={name:dict(frames=[]) for name in CASES}
    max_closure=0.
    def render(cam,j,delete=None):
        nonlocal max_closure
        p=b.render(cam,aux=False,delete=delete)
        f=p['feature']
        assert f.shape==(5+len(tr.ACTORS),H,W)
        closure=float((f[4:].sum(0)-p['alpha'][0]).abs().max())
        assert closure<.001 and torch.isfinite(p['render']).all()
        max_closure=max(closure,max_closure)
        own=f[5+j].cpu().numpy()
        rgb=cap.n.to8(cap.e.c.image(p)[0])
        assert rgb.dtype==np.uint8 and rgb.shape==(H,W,3)
        return rgb,own
    for n,(name,v,req) in enumerate(ctx['jobs'],1):
        if n==1 or n%15==0:
            print('measure',n,round(time.monotonic()-start,2),free(out),flush=True)
        gt,masks,data,shifts,case=prepare(ctx,name,v,req)
        i,k=v['i'],v['k']
        c=CAMS[k]
        code=req['ours_owner']
        j=list(tr.ACTORS).index(code)
        cam=cap.n.hi_camera(b.scene.get_physical(i,c),grid,rows[i,c])
        assert not cam.legacy_front and cam.raw==i and cam.camera_name==c
        assert abs(rows[i,c]['model_timestamp']-cam.timestamp)<1.e-7
        rgb,own=render(cam,j)
        # Remote only. Store each physical RGB view once for the original CPU scorer.
        fn=f'{i:03}_{k}.png'
        if fn not in samples:
            dest=out/'rgb'/fn
            assert cv2.imwrite(str(dest),np.ascontiguousarray(rgb[:,:,::-1]))
            samples[fn]=dict(rgb=digest(dest),gt=hashlib.sha256(gt.tobytes()).hexdigest(),
                             pixels=hashlib.sha256(rgb.tobytes()).hexdigest())
        else:
            assert samples[fn]['pixels']==hashlib.sha256(rgb.tobytes()).hexdigest()
        m=compare(rgb,gt,own,masks)
        m['ray']=before_return(b,cam,j,data)
        gone,zero=render(cam,j,delete=code)
        assert not zero.any()
        diff=cv2.absdiff(gone,rgb).mean(2)
        m['delete_mae']=stat(diff[masks['exterior']])
        m['delete_near_mae']=stat(diff[masks['near']])
        m['delete_unknown_mae']=stat(diff[masks['unknown']])
        if case is not None:
            crop,rect,groups=case
            cm=compare(rgb[crop],gt[crop],own[crop],groups)
            cm['gray_majority']=stat(own[crop][groups['gray']]>=.5)
            cm['gray_delete_mae']=stat(diff[crop][groups['gray']])
            cm['gray_deleted_gt_mae']=stat(cv2.absdiff(gone[crop],gt[crop]).mean(2)[groups['gray']])
            d=cases[name]
            d['frames'].append(dict(i=i,k=k,rect=rect,metrics=average([cm]),pressure=pressure(ctx,b,name,v)))
            if i==CASES[name][0]:
                dest=out/(name+'.png')
                panel=np.hstack([gt[crop],rgb[crop]])
                assert cv2.imwrite(str(dest),np.ascontiguousarray(panel[:,:,::-1]))
                assert np.array_equal(panel,cv2.imread(str(dest))[:,:,::-1])
                d.update(image=digest(dest),anchor=i)
        base=b.bank.pose_for(cam)
        assert bool(base[2][j])
        for op,(delta,groups) in shifts.items():
            with b.translated_actor(code,(rot@delta).tolist()):
                pos,q,av=b.bank.pose_for(cam)
                expected=base[0].clone()
                expected[j]+=pos.new_tensor(T[:3,:3]@delta)
                torch.testing.assert_close(pos,expected,rtol=0,atol=5.e-7)
                assert torch.equal(q,base[1]) and torch.equal(av,base[2])
                moved,hit=render(cam,j)
                old_err=cv2.absdiff(moved,gone).mean(2)
                for metric,ix in groups.items():
                    a=stat(hit[::2,::2].ravel()[ix])
                    for key,val in a.items():m.setdefault(metric,dict(n=0,sum=0.))[key]+=val
                a=stat(old_err[::2,::2].ravel()[groups['old']])
                for key,val in a.items():m.setdefault('old_mae',dict(n=0,sum=0.))[key]+=val
            assert all(torch.equal(a,u) for a,u in zip(base,b.bank.pose_for(cam)))
        for field in ('old','arrive','blocked','old_mae'):
            m.setdefault(field,dict(n=0,sum=0.))
        records.setdefault(name,[]).append(dict(i=i,k=k,shifts=len(shifts),metrics=m))
    torch.cuda.synchronize()
    assert step==b.step and [a._version for a in tracked]==versions
    actors={name:dict(views=len(rr),shifts=sum(v['shifts'] for v in rr),
                      metrics=average([v['metrics'] for v in rr])) for name,rr in records.items()}
    for name,d in cases.items():
        d['metrics']=average([r['metrics'] for r in d['frames']])
        assert len(d['frames'])==7 and d['metrics']['gray']['n']==CASES[name][3] and d['image']
    means={};counts={}
    for k in sorted(next(iter(actors.values()))['metrics']):
        vals=[r['metrics'][k]['mean'] for r in actors.values() if r['metrics'][k]['n']]
        means[k]=math.fsum(vals)/len(vals) if vals else None
        counts[k]=len(vals)
    doc=dict(samples=samples,step=step,views=90,updates=0,actors=actors,means=means,counts=counts,cases=cases,
             max_closure=max_closure,sources=ctx['sources'],seconds=time.monotonic()-start)
    blob=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    with (out/'metrics.json').open('xb') as fp:fp.write(blob)
    return doc
