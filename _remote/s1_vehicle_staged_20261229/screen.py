"""Frozen 5K matched 480/960 RGB screen gradients. No optimizer, no topology operations."""
import os,sys,json,time
from pathlib import Path
import torch
import numpy as np
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent/'s1_h35_20261227/scale_z/views'))
import capture as c
from capture import z,sha,save,read
J=z.W/B.name
def iteration(b,cam,hi,shift):
    import dual
    from pair_losses import photo
    target=dual.get_rgb(cam.raw,cam.camera_name) if hi else cam.original_image
    valid=None
    if not cam.legacy_front:
        valid=cam.valid_pixels.cuda()
        if hi:valid=dual.up(valid)*dual.optical(cam.camera_name)
    v=dual.hi_camera(cam) if hi else cam
    p=b.render(v,training=False,aux=False,time_shift=shift)
    screen=p['viewspace_points'];image=p['render'];gt=target.to(image)
    assert gt.shape==image.shape
    obj=photo(image,gt) if valid is None else photo(image*valid,gt*valid)
    grad,=torch.autograd.grad(obj,screen)
    assert torch.isfinite(obj) and torch.isfinite(grad).all()
    s=len(b.static.get_xyz)
    return torch.linalg.vector_norm(grad.detach()[s:,:2],dim=-1),p['visibility_filter'][s:].detach(),float(obj.detach())
def probe(b,actors,events):
    dyn=b.dynamic;t=dyn._actor_id
    frozen=dyn.abc_confidence>=b.args.ablation_densify_confidence
    sigma=dyn.get_scaling.detach().amax(1)/b.scale
    threshold=b.args.densify_grad_threshold*.5
    assert abs(threshold-.000085)<1.e-10
    hits=torch.zeros((2,len(t)),device='cuda')
    counts=torch.zeros_like(hits)
    costs=[]
    for n,v in enumerate(events):
        assert v['raw']%5!=4 and v['step']==4101+n
        cam=b.scene.get(v['raw'],v['camera_name'])
        vals=[]
        for j in range(2):
            g,active,loss=iteration(b,cam,j,v['time_shift'])
            assert active.shape==g.shape==t.shape
            hits[j].add_(g*active)
            counts[j].add_(active.float())
            vals.append(loss)
        costs.append(vals)
        if (n+1)%10==0:print('VJP',n+1,vals,flush=True)
    score=hits/counts.clamp_min(1)
    common=counts.amin(0)>0
    def group(use):
        cand=(score>=threshold)&use[None,:]
        shared=use&common
        def total(g):return g.sum(1).tolist()
        a,d=cand
        def topk(v,k):return torch.topk(v.masked_fill(~shared,-1),k).indices
        seen=int(shared.sum())
        result=dict(points=int(use.sum()),common=seen,passed=total(cand),
            split5cm=total(cand&(sigma>.05)),lost=int((a&~d).sum()),gained=int((~a&d).sum()),both=int((a&d).sum()))
        if seen:
            x=score[:,shared]
            k=max(1,seen//10)
            u=topk(score[0],k);v=topk(score[1],k)
            result.update(top_k=k,overlap=int(torch.isin(u,v).sum()),mean=x.mean(1).tolist(),p90=torch.quantile(x,.9,dim=1).tolist())
        return result
    desc={}
    for raw in [0,*actors]:
        m=t==raw if raw else t>0
        desc['a'+str(raw-1) if raw else 'all']=dict(unmasked=group(m),confidence=group(m&frozen))
    return dict(actors=desc,loss=np.mean(costs,0).tolist(),threshold=threshold)
@torch.no_grad()
def isolated(b,out):
    from common import ACTORS
    import cv2
    ref=read(B.parent/'s1_vehicle_density_20261228/quality_control.json')['rows']
    positions={'a17':[39,44,49,54],'a3':[69,79,84,94],'a7':[119,154],'a9':[119,154],'a11':[44],'a19':[74]}
    results={}
    grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
            torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    views={(q['raw'],q['camera']):q for q in read(z.VIEWS)}
    for t in ref:
        i,car=t['raw'],t['actor']
        if i not in positions.get(car,[]):continue
        tag=int(car[1:])+1
        name=dict(F='CAM_FRONT',L='CAM_FRONT_LEFT',R='CAM_FRONT_RIGHT')[t['camera']]
        assert i%5==4 and tag in ACTORS
        cam=c.n.hi_camera(b.scene.get_physical(i,name),grid,views[i,name])
        pack=b.independent(cam,tag)
        rgb,a=pack['rgb'],pack['alpha']
        assert torch.isfinite(rgb).all() and torch.isfinite(a).all()
        x0,y0,x1,y1=t['xyxy']
        color=c.n.to8((rgb+.5*(1-a)).permute(1,2,0).cpu().numpy())[y0:y1,x0:x1]
        matte=c.n.to8(a[0].cpu().numpy())[y0:y1,x0:x1]
        img=np.concatenate((color,np.repeat(matte[:,:,None],3,axis=2)),axis=1)
        loc=out/(t['key']+'.png')
        assert cv2.imwrite(str(loc),img[:,:,::-1])
        results[t['key']]=dict(file=str(loc),sha=sha(loc),bytes=loc.stat().st_size,xyxy=t['xyxy'])
    print('ISOLATED',len(results),flush=True)
    return results
def run(tag,attempt):
    assert c.f.boot()==os.environ['EXPECTED_BOOT'] and torch.cuda.is_available()
    assert tag in ('A','P05') and attempt.isalnum()
    root=z.J/'coord/trials/z1/job'
    path=(root if tag=='A' else J/'P05/job')/'formal_SH/complete_005000.pt'
    trace=root/'formal_SH/steps.jsonl'
    events=[json.loads(line) for line in trace.read_text().splitlines()[2100:2200]]
    assert len(events)==100 and len(set(v['camera_name'] for v in events))==3
    digest=sha(path)
    assert digest==read(path.with_suffix('.pt.json'))['sha256']==read(path.parents[1]/'complete.json')['sha256']
    out=J/'screen'/attempt/tag
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    torch.set_num_threads(1)
    with c.e.slot():
        b,actors,guard=c.restore(path,5000,out)
        params=[b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.static._xyz,b.static._opacity,b.bank.residual]
        refs=[v._version for v in params]
        with guard(True,'screen_probe'),torch.enable_grad():
            examples=isolated(b,out)
            metrics=probe(b,actors,events)
            if tag=='P05':
                import tail_actor
                tail_actor.audit(b,tag,out)
        torch.cuda.synchronize()
        assert b.step==5000 and refs==[v._version for v in params] and all(v.grad is None for v in params)
    assert digest==sha(path)
    save(B/f'screen_{tag}.json',dict(**metrics,examples=examples,order=[480,960],windows=[4101,4200],checkpoint=digest,boot=c.f.boot(),
        updates=0,draws_sha=sha(trace),source=sha(__file__),elapsed=time.monotonic()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        inputs={p.name:sha(p) for p in [z.B6/'dual.py',z.B6/'native_rgb.py',z.R/'base_code/pair_losses.py',Path(c.__file__)]},
        contract='100 fixed training draws and shifts at final 5K state. Global composite RGB term .8 L1 + .2 (1-SSIM). Native per-grid means, visibility and valid mask. NDC gradients, per-camera means over visible draws per Gaussian. Confidence frozen at >= .55. No aux losses, stochastic environment jitter, edits or optimizer. Top 10% among common visible rows by gradient; tie handling follows torch.topk.'))
    print(tag,metrics['actors']['a17'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
