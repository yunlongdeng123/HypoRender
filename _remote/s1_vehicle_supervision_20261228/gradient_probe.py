"""No-update native S3 VJP on fixed training returns. No writes to the training scene."""
from pathlib import Path
import sys,os,time,math
import numpy as np
import torch
import supervision as sv
B=Path(__file__).resolve().parent
B9=B.parent/'s1_h35_20261227'
J=sv.J
sys.path.insert(0,str(B9/'scale_z/views'))
import capture as c
from capture import z,read,sha,save
assert c.__file__==str(B9/'scale_z/views/capture.py') and z.R==sv.R
# Exclude every held-out view. Select by training return support and the pre-existing windows.
PLAN={4:[70,78,85,93],18:[40,45,50,53],8:[118,135,155,178],
      20:[70,80,95,110],12:[40,45,50,55],2:[142,151,167,175]}
SIDE={k:sv.CAM[1 if k in (12,2) else 2] for k in PLAN}
def samples():
    a=sv.load();index=read(B/'precision/summary.json')['files']
    assert len(index)==320
    for actor,raws in PLAN.items():
        for t in raws:
            name=SIDE[actor];x=a[t,name]
            assert t%5!=4
            f=J/'precision'/f'{t:03d}_{name}.npz'
            assert sha(f)==index[f.name]
            with np.load(f,allow_pickle=False) as h:
                assert np.array_equal(x['pix'],h['pix'])
                hi=h['hi']
            mask=x['actor']==actor
            low=x['pix'][mask];hi=hi[mask]
            assert len(low)>0 and len(np.unique(hi))==len(low),(actor,t)
            assert ((hi//960//2)*480+(hi%960//2)==low).all()
            yield t,name,actor,low,hi,x['z'][mask],x['old'][mask]
def cos(x,y):
    a=float(x.norm());b=float(y.norm())
    if a*b==0:return None
    return float((x.flatten()@y.flatten())/(a*b))
def norm(x):
    assert torch.isfinite(x).all()
    return float(x.norm())
@torch.no_grad()
def components(b,cam,ix,p,j,ref,loss_depth):
    """Hold ordering fixed. Replace the unused velocity channels in an extra copy
    with three optical first moments. Preserve Z, alpha and every opacity."""
    from gaussian_renderer import merge_kwargs
    fields=merge_kwargs(*b.states(cam))
    f=fields['features']; z=f[:,-2]
    static=f[:,4]; own=f[:,5+j]
    f[:,0]=z*own
    f[:,1]=z*static
    f[:,2]=z*(1.-static-own)
    _,raw,d,a,_,_,_=b._pass(cam,fields)
    def take(v):return v.reshape(-1)[ix]
    at=take(a);zsum=take(d);target=take(raw[5+j]);background=take(raw[4])
    den=at.clamp_min(1.e-5)
    weights=torch.stack([target,background,at-target-background],1)
    contributions=raw[:3].reshape(3,-1)[:,ix].T
    tol=.15+.025*ref/sv.SCALE
    err=(zsum/den-ref)/sv.SCALE
    part=(contributions-weights*ref[:,None])/den[:,None]/sv.SCALE
    mask=(err>tol)&(at>=.5)
    peak=float((part.sum(1)-err).abs().max())
    base=float((take(p['depth'])-zsum).abs().max()/sv.SCALE)
    delta=float((take(p['alpha'])-at).abs().max())
    assert peak<.005 and base<.01 and delta<.0005,(peak,base,delta)
    def agg(keep):
        return dict(n=int(keep.sum()),sum_weights=weights[keep].sum(0).tolist(),
          sum_signed_err_m=part[keep].sum(0).tolist(),sum_positive_m=part[keep].clamp_min(0).sum(0).tolist(),
          blend_extra_m=float(((take(loss_depth)-zsum/den)/sv.SCALE)[keep].sum()))
    return dict(columns=['actor','static','other'],all=agg(at>=.5),far=agg(mask),
          sum_error_peak_m=peak,repeat_depth_peak_m=base,repeat_alpha_peak=delta)

def entry(b,actors,grid,views,obs):
    import train as tr
    from utils.paper_losses import sparse_inverse_depth_loss
    raw,name,actor,lo,hi,m,old=obs
    cam=b.scene.get(raw,name)
    assert not cam.legacy_front and not tr.historical_front(cam)
    assert abs(b.scale-sv.SCALE)<1.e-7 and b.args.depth_blend_mode==0
    assert np.all(np.asarray(cam.objects).reshape(-1)[lo]==actor)
    assert torch.allclose(cam.pts_depth.flatten()[lo].cpu(),torch.as_tensor(old*sv.SCALE))
    torch.cuda.reset_peak_memory_stats()
    p=b.render(cam,aux=True,training=True,time_shift=None)
    _,rgb,result,info=tr.base_loss(cam,p,b.args,b.step)
    ident,_=tr.identity_loss(p,info['labels'],actors)
    assert len(actors)==16
    main=rgb+result.weighted['dynamic_opacity']+b.args.lambda_identity*ident
    w=result.weights['depth'];assert abs(w-.1*math.exp(-b.step/8000.))<1.e-9 and b.step>=b.args.editable_identity_ramp_end
    assert torch.isfinite(main) and torch.isfinite(result.total)
    ref=torch.as_tensor(m*sv.SCALE,device='cuda')
    select=b.dynamic._actor_id.reshape(-1)==actor
    idx=actors.index(actor)
    leaves=(b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.static._xyz,b.static._opacity,b.bank.residual)
    assert all(t.requires_grad for t in leaves)
    def on_actor(loss):
        grads=torch.autograd.grad(loss,leaves,allow_unused=True,retain_graph=True)
        a,o,s,bg,bo,pose=[g if g is not None else torch.zeros_like(x) for g,x in zip(grads,leaves)]
        g={'xyz':a[select],'opacity':o[select],'scale':s[select],'pose':pose[:,idx]}
        return g,dict(**{k:norm(v) for k,v in g.items()},static_xyz=norm(bg),static_opacity=norm(bo),
                      other_xyz=norm(a[~select]),other_opacity=norm(o[~select]))
    def compare(v,base):
        return {k:cos(v[k],base[k]) for k in v}
    gv,visual=on_actor(main)
    gr,rgb_norm=on_actor(rgb)
    def blend(depth,a):return 1/(a/depth.clamp_min(1e-5)+(1-a)/900).clamp_min(1e-5)
    def cond(moment,a):return moment/a.clamp_min(1e-5)
    assert torch.equal(info['depth'],blend(cond(p['depth'],p['alpha']),p['alpha']))
    modes={}
    def measure(tag,u,a,pix,area=1,expected=None):
        gt=torch.zeros(u.shape,dtype=u.dtype,device=u.device)
        gt.flatten()[pix]=ref
        assert gt.count_nonzero()==len(ref)
        loss=w*sparse_inverse_depth_loss(u,gt)*area
        g,d=on_actor(loss)
        with torch.no_grad():
            alpha=a.flatten()[pix];gap=(u.flatten()[pix]-ref)/sv.SCALE
            assert torch.isfinite(gap).all()
            ok=gap.abs()<=.15+.025*(ref/sv.SCALE)
            d.update(loss=float(loss),mean_alpha=float(alpha.mean()),covered=int((alpha>=.5).sum()),
                in_depth_band=int((ok&(alpha>=.5)).sum()),median_abs_m=float(gap.abs().median()),
                cos_visual=compare(g,gv),cos_rgb=compare(g,gr))
            if expected is not None:d['cos_full']=compare(g,expected)
            modes[tag]=d
        return g
    cc=components(b,cam,lo,p,idx,ref,info['depth'])
    full=measure('full',info['depth'],p['alpha'],lo)
    dyn=cond(p['dynamic_depth'],p['dynamic_alpha'])
    gd=measure('dynamic',blend(dyn,p['dynamic_alpha']),p['dynamic_alpha'],lo,expected=full)
    def independent(v):
        # Use the very same renderer and feature ABI, retaining raw moments to
        # apply the native clamp and blend before taking derivatives.
        _,d=b.states(v)
        masked=dict(d)
        masked['mask']=d['mask']&(d['features'][:,5+idx]==1)
        _,_,moment,a,_,_,_=b._pass(v,masked)
        return dict(depth=cond(moment,a),alpha=a,moment=moment)
    solo=independent(cam)
    gs=measure('solo',blend(solo['depth'],solo['alpha']),solo['alpha'],lo,expected=full)
    modes['solo']['cos_dynamic']=compare(gs,gd)
    conditional=torch.where(solo['alpha']>1.e-5,solo['depth'],torch.full_like(solo['depth'],900.))
    gc=measure('solo_conditional',conditional,solo['alpha'],lo,expected=full)
    modes['solo_conditional']['cos_solo']=compare(gc,gs)
    assert modes['solo']['static_xyz']==modes['dynamic']['static_xyz']==modes['solo']['other_xyz']==0.
    # Same returns, same model and projection. Native denominator records the 4x dilution explicitly.
    hcam=c.n.hi_camera(cam,grid,views[raw,name])
    high=b.render(hcam,aux=False,training=True,time_shift=None)
    hd=cond(high['depth'],high['alpha'])
    measure('full960',blend(hd,high['alpha']),high['alpha'],hi,expected=full)
    hs=independent(hcam)
    gh=measure('solo960',blend(hs['depth'],hs['alpha']),hs['alpha'],hi,expected=full)
    modes['solo960']['cos_solo']=compare(gh,gs)
    # Only selected scene parameters are leaves. The screen-space scratch
    # retained by the original rasterizer is never passed to the optimizer.
    assert all(t.grad is None for t in leaves)
    return dict(raw=raw,actor='a'+str(actor-1),camera=name,count=len(lo),old_far=int((old>0).sum()),
        actor_rows=int(select.sum()),mixed=cc,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        rgb=rgb_norm,visual=visual,depth=modes,weight=w)
def run(attempt):
    assert torch.cuda.is_available()
    assert attempt.isalnum() and len(attempt)<15
    assert c.f.boot()==os.environ['EXPECTED_BOOT']
    out=J/'probe'/attempt;out.mkdir(exist_ok=False,parents=True)
    started=time.monotonic()
    torch.set_num_threads(1)
    p=J/'S3/job/formal_SH/complete_005000.pt'
    proof=read(J/'S3/job/complete.json')
    assert proof['sha256']==read(J/'score/S3/manifest.json')['checkpoint']==sha(p)
    assert proof['name']=='S3' and proof['training_updates']==5000
    assert proof['gate']==sha(J/'test/job/passed.json')
    draws=list(samples())
    views={(q['raw'],q['camera']):q for q in read(z.VIEWS) if q['raw']%5!=4}
    assert len(views)==480
    with c.e.slot():
        b,actors,guard=c.restore(p,5000,out)
        assert b.bank.enabled_residual and b.step==5000
        grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
            torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
        logs=[]
        params=(b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.static._xyz,b.static._opacity,b.bank.residual)
        before=[v._version for v in params]
        with guard(True,'read_only_vehicle_gradient_probe'),torch.enable_grad():
            start=time.monotonic()
            for obs in draws:
                record=entry(b,actors,grid,views,obs)
                logs.append(record)
                save(out/f'probe_{len(logs):03d}.json',record)
                print('SAMPLE',record['actor'],record['raw'],record['count'],record['depth']['full']['xyz'],flush=True)
                assert before==[v._version for v in params]
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
        assert b.step==5000 and proof['sha256']==sha(p)
        evidence=dict(source=sha(__file__),tag='S3',boot=c.f.boot(),gpu=torch.cuda.get_device_name(),updates=0,
            checkpoint=proof['sha256'],cache=sha(B/'side/manifest.json'),coordinates=sha(B/'precision/summary.json'),
            visual='Weighted native RGB terms, dynamic opacity and identity. RGB-only also recorded. No scheduled edits, SH regularization or body constraints.',
            depth='0.1 * exp(-5000/8000) * native inverse-depth |error| / whole frame area. Only selected actor targets. Compare composed, dynamic, solo with same opacity blend, conditional solo separately. 960 uses identical returns and 4x denominator.',
            sampling='Fixed support from training frames, no temporal shift. Six vehicles x four train views. Pre-Adam gradients on canonical rows, no synthetic step or optimizer. Parameter versions and original checkpoint unchanged.',
            samples=logs,measured_s=elapsed,wall_s=time.monotonic()-started,peak_mib=max(v['peak_mib'] for v in logs))
        save(B/'gradients.json',evidence);save(out/'gradients.json',evidence)
        print('PROBE COMPLETE',len(logs),evidence['wall_s'],sha(B/'gradients.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='cpu':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
        print([(v[2],v[0],len(v[3])) for v in samples()])
        assert not torch.cuda.is_initialized()
    else:run(sys.argv[1])
