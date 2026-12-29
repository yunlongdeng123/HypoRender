"""Isolated RGB schedule for scene-065. Install once per fresh/replayed training child.

The native R -> SH transition, geometry graph, physical projection, optimizer and
sampling order stay under control of the original trainer. No evaluation hooks.
"""
import ast
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
H = HERE.parents[1]/'s1_d_hires_20261227'
T = Path('/root/autodl-tmp/_wsjob/s1_h35_20261227/coord/D/runtime')
TRAIN = T/'code/train.py'
FIRST = {'B0':10001, 'B1':10001, 'B2':10001, 'B1+B2':10001, 'B5':500, 'B6':500, 'B7':1}
STAGED = {'B2','B1+B2','B6','B7'}
PINS = {
    TRAIN: '2e383fc1607911374c7ebd74f38a81adc0e88fe9b408b42c64ba7b2bdca9b4a7',
    T/'code/rendering.py': 'ef666039431cf1a238acad2e4d85e92e5efb21e754386c668df70947a3728468',
    T/'base_code/train_pair.py':'013ddd85226612776784aab41d8f4ade845a44598ac786d0b6ddeed1b8ba8326',
    T/'base_code/confidence.py':'7abf13e934c39325e5feda5362b0cd9c977b1bf5870765e9fbcf14f12cf6d761',
    T/'engine/scene/gaussian_model.py':'2ed13aaf4879b5520901321fa81ac7b238eef7b6acd3793b9c283996abeb47f6',
    H/'dual.py': 'bcb3f9b4daee3ac40be71caa525bdc859aa4949bfbabbd892803c76b6addaa17',
    H/'native_rgb.py':'92c51c9e72e160deb00a0c8856564bab93f29749f7043b877cf3841c06f58110',
    H/'extend.py':'bdae0fd6663b379c03d776564e013fd810825681994bfcc4ed0585507142b953',
    HERE.parent/'design.json':'51c050f9278d84be4f984360fdcc91906c824986d12bbb22e1571747f0aa64b9',
}


def check_pins():
    if not __debug__:
        raise RuntimeError('Requires Python assertions')
    for path,digest in PINS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, path
    plan=json.loads((HERE.parent/'design.json').read_bytes())
    assert FIRST=={k:v['first_960'] for k,v in plan['arms'].items()}
    assert STAGED=={k for k,v in plan['arms'].items() if v['staged']}


def once(text, left, right):
    assert text.count(left)==1, left
    return text.replace(left,right)


def schedule(arm, step):
    if step < 1:
        raise ValueError(step)
    return ('R' if step<=2000 else 'SH'), (960 if step>=FIRST[arm] else 480)


def compile_fresh():
    # Keep the existing launcher, CUDA guard, regularizers, milestones, and parent checks.
    text=TRAIN.read_text()
    text=once(text,"p=render_pair(cam,static,dynamic,args,env,time_shift=shift,training=True) if cli.method=='C20' else b.render(cam,time_shift=shift,training=True)",
              "p,hi=dual.paired(b,cam,shift)")
    text=once(text,";routed,env_loss,bg=confidence_routed_rgb(p,info,args,confidence,cam)\n"
                   "            if not historical_front(cam):routed=add_road_gradient(p,cam,routed,stats)",
              """
            if hi is None:
                routed,env_loss,bg=confidence_routed_rgb(p,info,args,confidence,cam)
                if not historical_front(cam):routed=add_road_gradient(p,cam,routed,stats)
                dual.low_stats(b,cam,p,info,stats)
            else:
                rgb,routed,env_loss,bg=dual.losses(hi,cam,info,args,result,confidence,stats)
                loss=non_rgb+rgb""")
    text=once(text,"                routing_backward(loss,non_rgb+routed,env_loss,b,p)",
              """                if hi is None:
                    routing_backward(loss,non_rgb+routed,env_loss,b,p)
                else:
                    dual.backward(loss,non_rgb+routed,env_loss,b,p,hi,stats)
                del hi""")
    fn,=[node for node in ast.parse(text).body if isinstance(node,ast.FunctionDef) and node.name=='main']
    return compile(ast.Module(body=[fn],type_ignores=[]),str(TRAIN),'exec')


def adapt_extension(src, arm):
    """Apply to a path-bound train_z.py source string, before compiling that child.

    'low' / 'high' remain historical stage IDs (5K..10K, 10K+).
    Parent cadence and recovery keys must not change with the chosen RGB schedule.
    """
    check_pins()
    if arm not in FIRST:
        raise ValueError(arm)
    src=once(src, '    exec(compile_main(opt.mode,opt.kind),vars(tr))',
             "    early_rgb.install(tr,"+repr(arm)+",extension=True)\n"
             "    exec(compile_main(opt.mode,opt.kind),vars(tr))")
    if FIRST[arm]<=500:
        src=once(src, "SIZE = {'low': (480,320), 'high': (960,640)}",
                 "SIZE = {'low': (960,640), 'high': (960,640)}")
        src=once(src, "path = (Q if mode=='low' else S)/'extend.py'", "path = S/'extend.py'")
        src=once(src,"    edit('and cli.until>15000',",
                 "    if mode=='low':edit('10100]','5100]')\n    edit('and cli.until>15000',")
        assert src.count("if opt.mode=='high':")==3
        src=src.replace("if opt.mode=='high':", "if SIZE[opt.mode][0]==960:")
        src=once(src,"assert ('dual' in code.co_names)==(mode=='high')",
                 "assert ('dual' in code.co_names)==(SIZE[mode][0]==960)")
    return src


def adapt_driver(src, arm):
    if arm not in FIRST:
        raise ValueError(arm)
    if FIRST[arm]<=500:
        src=once(src,"orig['rgb']==([480,320] if mode=='low' else [960,640])",
                 "orig['rgb']==[960,640]")
        # Estimate SSD overlap with the same guard used for other 960 segments.
        src=once(src,"need=reserve(mode,kind)","need=reserve('high',kind)")
        src=once(src,"free()<reserve(mode,'replay')","free()<reserve('high','replay')")
        src=once(src,"free()>=reserve(mode,'replay')","free()>=reserve('high','replay')")
    return src


class Grid:
    def __init__(self,arm,original):
        self.arm=arm
        self.first=FIRST[arm]
        self.base=original
        self.pending=None
        self.windows=None
        # Same paired call and loss adjoints as the pinned SH high-resolution run.
        # Permit R only during the native R interval. Never set b.arm or b.step.
        text=(H/'dual.py').read_text()
        text=once(text,"assert b.arm=='SH' and b.handoff is None and cam.raw%5!=4",
                  "assert b.arm==('R' if b.step<=2000 else 'SH') and b.handoff is None and cam.raw%5!=4")
        text=once(text,"        low.grad[ns:]+=high.grad[ns:]",
                  "        observe(b,low.grad[ns:],high.grad[ns:],stats)\n"
                  "        low.grad[ns:]+=high.grad[ns:]")
        fns=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name in ('paired','backward')]
        assert len(fns)==2
        space=dict(vars(original),observe=self.observe)
        exec(compile(ast.Module(body=fns,type_ignores=[]),str(H/'dual.py'),'exec'),space)
        self._paired=space['paired']
        self.backward=space['backward']

    def paired(self,b,cam,shift):
        phase,width=schedule(self.arm,b.step)
        assert b.arm==b.method==phase and b.handoff is None
        assert b.shadow_enabled==(phase=='SH' and b.step>=b.shadow_start)
        assert 0<=cam.raw<199 and cam.raw%5!=4 and self.pending is None
        assert cam.camera_name in ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
        assert (cam.image_width,cam.image_height)==(480,320)
        if width==480:
            lo,hi=b.render(cam,time_shift=shift,training=True),None
        else:
            lo,hi=self._paired(b,cam,shift)
            assert tuple(hi['render'].shape)==(3,640,960)
            assert tuple(hi['render_s'].shape)==tuple(hi['render_d'].shape)==(3,640,960)
        assert tuple(lo['render'].shape)==(3,320,480)
        assert tuple(lo['depth'].shape[-2:])==(320,480)
        return lo,hi

    def low_stats(self,b,cam,lo,info,stats):
        assert b.step<self.first and tuple(info['gt'].shape)==tuple(lo['render'].shape)==(3,320,480)
        stats.update(rgb_width=480,rgb_height=320,rgb_first_960=self.first,rgb_phase=b.arm,
                     geometry_width=480,geometry_height=320,grid_arm=self.arm,
                     rgb_target='legacy_front' if self.base.historical_front(cam) else 'rectified_side')

    def losses(self,hi,cam,info,args,result,maps,stats):
        assert tuple(info['gt'].shape)==(3,320,480)
        # The original get_rgb verifies cache SHA per frame and asserts decoded target dims.
        losses=self.base.losses(hi,cam,info,args,result,maps,stats)
        assert (stats['rgb_width'],stats['rgb_height'])==(960,640)
        stats.update(rgb_first_960=self.first,geometry_width=480,geometry_height=320,grid_arm=self.arm,
                     rgb_target='legacy_front' if self.base.historical_front(cam) else 'rectified_side')
        return losses

    def observe(self,b,lo,hi,stats):
        stats['rgb_phase']=b.arm
        if b.step<15000:
            assert self.pending is None
            # The in-place NDC sum follows immediately. Preserve just the two XY axes.
            self.pending=(b.step,lo[:,:2].detach().clone(),hi[:,:2].detach(),stats)

    def wrap(self,native):
        def measured(model,args,step,screen,visible,radii,extent,dynamic=False):
            def run():
                return native(model,args,step,screen,visible,radii,extent,dynamic)
            if not dynamic or step<self.first or step>=15000:
                return run()
            current,lo,hi,stats=self.pending
            self.pending=None
            assert current==step
            cap=997952
            if self.arm in STAGED:
                eighths=4 if step<5001 else 6 if step<10001 else 7 if step<12501 else 8
                cap=672078+(997952-672078)*eighths//8
            stats['dynamic_collecting']=len(model.get_xyz)<cap
            if not stats['dynamic_collecting']:
                assert self.windows is None
                return run()
            # Read-only attribution. A resumed partial window retains its native prefix.
            # No mounted trajectory, optimizer or checkpoint tensors are edited here.
            import torch
            if self.windows is None:
                self.windows=Window(model,step,self.first)
            win=self.windows
            ev=step>args.densify_from_iter and step%args.densification_interval==0
            with torch.no_grad():
                win.add(model,screen,visible,lo,hi)
                if ev:
                    before=(model.xyz_gradient_accum,model.denom,model._actor_id)
            changed=run()
            assert bool(changed)==ev
            if changed:
                with torch.no_grad():
                    stats['dynamic_grid_window']=win.summary(*before,args)
                self.windows=None
            return changed
        measured._staged=getattr(native,'_staged',False)
        return measured


class Window:
    """Count NDC gradient evidence by vehicle in one actually open HR window."""
    def __init__(self,model,step,first):
        import torch
        self.start=step
        self.prefix_may_contain_hr=(step>first and bool(model.denom.count_nonzero().item()))
        self.no_hr=model.xyz_gradient_accum.detach().flatten().clone()
        self.count=torch.zeros_like(self.no_hr)
        self.norms=torch.zeros((4,len(self.count)),device=self.count.device,dtype=self.count.dtype)

    def add(self,model,screen,visible,lo,hi):
        import torch
        args=model.abc_args
        mask=visible if not args.ablation_spatial else visible & (model.abc_confidence>=args.ablation_densify_confidence)
        assert mask.shape==self.count.shape and lo.shape==hi.shape==(len(mask),2)
        both=screen.grad[:,:2]
        # Native xyz_gradient_accum is the sum of per-observation XY norms.
        norms=torch.stack([torch.norm(x,dim=-1) for x in (lo,hi,both)])
        self.no_hr[mask]+=norms[0,mask]
        self.count.add_(mask)
        self.norms[:3].add_(norms*mask)
        self.norms[3].add_(((lo*hi).sum(-1)<0)&mask)

    def summary(self,acc,den,ids,args):
        import torch
        import numpy as np
        denom=den.detach().flatten()
        threshold=args.densify_grad_threshold*.5
        measured=acc.detach().flatten()/denom.clamp_min(1)>=threshold
        minus=self.no_hr/denom.clamp_min(1)>=threshold
        assert (denom>=self.count).all()
        actor=ids.detach().flatten().cpu().numpy()
        keys=list(map(int,args.dynamic_actor_ids))
        def grouped(vals,integer=True):
            a=vals.detach().cpu().numpy()
            z=np.bincount(actor,weights=a,minlength=max(keys)+1)[keys]
            return z.astype('int64').tolist() if integer else z.tolist()
        return dict(actors=['a'+str(i-1) for i in keys],hr_observed_from=self.start,
            partial_after_restore=self.prefix_may_contain_hr,denominator=grouped(denom),
            observed_hr_denominator=grouped(self.count),qualified=grouped(measured),
            gained=grouped(measured & ~minus),lost=grouped(~measured & minus),
            lo_norm=grouped(self.norms[0],False),hi_norm=grouped(self.norms[1],False),
            sum_norm=grouped(self.norms[2],False),opposed=grouped(self.norms[3]))


def install(tr, arm, *, extension=False):
    """After position_lr and optional staged.install, before main(). No evaluation paths."""
    check_pins()
    assert Path(tr.__file__).resolve()==TRAIN and tr.ROOT==T and not hasattr(tr,'_timing_rgb')
    assert getattr(tr.ResearchActors.update_learning_rate,'_hooked',False)
    assert bool(getattr(tr.native.densify,'_staged',False))==(arm in STAGED)
    import dual,native_rgb
    assert Path(dual.__file__)==H/'dual.py' and Path(native_rgb.__file__)==H/'native_rgb.py'
    assert dual.get_rgb is native_rgb.get_rgb
    grid=Grid(arm,dual)
    if not extension:
        assert tr.main.__code__.co_filename==str(TRAIN)
        exec(compile_fresh(),vars(tr))
    tr._timing_rgb=tr.dual=grid
    tr.native.densify=grid.wrap(tr.native.densify)
    return grid
