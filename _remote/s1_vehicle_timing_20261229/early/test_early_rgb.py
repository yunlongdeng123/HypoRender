"""CPU integration checks on the bound training modules. No training or GPU calls."""
import os,sys,json,hashlib,gc
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import early_rgb as e

assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=e.HERE
OLD=e.H.parent/'s1_h35_20261227'
K=e.H.parent/'s1_vehicle_knn_20261229'
W=Path('/root/autodl-tmp/_wsjob')
sys.path[:0]=[str(OLD/'coord'),str(K),str(K/'future')]
import run_coord as rc
ns=rc.child()
tr=ns['install'](D,D)
import torch, native_rgb, position_lr, staged, dual, checkpoint
torch.set_num_threads(1)
assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
cfg=tr.OmegaConf.load(e.T/'config_C.json')
cfg.densify_until_num_points=2997952
cfg.dynamic_densify_until_num_points=997952
result={}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):
            h.update(x)
    return h.hexdigest()

def reject(fn, err, pattern=''):
    try:fn()
    except err as ex:
        assert pattern in str(ex),str(ex)
        return
    raise AssertionError('expected '+str(err))


def bind(arm, extension=False):
    # In production every process imports the unmodified base module only once.
    # Here restore original unbound class functions between isolated installs.
    tr.ResearchActors.update_learning_rate=original_lr
    tr.native.densify=original_densify
    if hasattr(tr,'_timing_rgb'):del tr._timing_rgb
    tr.main=original_main
    position_lr.install(tr,D)
    if arm in e.STAGED:staged.install(tr,D)
    return e.install(tr,arm,extension=extension)


def entry():
    tested=0
    for arm in ('B0','B2','B5','B6','B7'):
        bind(arm)
        assert {'dual','routing_backward','save'}.difference(tr.main.__code__.co_names)=={'save'}
        for tag in rc.base.OPS:
            sys.argv=rc.base.argv(D,tag)
            reject(tr.main,RuntimeError,'Real CUDA')
            tested+=1
    result['fresh_native_argv_guard']=tested


def extend():
    source=OLD/'scale_z/train_z.py'
    assert sha(source)=='b09d4e5c9f419e8d792966172a7f57d8dc0afdc4abbabb5df4071945ea3792eb'
    tested=0
    for arm in ('B0','B2','B5','B6','B7'):
        bind(arm,True)
        # Resolve the real pinned child in an isolated namespace. Do not start its queue.
        mod=dict(__name__='timing_check',__file__=str(source),early_rgb=e)
        exec(compile(e.adapt_extension(source.read_text(),arm),str(source),'exec'),mod)
        driver=K/'extend/driver.py'
        compile(e.adapt_driver(driver.read_text(),arm),str(driver),'exec')
        for mode in ('low','high'):
            start=mod['START'][mode]
            expected=e.schedule(arm,start+1)[1]
            assert mod['SIZE'][mode]==(expected,expected*2//3)
            for kind in ('smoke','replay','formal'):
                code=mod['compile_main'](mode,kind)
                scope=vars(tr).copy()
                exec(code,scope)
                fn=scope['main']
                assert ('dual' in fn.__code__.co_names)==(expected==960)
                assert set(('after_restore','passive_check','route','densify'))<=set(fn.__code__.co_names)
                cuts=(2000,5000,10000,15000,20000,25000,30000,35000)+((start+100,) if kind=='smoke' else ())
                assert cuts in fn.__code__.co_consts
                if kind=='smoke':
                    assert 'iteration_wall_total' in fn.__code__.co_varnames
                opt=NS(mode=mode,kind=kind,parent=D/'dummy.pt',out=D/'never',until=start+111)
                sys.argv=mod['command'](opt)
                reject(fn,RuntimeError,'Real CUDA')
                opt.until=mod['CAP'][mode]+1
                sys.argv=mod['command'](opt)
                reject(fn,ValueError,'extension ends')
                assert not opt.out.exists()
                tested+=1
    result['extension_native_argv_guards']=tested


def restore():
    bind('B6')
    # Check the archived B0 config/stage compatibility using the actual restore function.
    # Stop exactly at its first GPU move, even on a machine with CUDA configured.
    class BeforeCuda(Exception):pass
    def stop(*a):raise BeforeCuda()
    def bundle(method):
        return NS(method=method,args=cfg,shadow_variant='domain' if method=='SH' else 'legacy',
                  static=NS(restore=stop),dynamic=NS(restore=stop))
    root=W/'s1_vehicle_lr_20261228'
    files=[root/'L05/job/formal_R/complete_002000.pt', root/'L05/job/formal_SH/complete_005000.pt',
           root/'scale_z/10000/run/complete_010000.pt']
    outcomes=[]
    for p in files:
        meta=json.loads(p.with_suffix('.pt.json').read_bytes())
        assert sha(p)==meta['sha256'] and p.stat().st_size==meta['bytes']
        assert meta['status']=='COMPLETE_STATE_SAVED'
        state=checkpoint.load(p,mmap=True)
        assert state['step']==meta['step'] and state['method']==meta['method']
        with patch.object(tr.native,'move_component',stop),patch.object(checkpoint,'load',return_value=state):
            reject(lambda:tr.restore(p,bundle(meta['method']),None,None),BeforeCuda)
            if meta['method']=='R':
                reject(lambda:tr.restore(p,bundle('SH'),None,None),AssertionError)
                reject(lambda:tr.restore(p,bundle('SH'),None,None,True),BeforeCuda)
            else:
                reject(lambda:tr.restore(p,bundle('R'),None,None),AssertionError)
        outcomes.append({k:meta[k] for k in ['method','step','sha256']})
        del state
        gc.collect()
    result['B0_restore_before_first_cuda_move']=outcomes
    # Independently exercise exact-state comparison with a deliberately corrupted tensor.
    a,b=D/'early_rgb.py',D/'test_early_rgb.py'
    def fixture(path):return {'tensor':torch.tensor([1.,1. if path==a else v]),'array':tr.np.arange(5)}
    with patch.object(checkpoint,'load',fixture):
        v=1.
        assert ns['check_restore'](a,b,True)['exact']
        v=2.
        reject(lambda:ns['check_restore'](a,b,True),AssertionError)
    result['corrupt_fixture_rejected']=True


original_lr=tr.ResearchActors.update_learning_rate
original_densify=tr.native.densify
original_main=tr.main

class Camera:
    def __init__(self,c):
        self.camera_name=c
        self.legacy_front=(c=='CAM_FRONT')
        self.raw=0
        self.image_width,self.image_height=480,320
        self.fx,self.fy,self.cx,self.cy=422.,424.,240.,160.
        self.timestamp=.125
        self.grid=torch.zeros(1)
        self.full_proj_transform=torch.eye(4)
        self.original_image=torch.zeros(3,320,480)
    def get_world_directions(self,training):
        assert training and self.timestamp==.125
        # Exercise the real RNG preservation wrapper used around the extra sky pass.
        return torch.rand((3,1,1)).expand(3,self.image_height,self.image_width)


class Render(tr.FullRenderer):
    # Run the real FullRenderer.render, replacing just the unavailable raster/3D state.
    def __init__(self,step):
        self.method=self.arm='R' if step<=2000 else 'SH'
        self.handoff=None
        self.shadow_start=4000
        self.calls=[]
        self.env=lambda x:x
        self.set_step(step)
    def refresh_shadow_receivers(self):pass
    def states(self,cam,delete=None,shadow_override=None,time_shift=None):
        assert time_shift==.01
        return dict(p=torch.zeros((2,3))),dict(p=torch.zeros((3,3)))
    def _pass(self,cam,state):
        w,h=cam.image_width,cam.image_height
        self.calls.append((w,h,len(state['p']),id(state)))
        assert cam.fx==422.*(w/480) and cam.fy==424.*(h/320)
        assert cam.cx==w*.5 and cam.cy==h*.5
        alpha=torch.full((1,1,1),.8).expand(1,h,w)
        return alpha.expand(3,h,w)*.5,None,alpha,alpha,None,torch.ones(len(state['p'])),state['p']


def grids():
    n,high=0,0
    with torch.no_grad():
        for arm in ('B0','B2','B5','B6','B7'):
            g=bind(arm)
            camera=Camera('CAM_FRONT')
            for step in (1,499,500,501,599,600,601,2000,2001,3999,4000,10000,10001,14900,15000):
                b=Render(step)
                saved=torch.get_rng_state()
                camera.get_world_directions(True)
                expected=torch.get_rng_state()
                torch.set_rng_state(saved)
                p,hi=g.paired(b,camera,.01)
                assert torch.equal(expected,torch.get_rng_state())
                assert '_pass' not in vars(b)
                assert b.shadow_enabled==(step>=4000) and b.arm==('R' if step<=2000 else 'SH')
                assert (hi is not None)==(step>=e.FIRST[arm])
                if hi is not None:
                    assert [x[0] for x in b.calls]==[480,960]*3
                    assert [x[2] for x in b.calls]==[5,5,2,2,3,3]
                    assert b.calls[0][3]==b.calls[1][3] and b.calls[2][3]==b.calls[3][3]
                    assert b.calls[4][3]==b.calls[5][3]
                    high+=1
                else:
                    assert [x[0] for x in b.calls]==[480]*3
                    stats={}
                    g.low_stats(b,camera,p,{'gt':camera.original_image},stats)
                    assert stats['rgb_width']==480
                n+=1
            camera.raw=4
            reject(lambda:g.paired(Render(500),camera,.01),AssertionError)
            camera.raw=0
            wrong=Render(500)
            wrong.arm=wrong.method='SH'
            reject(lambda:g.paired(wrong,camera,.01),AssertionError)
    result.update(native_render_with_mock_raster=n,high_observed=high,low_observed=n-high)


@torch.no_grad()
def rgb():
    g=bind('B6')
    tr.np.random.seed(0)
    torch.manual_seed(0)
    native_rgb.cv2.setNumThreads(1)
    out={}
    owner=torch.ones((320,480))
    maps=NS(row=lambda cam:{'owner':owner})
    weights=NS(weights=dict(global_rgb=1.,dynamic_rgb=1.,static_rgb=1.,sky_rgb=1.))
    info=dict(gt=torch.zeros(3,320,480),labels=torch.zeros(1,320,480,dtype=torch.long),
              sky=torch.ones(1,320,480),md=torch.zeros(1,320,480))
    for name in native_rgb.CAMS:
        raw=0
        camera=Camera(name)
        if not camera.legacy_front:
            # Exercise the real train-only side-road mask with a CPU placeholder valid map.
            # Complete camera validity is checked in the native training smoke.
            mask,n=dual.fetch(raw,name)
            camera.valid_pixels=(~mask)[None].float()
        _,hi=g.paired(Render(500),camera,.01)
        sample=native_rgb.get_rgb(raw,name)
        assert sample.shape==(3,640,960) and sample.isfinite().all()
        reject(lambda:native_rgb.get_rgb(4,name),ValueError)
        with patch.object(dual,'optical',native_rgb.get_physical_valid):
            stats={}
            loss,routed,env,bg=g.losses(hi,camera,info,cfg,weights,maps,stats)
            assert all(v.isfinite().item() for v in (loss,routed,env))
            assert tuple(bg.shape)==(1,320,480) and stats['geometry_width']==480
            assert stats['rgb_width']==960 and ('road_added_pixels' in stats)==(not camera.legacy_front)
            out[name]=dict(sha256=hashlib.sha256(sample.numpy().tobytes()).hexdigest(),
                source=stats['rgb_target'],shape=list(sample.shape),mask_low=list(bg.shape),
                finite=True,holdout_rejected=True)
        del sample,hi
    result['real_target_synthetic_render']=out


def gradients():
    # Native autograd merge plus the native train_pair.densify and confidence filter.
    # No native particle creation or pruning is requested in this tiny source audit.
    g=bind('B6')
    n=4
    identity=torch.tensor([4,18,18,4])
    class Stub(tr.ResearchActors):
        get_xyz=property(lambda self:self._xyz)
        def __init__(self):
            self.abc_args=cfg
            self.abc_confidence=torch.tensor([1.,1.,.1,1.])
            self._actor_id=identity
            self._xyz=torch.zeros((n,3))
            self._t=torch.zeros(n,1,requires_grad=True)
            self._t.grad=torch.zeros(n,1)
            self.denom=torch.zeros((n,1))
            self.xyz_gradient_accum=torch.zeros((n,1))
            self.t_gradient_accum=torch.zeros((n,1))
            self.max_radii2D=torch.zeros(n)
        def densify_and_prune(self,*args):
            self.qualified=(self.xyz_gradient_accum/self.denom.clamp_min(1)>=args[0]).flatten()
            self.denom=torch.zeros_like(self.denom)
            self.xyz_gradient_accum=torch.zeros_like(self.xyz_gradient_accum)
    model=Stub()
    static=NS(get_xyz=torch.zeros((1,3)),**{k:torch.ones(1,requires_grad=True)
              for k in ('_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation')})
    env=torch.nn.Linear(1,1,bias=False)
    b=NS(static=static,env=env,arm='R',step=599)
    run=g.wrap(original_densify)
    low=torch.tensor([.000020,.000120,.000010,.000030])
    high=torch.tensor([.000070,-.000060,.000300,.000080])
    for step in (599,600):
        b.step=step
        a,c=(torch.zeros((n+1,3),requires_grad=True) for _ in range(2))
        stats={}
        loss=(a[1:,0]*low+c[1:,0]*high).sum()
        g.backward(loss,a[0].sum()+c[0].sum(),env.weight.sum(),b,dict(viewspace_points=a),
                   dict(viewspace_points=c),stats)
        assert torch.equal(a.grad[1:,0],low+high) and torch.equal(a.grad[0],torch.full((3,),2.))
        view=tr.native.slice_screen(a,1,n+1)
        visible=torch.tensor([True,True,True,False])
        with torch.no_grad():
            changed=run(model,cfg,step,view,visible,torch.ones(n),.91,True)
        assert changed==(step==600)
        assert torch.equal(a.grad[1:,0],low+high) and g.pending is None
    r=stats['dynamic_grid_window']
    assert r['qualified']==r['gained'] and sum(r['gained'])==sum(r['lost'])==1
    assert r['gained'][r['actors'].index('a3')]==1 and r['lost'][r['actors'].index('a17')]==1
    assert r['denominator']==r['observed_hr_denominator'] and sum(r['denominator'])==4
    assert not r['partial_after_restore'] and sum(r['opposed'])==2
    assert model.qualified.tolist()==[True,False,False,False] and g.windows is None
    model.denom[0]=1
    assert e.Window(model,501,500).prefix_may_contain_hr
    assert not e.Window(model,500,500).prefix_may_contain_hr
    result['synthetic_pair_gradient']=dict(qualified=1,gained=1,lost=1,opposed=2,
                    denominator=4,confidence_rejected=1,invisible=1,merge_exact=True)


if __name__=='__main__':
    entry()
    extend()
    print('guards',result)
    grids()
    print('grid checks',result['native_render_with_mock_raster'])
    gradients()
    print('gradient checks',result['synthetic_pair_gradient'])
    rgb()
    print('native RGB reads',len(result['real_target_synthetic_render']))
    restore()
    print('restore',len(result['B0_restore_before_first_cuda_move']))
    assert not torch.cuda.is_initialized()
    result.update(cpu_only=True,optimizer_updates=0,
                  source={p.name:sha(p) for p in (D/'early_rgb.py',D/'test_early_rgb.py')},
                  pending=['Actual CUDA rendering and training.','Full GPU state restore and cold evaluation.'])
    (D/'cpu.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('PASS',sha(D/'cpu.json'))
