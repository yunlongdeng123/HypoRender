"""Exercise the deployed densification code on seven CPU-only synthetic rows.
No checkpoint is read, no rendering and no optimizer updates. Invoke under drivingeditor.
"""
import sys,os,inspect,io,json,hashlib,re
from pathlib import Path
from types import SimpleNamespace
from contextlib import ExitStack,redirect_stdout,contextmanager
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
J=W/P.parents[1].name
D=W/'s1_surface_20261226/D'
B=J/'coord/D/build.json'
R=B.parent/'runtime'
sys.path[:0]=[str(R/d) for d in ('code','base_code','engine')]
import torch,numpy as np
from omegaconf import OmegaConf
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import train_pair as native
import models
from scene.gaussian_model import GaussianModel
from scene.hybrid_sgcm_helpers import enable_lineage,validate_lineage
from scene.paper_sgcm import create_sgcm_controller
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=OmegaConf.load(R/'config_C.json')
assert __debug__ and not torch.cuda.is_initialized()
assert Path(inspect.getfile(GaussianModel))==R/'engine/scene/gaussian_model.py'
assert Path(inspect.getfile(native.densify))==R/'base_code/train_pair.py'
assert cfg.resolution_scales==[4] and cfg.prune_big_point==1 and cfg.contract
assert cfg.densify_until_num_points==3000000 and cfg.dynamic_densify_until_num_points==1000000
assert 'args.densify_until_num_points=3000000-2048;args.dynamic_densify_until_num_points=1000000-2048' in (R/'code/train.py').read_text()
cfg.densify_until_num_points-=2048
cfg.dynamic_densify_until_num_points-=2048
LIMIT=cfg.size_threshold//cfg.resolution_scales[0]
assert LIMIT==5 and cfg.densification_interval==100
def fingerprint():
    keys=('engine/scene/gaussian_model.py','engine/scene/hybrid_sgcm_helpers.py','engine/scene/paper_sgcm.py',
        'base_code/train_pair.py','code/models.py','base_code/ablation_models.py','base_code/editable_models.py',
        'base_code/confidence.py','code/train.py','config_C.json')
    pins=read(B)['files']
    current={k:sha(R/k) for k in keys}
    assert all(v==pins[k] for k,v in current.items())
    # Modules with camera changes retain byte-equivalent densification methods.
    import ast
    known={}
    for rel in keys:
        if rel.endswith('.json'):continue
        def methods(path):
            nodes=ast.walk(ast.parse(path.read_text()))
            return [ast.dump(f) for f in nodes if isinstance(f,ast.FunctionDef) and f.name in
                ('densify','densify_and_prune','densify_and_clone','densify_and_split','densification_postfix',
                 'cat_tensors_to_optimizer','prune_points','_prune_optimizer','add_densification_stats')]
        before=methods(D/'runtime'/rel)
        assert methods(R/rel)==before
        if before:known[rel]=len(before)
    return dict(runtime=str(R),build=sha(B),modules=current,equal_methods_vs_D05=known)
@contextmanager
def cpu_only():
    # Patch allocation devices in memory, not method bodies. The sole CUDA
    # housekeeping call, empty_cache, has no CPU analogue.
    def redirect(fn):
        def wrapped(*a,**kw):
            if str(kw.get('device','')).startswith('cuda'):kw['device']='cpu'
            return fn(*a,**kw)
        return wrapped
    with ExitStack() as stack:
        for name in ('zeros','ones','full','arange'):
            stack.enter_context(patch.object(torch,name,redirect(getattr(torch,name))))
        stack.enter_context(patch.object(torch.cuda,'empty_cache',lambda:None))
        yield
class EmptyScene:
    def reject_static(self,xyz,*a):return np.zeros(len(xyz),bool)
class KnownVisible:
    def sample(self,model,x,*a):
        # All births observed with confidence 1. Isolate size and opacity decisions.
        return torch.ones(len(x)),torch.ones(len(x),dtype=torch.bool),None,None
def build(dynamic):
    cls=models.ResearchActors if dynamic else models.RoadStatic
    model=cls(cfg,EmptyScene())
    N=7
    def par(x):return torch.nn.Parameter(x.float().contiguous())
    xyz=torch.zeros(N,3)
    xyz[:,2]=torch.tensor([.30,.15,.4,.4,.4,.4,.4])
    model._xyz=par(xyz)
    model._features_dc=par(torch.zeros(N,1,3))
    model._features_rest=par(torch.zeros(N,15,3))
    model._opacity=par(torch.logit(torch.tensor([.9,.9,.9,.001,.9,.9,.9])[:,None]))
    model._scaling=par(torch.tensor([.006,.003,.16,.008,.005,.004,.03])[:,None].repeat(1,3).log())
    model._rotation=par(torch.tensor([[1.,0,0,0]]).repeat(N,1))
    model._t=par(torch.zeros(N,1))
    model._scaling_t=par(torch.zeros(N,1))
    model._velocity=par(torch.zeros(N,3))
    model.spatial_lr_scale=1.
    if dynamic:model._actor_id=torch.full((N,),12,dtype=torch.long)
    model.max_radii2D=torch.zeros(N)
    model.training_setup(cfg)
    enable_lineage(model)
    model.initialize_local_state(cfg)
    model.abc_confidence.fill_(1.)
    model.abc_camera=SimpleNamespace()
    model.abc_evidence=KnownVisible()
    # Provide zeroed Adam moments for native opacity-reset and append paths.
    for g in model.optimizer.param_groups:
        p=g['params'][0]
        model.optimizer.state[p]=dict(step=torch.tensor(0.),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
    assert not model.t_grad and model.no_time_split and model.surgery is None
    assert model.densify_and_clone.__func__ is GaussianModel.densify_and_clone
    return model

@contextmanager
def monitor(events):
    post=GaussianModel.densification_postfix.__code__
    run=GaussianModel.densify_and_prune.__code__
    split=GaussianModel.densify_and_split.__code__
    clone=GaussianModel.densify_and_clone.__code__
    lines,start=inspect.getsourcelines(GaussianModel.densify_and_prune)
    final,=[start+i for i,s in enumerate(lines) if 'self.prune_points(prune_mask)' in s]
    def track(frame,event,arg):
        code=frame.f_code
        if code not in (post,run,clone,split):return None
        loc=frame.f_locals
        def record(stage,**more):
            m=loc['self']
            events.append(dict(stage=stage,line=frame.f_lineno,uid=m.research_uid.tolist(),
                          radii=m.max_radii2D.tolist(),**more))
        if code is run and event=='call':
            record('before',threshold=loc['max_screen_size'])
        elif code is post and event in ('call','return'):
            record('append_in' if event=='call' else 'append_out',added=len(loc['new_xyz']))
        elif code in (clone,split) and event=='return':
            record('after_clone' if code is clone else 'after_split')
        elif code is run and event=='line' and frame.f_lineno==final:
            def u(mask):
                return loc['self'].research_uid[mask].tolist() if mask is not None else None
            record('readout',screen=u(loc.get('big_points_vs')),world=u(loc.get('big_points_ws')),
                   rejected=u(loc['prune_mask']),opacity=u((loc['self'].get_opacity<loc['min_opacity']).flatten()))
        return track
    old=sys.gettrace()
    sys.settrace(track)
    try:yield
    finally:sys.settrace(old)
def trial(step,mode,dynamic=False):
    torch.random.default_generator.manual_seed(65030)
    obj=build(dynamic)
    starting=torch.tensor([12,12,2,1,5,1,4],dtype=torch.float32)
    now=torch.tensor([4,3,1,1,4,1,2],dtype=torch.float32)
    visible=now>0
    def invoke(i,radii,grad):
        obj._t.grad=torch.zeros_like(obj._t)
        screen=SimpleNamespace(grad=torch.zeros(7,3))
        if grad:screen.grad[5:,0]=.002
        return native.densify(obj,cfg,i,screen,visible,radii,1.,dynamic)
    events=[]
    with redirect_stdout(io.StringIO()),monitor(events):
        if mode=='prune_only':
            obj.max_radii2D=starting.clone()
            obj.densify_and_prune(cfg.densify_grad_threshold,cfg.thresh_opa_prune,1.,LIMIT,cfg.densify_grad_t_threshold,prune_only=True)
            taken=True
        else:
            assert not invoke(step-1,starting,False)
            taken=invoke(step,now,mode=='births')
    validate_lineage(obj)
    assert not torch.cuda.is_initialized()
    final=obj.research_uid.tolist()
    if not taken:
        assert not events and step==15000 and final==list(range(7))
    else:
        assert events[0]['stage']=='before' and events[0]['radii']==starting.tolist()
        result=events[-1]
        assert result['stage']=='readout'
        if mode=='prune_only':
            assert result['screen']==[0,1] and result['rejected']==[0,1,2,3]
        else:
            assert [z['added'] for z in events if z['stage']=='append_in']==([1,2] if mode=='births' else [0,0])
            assert all(max(z['radii'])==0 for z in events[2:])
            assert result['opacity']==[3] and set([0,1,4])<=set(final)
            if step>3000:
                assert result['screen']==[] and result['world']==[2] and result['rejected']==[2,3]
            else:
                assert result['screen'] is None and result['world'] is None and result['rejected']==[3]
    return dict(step=step,branch='dynamic' if dynamic else 'static',mode=mode,events=events,final_uid=final,
                mro=[c.__name__ for c in type(obj).__mro__],t_grad=obj.t_grad,no_time_split=obj.no_time_split)
def logs():
    paths=[D/'job/formal_R/run.log',D/'job/formal_SH/run.log',W/'s1_d_scale_20261227/10k/job/10k.log',
           W/'s1_d_hires_20261227/15k/job/15k.log',J/'scale/20000/train.log']
    data=[]
    for p in paths:
        data.extend(json.loads(s) for s in re.findall(r'TOPOLOGY (\{[^\n]+\})',p.read_text()))
    by={branch:[x for x in data if x['branch']==branch] for branch in ('static','dynamic')}
    assert [x['step'] for x in by['static']]==list(range(600,15000,100))
    assert [x['step'] for x in by['dynamic']]==list(range(600,1201,100))
    assert by['dynamic'][-1]['after']==cfg.dynamic_densify_until_num_points==997952
    def summary(items):
        steps=[x['step'] for x in items]
        screen=[i for i in steps if i>cfg.opacity_reset_interval]
        return dict(events=len(items),first=steps[0],last=steps[-1],last_points=items[-1]['after'],
            screen_enabled=len(screen),screen_first_last=screen[::len(screen)-1] if len(screen)>1 else screen)
    return dict(source='Historical D05, D10, H15 and H20 training logs. No world-Z results inferred.',
        hashes={str(p):sha(p) for p in paths},all_events=len(data),by_branch={k:summary(v) for k,v in by.items()},
        D05_static=summary([r for r in by['static'] if r['step']<=5000]))
def main():
    info=fingerprint()
    with torch.no_grad(),cpu_only():
        cases=[trial(step,mode,actor) for step,mode,actor in
            [(600,'empty',False),(3000,'empty',False),(3100,'empty',False),(3100,'births',False),
             (14900,'births',False),(15000,'empty',False),(3100,'births',True),(3100,'prune_only',False)]]
    assert not torch.cuda.is_initialized()
    out=dict(status='PASS',source=sha(__file__),inputs=info,cpu=True,gpu=False,checkpoint_reads=0,optimizer_steps=0,
        synthetic=['UID 0 represents a correct surface. UID 1 is in front of it. Their widths and depths differ by a factor of two, giving the same synthetic projected radius.',
        'UID 2 tests the independent world-size limit, UID 3 low opacity, UID 4 equals 5 px, UID 5 clones, UID 6 splits.',
        'The raw radius inputs are supplied, not rendered. 12 px is retained from the previous step. New births have fixed acceptable confidence and no body veto. CPU tensors, zero Adam moments, no update.',
        'The dynamic 3100 run is a below-cap control. The prune_only case is a diagnostic and is not called by the deployed training loop.'],
        schedule={k:cfg[k] for k in ('densify_from_iter','densification_interval','opacity_reset_interval',
            'densify_until_iter','dynamic_densify_until_iter','densify_until_num_points','dynamic_densify_until_num_points',
            'prune_big_point','size_threshold','big_point_threshold','contract','thresh_opa_prune')},
        resolution_scales=list(cfg.resolution_scales),effective_threshold_px=LIMIT,
        trace=cases,history=logs(),decision='No global screen-pruning training arm yet. Check overlap with supported surfaces first. The existing world-size and opacity filters remain active. SGCM uses current rendered radii and preserves statistics.')
    dest=P/'ordinary.json'
    text=json.dumps(out,allow_nan=False,indent=1)+'\n'
    if dest.exists():assert dest.read_text()==text
    else:
        with dest.open('x') as f:f.write(text)
    print('PASS',sha(dest),out['history']['by_branch'],flush=True)
if __name__=='__main__':main()

