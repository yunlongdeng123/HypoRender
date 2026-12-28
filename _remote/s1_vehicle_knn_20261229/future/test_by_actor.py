"""B3 CPU-only native growth path. In-memory quota and log fixtures."""
import ast, copy, hashlib, io, json, os, sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

assert __debug__
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import torch
from torch import nn
from omegaconf import OmegaConf
import by_actor as b3
import numpy as np

torch.set_num_threads(1)
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import position_lr
assert hashlib.sha256(Path(position_lr.__file__).read_bytes()).hexdigest() == 'b4840c839142bfc2ef234d159f7be6db86790e06682793c6014c00822c68a9a5'
R = Path('/root/autodl-tmp/_wsjob/s1_h35_20261227/coord/D/runtime')

pins = json.loads((R.parent/'build.json').read_bytes())['files']

def extract(path, names, cls=None):
    text = path.read_text()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == pins[str(path.relative_to(R))]
    # Retain native thresholds, normalization, clone/split logic, UID appends and stable cap.
    text = text.replace('device="cuda"', 'device="cpu"').replace("device='cuda'", "device='cpu'")
    text = text.replace('torch.cuda.empty_cache()', 'pass')
    tree = ast.parse(text)
    node = next(k for k in tree.body if isinstance(k,ast.ClassDef) and k.name==cls) if cls else tree
    node.body = [n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in names.split()]
    assert len(node.body) == len(names.split())
    if cls:
        node.bases = []
        tree.body = [node]
    exec(compile(tree, str(path), 'exec'), globals())

extract(R/'base_code/train_pair.py', 'densify slice_screen')
extract(R/'engine/scene/hybrid_sgcm_helpers.py','enable_lineage validate_lineage lineage_after_append lineage_after_prune')
extract(R/'engine/utils/general_utils.py','build_rotation')
extract(R/'engine/scene/gaussian_model.py',
        'add_densification_stats densify_and_clone densify_and_split densification_postfix densify_and_prune '
        'cat_tensors_to_optimizer _prune_optimizer prune_points update_learning_rate','GaussianModel')
extract(R/'base_code/confidence.py','_prune_optimizer prune_points cat_tensors_to_optimizer densification_postfix add_densification_stats','LocalStateMixin')
extract(R/'code/models.py','_prune_optimizer prune_points cat_tensors_to_optimizer densify_and_prune','UniqueRows')

args = OmegaConf.load(R/'config_C.json')
args.dynamic_actor_ids = [4,18]
args.dynamic_densify_until_num_points = 18
args.densify_until_num_points = 2997952

class Tiny(UniqueRows, LocalStateMixin, GaussianModel):
    get_xyz = property(lambda s:s._xyz)
    get_opacity = property(lambda s:s._opacity.sigmoid())
    get_scaling = property(lambda s:s._scaling.exp())
    get_scaling_t = property(lambda s:s._scaling_t.exp())
    get_rotation = property(lambda s:s._rotation)
    get_velocity = get_inst_velocity = property(lambda s:s._velocity)
    get_t = property(lambda s:s._t)
    scaling_inverse_activation = scaling_t_inverse_activation = staticmethod(torch.log)
    T = 4.
    no_time_split = contract = True
    t_grad = False
    percent_dense = .01
    big_point_threshold = .1
    surgery = None

    def __init__(self):
        groups = []
        for name, dim in zip(('xyz','f_dc','f_rest','opacity','scaling','rotation','t','scaling_t','velocity'),
                             (3,3,3,1,3,4,1,1,3)):
            v = nn.Parameter(torch.zeros(6,1,dim) if name.startswith('f_') else torch.zeros(6,dim))
            setattr(self,'_'+('features_'+name[2:] if name.startswith('f_') else name),v)
            groups.append(dict(name=name,params=[v]))
        self.optimizer = NS(state={},param_groups=groups)
        self._rotation[:,0] = 1
        self._opacity[:] = -2
        self._opacity[2] = -12
        self._scaling[:] = torch.tensor(.005).log()
        self._scaling[1] = torch.tensor(.012).log()
        self._actor_id = torch.tensor([4,4,4,18,18,18])
        self.research_next_uid, self.research_generation = 6,0
        self.research_uid = torch.arange(6)
        self.abc_args, self.abc_rejected_births = args,0
        self.abc_birth = torch.zeros(6,dtype=torch.long)
        self.abc_confidence = torch.tensor([1.,1.,1.,1.,1.,.1])
        self.abc_error = torch.ones(6)
        self.xyz_gradient_accum, self.t_gradient_accum, self.denom = (torch.zeros(6,1) for _ in range(3))
        self.max_radii2D = torch.zeros(6)
        enable_lineage(self)


def fixture(saved=None):
    class Actors(Tiny):
        pass

    if saved is not None:
        model=copy.deepcopy(saved)
        model.__class__=Actors
        return model,Actors
    model=Actors()
    model._opacity.fill_(-2.)
    model.abc_camera=object()
    model.abc_evidence=Evidence()
    model.bank=NS(scale=.01885)
    model.xyz_scheduler_args=lambda step:position_lr.schedule(step,10)
    model.t_scheduler_args=lambda step:0.
    for group in model.optimizer.param_groups:
        group['lr']=0.
        param=group['params'][0]
        model.optimizer.state[param]=dict(exp_avg=torch.ones_like(param),exp_avg_sq=torch.ones_like(param))
    return model,Actors


class Evidence:
    # Reject the sole A clone at 600, retain the two spatial split children.
    def sample(self, model, xyz, camera, actors):
        confidence=torch.ones(len(actors))
        if model.abc_step==600 and (actors==18).any():
            confidence[actors==4]=.1
        return confidence,torch.ones_like(confidence,dtype=torch.bool),None,None


def prepare(out, origin, saved=None, source=None, prior=None):
    model,cls=fixture(saved)
    tr=NS(ResearchActors=cls,native=NS(densify=densify))
    position_lr.install(tr,out)
    update=cls.update_learning_rate
    b3.install(tr,out,origin=origin,quota_path=source,parent_log=prior)
    assert update is cls.update_learning_rate
    return model,tr


def advance(pair,step):
    model,tr=pair
    n=len(model._actor_id)
    model.abc_step=step
    model._t.grad=torch.zeros_like(model._t)
    if step==600:
        g=torch.tensor([.0003,.0002,0.,0.,.0004,.0005])
    elif step in (1,601):
        g=torch.zeros(n)
    else:
        model.abc_confidence.fill_(1.)
        g=(model._actor_id==(4 if step in (700,800) else 18)).float()
        g=g*(.0002+torch.arange(n).float()*.00001)
    screen=torch.zeros(n,3)
    screen.grad=torch.zeros_like(screen)
    screen.grad[:,0]=g
    return tr.native.densify(model,args,step,screen,torch.ones(n,dtype=torch.bool),torch.ones(n),.9108505321772661,True)


def fails(fn):
    try:fn()
    except (AssertionError,FileExistsError,ValueError):return
    raise AssertionError('expected rejection')


def check_model(m):
    validate_lineage(m)
    n=len(m.research_uid)
    assert n==len(m._actor_id)==len(m.abc_birth)==len(m.denom)
    for group in m.optimizer.param_groups:
        param=group['params'][0]
        state=m.optimizer.state[param]
        assert len(param)==len(state['exp_avg'])==len(state['exp_avg_sq'])==n


files={}
logs={}
def publish(path,data):
    if path in files:raise FileExistsError(path)
    files[path]=data


def emit(path,event):
    logs.setdefault(path,[]).append(copy.deepcopy(event))


def run():
    base=Path('/cpu_fixture/formal/job')
    formal=base/'formal_R'
    side=formal/'actor_quota.json'
    audit=formal/'actor_budget.jsonl'
    engineering=Path('/cpu_fixture/test/job/test_R')
    test_side=engineering/'actor_quota.json'
    native=OmegaConf.to_container(args)
    rng=torch.get_rng_state().clone()
    left=prepare(formal,'formal')
    m,tr=left
    assert torch.equal(rng,torch.get_rng_state())
    m.update_learning_rate(1)
    assert not advance(left,1)
    assert not files
    m.update_learning_rate(600)
    assert advance(left,600)
    assert len(logs[formal/'lr.jsonl'])==2
    assert abs(logs[formal/'lr.jsonl'][-1]['actual']-position_lr.schedule(600))<1.e-13
    first=logs[audit][-1]
    q=json.loads(files[side])
    assert q['seed']==[3,3] and q['q']==[0,1] and q['ceilings']==[6,18]
    assert first['proposed_clone']==[1,1] and first['native_clone']==[0,1]
    assert first['confidence_veto']==1 and first['split']==[1,0]
    assert m.research_uid.tolist()==[0,2,3,4,5,7,8,9] and m.research_next_uid==10
    assert first['state']==q['first_state']
    check_model(m)
    fails(lambda:publish(side,b'bad'))
    start=copy.deepcopy(m)
    # Both branches get independent immutable first-event files and may have different q.
    other=prepare(engineering,'engineering')
    other[0].abc_confidence[4]=.1
    assert advance(other,600)
    assert json.loads(files[test_side])['q']==[1,0]
    assert files[side]!=files[test_side]
    fails(lambda:prepare(base/'formal_SH','formal',start,test_side))
    fails(lambda:prepare(base/'formal_SH','formal',start))
    fails(lambda:prepare(Path('/other/job/formal_SH'),'formal',start,side))
    res=prepare(base/'formal_SH','formal',start,side)
    assert not advance(res,601)
    assert logs[base/'formal_SH/actor_budget.jsonl'][0]['state']==first['state']
    assert not advance(left,601)
    broken=prepare(base/'formal_SH','formal',start,side)
    broken[0].research_uid[-1]+=1
    fails(lambda:advance(broken,601))
    bad=prepare(base/'formal_SH','formal',start,side)
    bad[0]._actor_id[0]=18
    fails(lambda:advance(bad,601))
    before=files[side]
    corrupted=copy.deepcopy(q)
    corrupted['ceilings'][0]+=1
    files[side]=b3._encode(corrupted)
    fails(lambda:advance(prepare(base/'formal_SH','formal',start,side),601))
    files[side]=before
    # Native B0 clone/split, extra actor filtering, native global cap, then no more growth.
    for step in [700,800,900,1000]:
        assert advance(left,step) and advance(res,step)
        a=logs[audit][-1];b=logs[base/'formal_SH/actor_budget.jsonl'][-1]
        assert a==b
        assert torch.equal(m.research_uid,res[0].research_uid)
        assert torch.equal(m._sgcm_lineage_ids,res[0]._sgcm_lineage_ids)
        assert torch.equal(m._opacity,res[0]._opacity)
        check_model(m);check_model(res[0])
        if step==700:
            assert a['refused']==[0,0] and a['after']==[8,4]
        if step==800:
            assert a['refused']==[7,0] and a['after']==[9,4]
            assert m.research_uid.tolist()==[0,2,3,4,5,7,8,9,10,11,12,13,21]
            assert a['state']['next_uid']==22
            assert logs[formal/'topology.jsonl'][-1]['before_cap']==a['before_global']
        if step==1000:
            assert sum(a['global_pruned'])==7 and len(m.get_xyz)==18 and a['free']==0
            assert m.research_uid.tolist()==[9,10,11,12,13,21,*range(22,34)]
    assert not advance(left,1100) and not advance(left,15000)
    assert not tr.native.densify(m,args,15000,None,None,None,1.,False)
    assert OmegaConf.to_container(args)==native and files[side]==before
    # Resume after the cap, using the history of the immediate parent stage.
    ext=prepare(Path('/cpu_fixture/10000/run'),'formal',m,side,base/'formal_SH/actor_budget.jsonl')
    assert not advance(ext,5001) and torch.equal(m.research_uid,ext[0].research_uid)
    assert len(logs[formal/'topology.jsonl'])==5
    # Stable ties prefer more observations then the smaller UID.
    reject=b3.choose(np.array([1,12,13,15,16]),np.array([4]*5),12,
                     np.ones(4),np.array([2.,2.,8.,3.]),np.array([4]*4),[4],np.array([1]))
    assert np.flatnonzero(reject).tolist()==[2]
    assert not torch.cuda.is_initialized()


def main():
    assert 'allocation' not in sys.modules
    with torch.no_grad(),patch.object(b3,'INITIAL',6),patch.object(b3,'CAP',18), \
         patch.object(b3,'_publish',publish),patch.object(b3,'_load',files.__getitem__), \
         patch.object(b3,'_append',emit),patch.object(b3,'_readlog',logs.__getitem__), \
         patch.object(position_lr,'emit',emit):
        run()
    print('CPU_PASS B3 native admission, separate quotas, veto, LR, UID restore, actor ranking, original cap')


if __name__=='__main__':main()
