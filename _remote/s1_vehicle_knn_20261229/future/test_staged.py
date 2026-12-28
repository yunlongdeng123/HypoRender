"""Single-thread CPU exercise of the pinned native growth path. All JSONL writes stay in memory."""
import ast, copy, hashlib, io, json, os, sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import torch
from torch import nn
from omegaconf import OmegaConf
import staged

torch.set_num_threads(1)
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import position_lr
assert hashlib.sha256(Path(position_lr.__file__).read_bytes()).hexdigest() == 'b4840c839142bfc2ef234d159f7be6db86790e06682793c6014c00822c68a9a5'
R = Path('/root/autodl-tmp/_wsjob/s1_h35_20261227/coord/D/runtime')
hi = here.parents[1] / 's1_d_hires_20261227'
pins = json.loads((R.parent/'build.json').read_bytes())['files']

def extract(path, names, cls=None):
    text = path.read_text()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path == hi/'dual.py':
        assert digest == 'bcb3f9b4daee3ac40be71caa525bdc859aa4949bfbabbd892803c76b6addaa17'
    else:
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
extract(R/'base_code/confidence.py','_prune_optimizer prune_points cat_tensors_to_optimizer add_densification_stats','LocalStateMixin')
extract(R/'code/models.py','_prune_optimizer prune_points cat_tensors_to_optimizer densify_and_prune','UniqueRows')
extract(hi/'dual.py','backward')
args = OmegaConf.load(R/'config_C.json')
args.dynamic_actor_ids = [4,18]
args.dynamic_densify_until_num_points = 14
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

def fresh(saved=None):
    class Actors(Tiny): pass
    m = Actors() if saved is None else copy.deepcopy(saved)
    m.__class__ = Actors
    tr = NS(ResearchActors=Actors,native=NS(densify=densify))
    position_lr.install(tr,here)
    staged.install(tr,here)
    return tr.native.densify,m

def advance(pair, step, grad=None):
    fn,m = pair
    n = len(m.get_xyz)
    m.abc_step = step
    m._t.grad = torch.zeros_like(m._t)
    view = torch.zeros(n,3)
    view.grad = torch.zeros_like(view)
    view.grad[:,0] = .0002 if grad is None else grad
    return fn(m,args,step,view,torch.ones(n,dtype=torch.bool),torch.ones(n),.9108505321772661,True)

def hires():
    # Geometry and RGB screen adjoints are added in NDC, never multiplied by two.
    lo,hr = (torch.zeros(3,3,requires_grad=True) for _ in range(2))
    static = NS(get_xyz=lo[:1],**{n:torch.ones(1,requires_grad=True) for n in
                ('_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation')})
    env = nn.Linear(1,1,bias=False)
    loss = lo.sum()*.00002 + hr.sum()*.00007
    stats = {}
    backward(loss,lo[0].sum()+hr[0].sum(),env.weight.sum(),NS(static=static,env=env),
             {'viewspace_points':lo},{'viewspace_points':hr},stats)
    assert stats['screen_dynamic_hr'] > 0
    g = slice_screen(lo,1,3).grad[0,0]
    torch.testing.assert_close(g,torch.tensor(.00009))
    return g.item()

logs = {}
class Log(io.StringIO):
    def __init__(self,path):
        super().__init__()
        self.path = path.name
    def __exit__(self,*_):
        logs.setdefault(self.path,[]).append(json.loads(self.getvalue()))
        self.close()

def main():
    assert [staged.cap(t) for t in (1,5000,5001,10000,10001,12500,12501,15000,35000)] == [
        835015,835015,916483,916483,957217,957217,997952,997952,997952]
    for start,n in zip(staged.STARTS,(672078,835015,916483,957217)):
        assert staged.is_open(start,n)
        assert not staged.is_open(start,staged.cap(start))
        assert next(t for t in range(start,start+700) if staged.event_due(t,n)) == max(600,start+99)
    assert staged.event_due(14900,997951) and not staged.is_open(15000,10)
    high = hires()
    baseline = OmegaConf.to_container(args)
    with torch.no_grad(),patch.object(staged,'INITIAL',6),patch.object(staged,'FINAL',14), \
         patch.object(Path,'open',lambda path,mode:Log(path)):
        pair = fresh()
        fn,m = pair
        assert not advance(pair,1,torch.full((6,),.0001))
        assert advance(pair,600,torch.tensor([.0002,.0002,.0002,0.,.0002,.0002]))
        row = logs['capacity.jsonl'][-1]
        assert row['qualified']==[3,1] and row['denominator']==10   # confidence and mean, not sum
        assert sum(row['pruned']['split_parent']['old'])==1
        assert sum(row['pruned']['native_prune']['clone'])==1
        assert row['after']==8 and row['surviving_new']==4
        m.abc_confidence.fill_(1.)
        assert advance(pair,700) and len(m.get_xyz)==10
        assert logs['capacity.jsonl'][-1]['pruned']['capacity_prune']['old']==[2,4]
        assert not advance(pair,5000) and not m.denom.any()
        for start,limit in ((5001,12),(10001,13),(12501,14)):
            resume = fresh(m)
            for run in (pair,resume):
                run[1].abc_confidence.fill_(1.)
                assert not advance(run,start,high) and run[1].denom.sum()==len(run[1].get_xyz)
                assert advance(run,start+99,high)
                assert len(run[1].get_xyz)==limit
            a,b = logs['capacity.jsonl'][-3],logs['capacity.jsonl'][-1]
            assert a==b and a['surviving_new']>0 and a['denom_after']==0
            assert torch.equal(m.research_uid,resume[1].research_uid)
            assert torch.equal(m._sgcm_lineage_ids,resume[1]._sgcm_lineage_ids)
            assert torch.equal(m._opacity,resume[1]._opacity)
        assert not advance(pair,15000)
        assert not fn(m,args,15000,None,None,None,1.,False)
        assert OmegaConf.to_container(args)==baseline
        assert len(logs['topology.jsonl'])==8
    assert not torch.cuda.is_initialized()
    print('CPU_PASS staged B2: exact integer caps, native thresholds, ordered pruning, UID and replay, dual screen gradient')

if __name__=='__main__':
    main()
