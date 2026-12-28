"""Exercise the patch without creating a CUDA device or changing the archive."""
from launch import *
from types import SimpleNamespace as NS
import torch,tempfile,split,json
assert not torch.cuda.is_available()
class Fake:
    def __init__(self):
        self._actor_id=torch.tensor([4,4,18,18])
        self.get_xyz=torch.ones((4,3))*.02
        self.get_scaling=torch.tensor([.01,.10,.02,.60]).view(4,1).expand(-1,3)*.02
        self.denom=torch.ones((4,1))
        self.xyz_gradient_accum=torch.tensor([.001,.001,.001,.001])[:,None]
        self.research_next_uid=4
        self.abc_rejected_births=0
        self.bank=NS(scale=.02)
        self.percent_dense=.01
        self.contract=self.no_time_split=True
        self.t_grad=False
    def densify_and_prune(self,th):
        assert abs(self.percent_dense-.001)<1e-9
        self.research_next_uid+=6
def original(m,a,step,x,y,z,e,dynamic=False):
    if dynamic and step==600:m.densify_and_prune(.000085)
    else:assert m.percent_dense==.01
    return True
a=NS(dynamic_densify_until_iter=15000,densify_from_iter=500,densification_interval=100,
     dynamic_densify_until_num_points=997952,dynamic_actor_ids=[4,18],editable_raster_unit_scale=50)
with tempfile.TemporaryDirectory(dir=J) as tmp:
    tr=NS(ResearchActors=Fake,native=NS(densify=original))
    split.install(tr,Path(tmp))
    m=Fake()
    for step,dyn in [(500,True),(600,False),(600,True),(601,True),(15000,True)]:
        assert tr.native.densify(m,a,step,None,None,None,.9108505321772661,dyn)
        assert m.percent_dense==.01 and 'densify_and_prune' not in vars(m)
    ev,=topology(Path(tmp))
    assert ev['split']==ev['clone']==[1,1] and ev['would_split_legacy']==[0,1]
driver()
ns=c.child();config(ns)
out=J/'cpu'
out.mkdir(exist_ok=True)
t=ns['install'](out,out)
assert t.ROOT==R
split.install(t,out)
assert not torch.cuda.is_initialized()
print('PASS',ev,flush=True)
