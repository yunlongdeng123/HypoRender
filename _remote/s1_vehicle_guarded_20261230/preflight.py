"""Pure CPU verification of step-entry learning rate treatment before leasing a GPU."""
from launch import *
from types import SimpleNamespace as NS
import tempfile,position_lr as h
import torch
assert not torch.cuda.is_available()
class Fake:
    def __init__(self,step):
        self._actor_id=torch.tensor([4,4,18,18]);self._xyz=torch.ones((4,3))*.02
        self.get_xyz=self._xyz
        self.get_scaling=torch.tensor([.01,.1,.02,.6]).view(4,1).expand(-1,3)*.02
        self.denom=torch.ones((4,1));self.xyz_gradient_accum=torch.tensor([.001,.001,.001,.001])[:,None]
        self.research_next_uid=4;self.abc_rejected_births=0;self.bank=NS(scale=.02);self.percent_dense=.01
        self.xyz_scheduler_args=lambda s:h.schedule(s,10)
        self.optimizer=NS(param_groups=[dict(name='xyz',lr=h.schedule(step),params=[self._xyz]),dict(name='opacity',lr=.005)])
    def update_learning_rate(self,s):
        self.optimizer.param_groups[0]['lr']=self.xyz_scheduler_args(s)
    def densify_and_prune(self,th):
        assert self.percent_dense==.01
        self.research_next_uid+=5
def original(m,a,step,x,y,z,e,dynamic=False):
    if dynamic and step==600:m.densify_and_prune(.000085)
    return True
args=NS(dynamic_densify_until_iter=15000,densify_from_iter=500,densification_interval=100,
     dynamic_densify_until_num_points=997952,dynamic_actor_ids=[4,18])
for start in [0,600,2000,5000,10000]:
    class Actors(Fake):pass
    with tempfile.TemporaryDirectory(dir=J) as tmp:
        tr=NS(ResearchActors=Actors,native=NS(densify=original))
        h.install(tr,Path(tmp))
        m=Actors(start)
        for i in [start+1,*([101,301,600] if not start else []),30000]:
            m.update_learning_rate(i)
            assert abs(m.optimizer.param_groups[0]['lr']-h.schedule(i))<1e-14
        assert tr.native.densify(m,args,600,None,None,None,.9108505321772661,True)
        event,=base.rows(Path(tmp)/'topology.jsonl')
        assert event['split']==[0,1] and event['clone']==[2,1]
driver()
ns=c.child();config(ns)
out=J/'cpu';out.mkdir(exist_ok=True)
t=ns['install'](out,out)
assert t.ROOT==R
h.install(t,out)
assert not torch.cuda.is_initialized()
print('PASS',h.schedule(1),h.schedule(5000),h.schedule(10000))

import staged
staged.install(t,out)
assert t.native.densify._staged
assert staged.cap(600)==835015 and staged.cap(5100)==916483
assert staged.cap(10100)==957217 and staged.cap(12600)==997952
assert not torch.cuda.is_initialized()
print('Staged policy and position schedule installed on native trainer')

bind_rgb(t,out)
for tag in c.base.OPS:
    sys.argv=c.base.argv(out,tag)
    try:t.main()
    except RuntimeError as exc:assert 'Real CUDA' in str(exc)
    else:raise AssertionError('CUDA guard bypass')
assert not torch.cuda.is_initialized()
print('B6-guarded native 5K child CPU guard passed',t.dual.first,t.native.densify._uid_ledger)
