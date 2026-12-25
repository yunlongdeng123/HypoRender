"""CPU only. No production batch, no training update."""
import torch,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import online_cache as oc
import bridge

def run():
    def param():
        p=torch.nn.Parameter(torch.tensor([.2,.4]));p.grad=torch.ones_like(p);return p
    s=SimpleNamespace(_features_dc=param(),_features_rest=param(),_xyz=param())
    good={k:torch.tensor([2.,4.]) for k in oc.ALLOWED}
    count=0
    def rejects(f):
        nonlocal count
        try:f()
        except oc.Invalid:count+=1
        else:raise AssertionError('accepted bad sample')
    wrong={**good,'static._features_rest':torch.tensor([float('nan'),1.])}
    rejects(lambda:bridge.merge(s,wrong,.1))
    rejects(lambda:bridge.merge(s,{**good,'static._xyz':torch.ones(2)},.1))
    rejects(lambda:bridge.merge(s,good,0.))
    for p in vars(s).values():assert torch.equal(p.grad,torch.ones(2))
    bridge.merge(s,good,.125)
    for p in [s._features_dc,s._features_rest]:
        assert torch.equal(p.grad,torch.tensor([1.25,1.5]))
    assert torch.equal(s._xyz.grad,torch.ones(2))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test'
        p.write_bytes(b'CPU test')
        Path(str(p)+'.json').write_text(json.dumps(dict(step=5000,status='COMPLETE_STATE_SAVED',method='SH')))
        rejects(lambda:bridge.boundary(tmp,p,lambda *args: (_ for _ in ()).throw(AssertionError())))
    result=dict(bad_inputs=count,atomic=True,geometry_gradient_preserved=True,updates=0,
                source=oc.sha(Path(bridge.__file__)),test=oc.sha(Path(__file__)))
    print(result)
    (Path(__file__).parent/'bridge_test.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':run()
