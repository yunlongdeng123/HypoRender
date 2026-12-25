"""Negative target only: test projection, sign, no gradient outside and no held-out writes."""
from isolate import *
_,rt=setup('road')
sys.path.insert(0,str(rt/'code'))
from types import SimpleNamespace
import torch
import numpy as np
import free_space as f
from common import ACTORS
def test():
    assert not torch.cuda.is_available()
    n=0
    for key,r in f.spec['rows'].items():
        i=r['raw'];c=CAMS[r['k']-1]
        ix,j,z=f.data(i,c)
        n+=len(z)
        assert len(ix)==r['n'] and (i%5!=4)
    assert n==338328
    for i,c in [(79,CAMS[1]),(78,CAMS[0])]:
        try:f.data(i,c)
        except ValueError:pass
        else:raise AssertionError('invalid frame allowed')
    # true foreground, uncertain depth, actor behind road, missing actor.
    ftr=torch.full((21,320,480),.3,requires_grad=True)
    ix=torch.tensor([0,1,2,3]);j=torch.tensor([0,1,2,3]);z=torch.tensor([10.,10.,10.,10.])
    far=torch.tensor([5.,9.9,12.,6.],requires_grad=True)
    av=torch.tensor([1,1,1,0],dtype=torch.bool)
    loss,valid,mass=f.measured_penalty(ftr,ix,j,z,far,av,100.)
    assert valid.tolist()==[True,False,False,False]
    loss.backward()
    assert torch.nonzero(ftr.grad).tolist()==[[5,0,0]] and far.grad is None
    assert abs(float(ftr.grad[5,0,0])-60/153600)<1e-8
    class Bank:
        half_dims=torch.ones(16,3)
        scale=1.
        def pose(self,t):
            pos=torch.zeros(16,3)
            pos[:,2]=3
            return pos,torch.tensor([[1.,0.,0.,0.]]*16),torch.ones(16,dtype=torch.bool)
    b=SimpleNamespace(bank=Bank(),scale=1.,args=SimpleNamespace(hybrid_lambda_dynamic_opacity=100,editable_init_box_margin_m=.08))
    stats={}
    cam=SimpleNamespace(raw=130,camera_name=CAMS[2],timestamp=0,world_view_transform=torch.eye(4),valid_pixels=torch.zeros(320,480))
    ftr.grad=None
    term=f.visibility_term(b,{'feature':ftr},cam,stats)
    term.backward()
    assert stats['ray_count']>=stats['ray_active']>0 and torch.count_nonzero(ftr.grad).item()==stats['ray_active']
    previous=W/'s1_road_fov_20261225/road/runtime'
    files=read(D/'road/build.json')['files']
    changed=[k for k,h in files.items() if k.endswith('.py') and (not (previous/k).is_file() or sha(previous/k)!=h)]
    assert sorted(changed)==['code/free_space.py','code/train.py']
    aa,bb=[read(v/'config_C.json') for v in (previous,rt)]
    assert {k for k in aa if aa[k]!=bb[k]}=={'source_path','editable_root','editable_contract'} and set(aa)==set(bb)
    assert aa['hybrid_lambda_dynamic_opacity']==100
    info=dict(changed=changed,preflight=read(D/'road/preflight.json'),count=n,gradient_check=stats,front_held_rejected=True,
        physical_fov=not bb['neg_fov'],pin=verify('road'),reference=sha(previous/'code/train.py'))
    save(A/'records/preflight.json',info);print(info)
if __name__=='__main__':test()
