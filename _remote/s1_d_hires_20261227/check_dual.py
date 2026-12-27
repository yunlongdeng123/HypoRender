"""CPU controls at matched scale and analytical screen-gradient routing check."""
from fixed import *
sys.path.insert(0,str(R/'code'))
import train,torch,dual
from types import SimpleNamespace as NS
from ablation_models import confidence_routed_rgb
from pair_losses import photo
from native_rgb import get_rgb,get_physical_valid
torch.set_num_threads(1)
def check():
    torch.manual_seed(6501)
    sz=(1,48,64)
    ref=[]
    for side in (False,True):
        md=(torch.rand(sz)>.8).float()
        valid=torch.rand(sz)>.2 if side else torch.ones_like(md).bool()
        md*=valid
        sky=(1-md)*valid
        rgb,sta,dyn=[torch.rand(3,48,64,requires_grad=True) for i in range(3)]
        p=dict(render=rgb,render_s=sta,render_d=dyn)
        gt=torch.rand_like(rgb)*valid
        info=dict(gt=gt,labels=md.long(),sky=sky)
        owner=torch.rand(48,64)
        row={'owner':owner}
        args=NS(hybrid_lambda_static_rgb=1.,hybrid_lambda_sky_rgb=5.)
        a=confidence_routed_rgb(p,info,args,NS(row=lambda _:row),None)
        b=dual.adjoints(p,gt,info,args,row,1)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        old=photo(rgb*valid,gt)+5*photo(dyn*md,gt*md)+photo(sta*valid*(1-md),gt*(1-md))+5*photo(sta*sky,gt*sky)
        new=dual.rgb_terms(p,gt,valid if side else None,md,sky,dict(global_rgb=1.,dynamic_rgb=5.,static_rgb=1.,sky_rgb=5.))
        assert torch.equal(old,new)
        g,h=[torch.autograd.grad(t[0]+t[1]+e,[rgb,sta,dyn],retain_graph=True) for t,e in [(a,old),(b,new)]]
        mae=max((u-v).abs().max().item() for u,v in zip(g,h))
        assert mae<1e-6
        ref.append(mae)
    xyz=torch.ones(2,3,requires_grad=True)
    s=NS(_xyz=xyz,get_xyz=xyz)
    for name in ('_features_dc','_features_rest','_opacity','_scaling','_rotation'):setattr(s,name,torch.ones(2,requires_grad=True))
    env=torch.nn.Linear(1,1)
    lo,hi=[torch.ones(5,3,requires_grad=True)+0 for j in range(2)]
    lo.retain_grad();hi.retain_grad()
    out={}
    dual.backward((lo+hi*2).sum()+xyz.sum(),(lo*5+hi*7).sum()+xyz.sum()*3,env.weight.sum()*4,
                  NS(static=s,env=env),dict(viewspace_points=lo),dict(viewspace_points=hi),out)
    assert (lo.grad[:2]==12).all() and (lo.grad[2:]==3).all() and (xyz.grad==3).all() and (env.weight.grad==4).all()
    invalid={}
    for c in CAMS[1:]:
        real=get_physical_valid(c)
        low=dual.up(real[::2,::2])
        invalid[c]=[int((low&~real).sum()),int((real&~low).sum())]
    assert invalid[CAMS[1]][0]==421 and invalid[CAMS[2]][1]==276
    data=dict(rgb_and_routes_equal_at_unit_scale=True,grad_max_error=ref,analytic_shared_screen_passed=True,invalid_excluded_and_valid_not_added=invalid,dual=sha(A/'dual.py'))
    save(A/'records/controls.json',data)
    print(data)
if __name__=='__main__':check()
