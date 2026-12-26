"""Dry verification of actual archived S1 setup, geometry target and opacity routing."""
from isolate import *
import numpy as np
import torch
def check():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
    assert not Path('/dev/nvidia0').exists()
    for x in ('start','queue','status'):subprocess.run(['bash','-n',A/(x+'.sh')],check=True)
    seals={name:verify(name) for name in 'DCE'}
    root,r=setup('C')
    sys.path.insert(0,str(r/'code'))
    import train,route,median_depth
    assert route.ARM=='C'
    torch.set_num_threads(1)
    alpha=torch.tensor([-.2,.4,.7],requires_grad=True)
    geometry=torch.tensor([.22,.43,.48],requires_grad=True)
    weights=alpha.sigmoid()
    z=torch.tensor([2.8])
    p={'static_alpha':weights.mean()[None],'static_depth':(geometry*weights).mean()[None]}
    value,use=median_depth.term(p,torch.tensor([0]),z,.09,1000)
    rgb=weights.sum()*.12+geometry.square().sum()
    rest=weights.square().sum()*.01
    base,=torch.autograd.grad(rgb+rest,alpha,retain_graph=True)
    no_depth,=torch.autograd.grad(rgb+rest,geometry,retain_graph=True)
    protected=route.opacity_base(rgb,rest,alpha)
    (value+rgb+rest).backward()
    stats={'surface_arm':'C'}
    route.isolate_opacity(protected,alpha,stats)
    assert stats['opacity_excluded_l2']>0 and torch.equal(alpha.grad,base) and not torch.equal(geometry.grad,no_depth)
    targets=0;views=0
    for i in range(199):
        if i%5==4:continue
        ix,z=median_depth.data(i)
        mask,count=train.add_road_gradient.__globals__['fetch'](i,median_depth.CAM)
        assert mask.flatten()[ix].all()
        targets+=len(z);views+=int(len(z)>0)
    assert targets==1198796 and views==108
    from mass import paths
    assert sum(int(sel.sum()) for i,k,c,x,y,z,sel in paths() if k.endswith('_3') and i<100)==4304
    out=dict(seals=seals,targets=targets,views=views,fixture=stats,opacity_equals_baseline=True,geometry_gradient_change=float((geometry.grad-no_depth).norm()),
             boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),free=shutil.disk_usage(D).free,torch=torch.__version__,script=sha(__file__))
    save(A/'records/preflight.json',out)
    print(out)
if __name__=='__main__':check()
