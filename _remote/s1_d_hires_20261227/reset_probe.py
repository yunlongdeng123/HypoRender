"""Read-only audit of the original static opacity reset. No training gate uses held-out scores."""
from fixed import *
import numpy as np
import torch
from utils.hybrid30k_runtime import preserve_rng
from gaussian_renderer import prepare_rasterization
from pair_render import owner_features
def camera_sets():
    mass=mod('reset_rays',A/'geometry/mass.py')
    for i,key,c,x,y,z,inside in mass.paths():
        yield i,key,c,x,y,z,inside

def watch(b,stage,step):
    # No color, no receiver updates, no dynamic actor. Use only the identical static pass.
    with torch.no_grad(),preserve_rng():
        row={}
        for i,key,c,x,y,z,inside in camera_sets():
            cam=b.scene.get_physical(i,c)
            assert i%5==4 and cam.camera_name==c and int(cam.raw)==i
            s=prepare_rasterization(cam,b.static,b.args,other=owner_features(b.static,b.args.dynamic_actor_ids,True),time_shift=None)
            _,_,dep,alpha,_,_,_=b._pass(cam,s)
            a=alpha.reshape(320,480).cpu().numpy()[y,x]
            zz=(dep/alpha.clamp_min(1e-6)/b.scale).reshape(320,480).cpu().numpy()[y,x]
            assert np.isfinite(zz).all() and np.isfinite(a).all()
            e=abs(zz-z);ok=(e<=.15+.025*z)&(a>=.5)
            def stats(mask):
                return dict(n=int(mask.sum()),covered=int(((a>=.5)&mask).sum()),accurate=int((ok&mask).sum()),weak=int(((a<.1)&mask).sum()),sum_alpha=float(a[mask].sum(dtype=float)))
            row[key]=dict(road=stats(inside),ordinary=stats(~inside))
            del cam,s,dep,alpha
        save(b.out/'reset'/f'{step:06d}_{stage}.json',dict(step=step,stage=stage,static=len(b.static.get_xyz),
          active_sh=int(b.static.active_sh_degree),max_opacity=float(b.static.get_opacity.max()),views=row))
def install(b):
    reset=b.static.reset_opacity
    def measure():
        assert b.step in (6000,9000,12000)
        watch(b,'before',b.step)
        reset()
        watch(b,'after',b.step)
    b.static.reset_opacity=measure
    watch(b,'restore',b.step)
def after(b,step):
    if step in (10100,10111,10000,14999,15000) or any(step-n in (1,10,50,100,250,500,999) for n in (6000,9000,12000)):
        watch(b,'end',step)

