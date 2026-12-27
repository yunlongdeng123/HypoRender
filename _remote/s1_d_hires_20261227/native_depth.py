"""Export only paired 960 diagnostic views. No trainable tensors or changes to the world."""
from fixed import *
import numpy as np

def grab(b,cam,root,stem):
    import torch
    from common import ACTORS
    assert cam.raw%5==4 and not torch.is_grad_enabled()
    assert stem==f'{cam.raw:03}_{cam.camera_name}' and not cam.legacy_front
    folder=root/'depth'
    folder.mkdir(exist_ok=True)
    path=folder/(stem+'.npz')
    def z(x,a):
        return (x/a.clamp_min(1e-6)/b.scale).squeeze(0).cpu().numpy()
    keep=b.render(cam,aux=True)
    edit=b.render(cam,delete=4,aux=False)
    assert not edit['feature'][5+ACTORS.index(4)].count_nonzero()
    out={'static_alpha':keep['static_alpha'][0].cpu().numpy(),
         'static_z':z(keep['static_depth'],keep['static_alpha']),
         'alpha':keep['alpha'][0].cpu().numpy(),'depth':z(keep['depth'],keep['alpha']),
         'delete_alpha':edit['alpha'][0].cpu().numpy(),'delete_z':z(edit['depth'],edit['alpha'])}
    assert all(v.shape==(640,960) and np.isfinite(v).all() for v in out.values())
    if path.is_file():
        with np.load(path) as old:
            assert all(np.array_equal(old[k],v) for k,v in out.items())
    else:
        with path.open('xb') as dst:np.savez(dst,**out)
    save(path.with_suffix('.json'),dict(stem=stem,sha256=sha(path),shape=[640,960],step=b.step,delete_a3_max=0,
         camera=cam.camera_name,time=float(cam.timestamp)))

