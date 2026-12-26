"""Per-camera response on composed RGB. CPU reference module, not installed in archived training.
Use a fixed training-only fit. No gradients are sent into camera indices or auxiliary features.
"""
from pathlib import Path
import hashlib,json,sys
import torch
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
ROOT=Path(__file__).resolve().parent
class CameraResponse(torch.nn.Module):
    def __init__(self,weights):
        super().__init__()
        w=torch.as_tensor(weights,dtype=torch.float64).detach().clone()
        if w.shape!=(3,3) or not (w.abs()<1).all() or not w.isfinite().all():
            raise ValueError('Expected three strictly monotone RGB channel maps')
        self.register_buffer('weight',w)
    def forward(self,x,camera):
        if x.ndim!=3 or x.shape[0]!=3 or not x.is_floating_point():raise ValueError('C,H,W RGB only')
        k=CAMS.index(camera)
        w=self.weight[k].to(x).reshape(3,1,1)
        q=x.clamp(0.,1.)
        # Identity extension beyond display gamut keeps gradients on high dynamic range values.
        return x+w*q*(1.-q)
    def composed(self,package,camera):
        if '_camera_response_name' in package:raise ValueError('Already mapped')
        if 'render' not in package:raise KeyError('render')
        out=dict(package)
        for k in ('render','render_s','render_d'):
            if k in out:out[k]=self(out[k],camera)
        out['_camera_response_name']=camera
        return out

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def from_train_fit():
    p=ROOT/'fit_gt.json'
    spec=json.loads(p.read_bytes())
    assert spec['fit_gt_only'] and spec['fit_raw']==[i for i in range(199) if i%5!=4]
    assert spec['code']==sha(ROOT/'fit_color.py')
    return CameraResponse(spec['models']['paired_real'])
def test():
    import numpy as np
    from fit_color import apply
    torch.set_num_threads(1)
    op=from_train_fit()
    ident=CameraResponse(torch.zeros(3,3))
    assert not list(op.parameters())
    grid=torch.linspace(-.2,1.2,257,dtype=torch.double).reshape(1,1,-1).repeat(3,1,1).requires_grad_()
    rgb=np.tile(np.arange(256,dtype='B')[None,:,None],(1,1,3))
    obs={}
    for j,c in enumerate(CAMS):
        p={k:grid for k in ('render','render_s','render_d','alpha','depth','feature','env_rgb','raw_rgb')}
        assert torch.equal(ident(grid,c),grid)
        o=op.composed(p,c)
        assert p['render'] is grid and '_camera_response_name' not in p
        for k in ('alpha','depth','feature','env_rgb','raw_rgb'):assert o[k] is p[k]
        try:op.composed(o,c)
        except ValueError:pass
        else:raise AssertionError('double response allowed')
        y=o['render']
        assert (torch.diff(y,dim=-1)>0).all()
        g=torch.autograd.grad(y.sum(),grid)[0]
        assert g.min()>0
        eps=1.e-6
        fd=(op(grid.detach()+eps,c)-op(grid.detach()-eps,c))/(2*eps)
        err=float((fd-g).abs().max())
        assert err<1.e-8
        table=apply(rgb,op.weight[j].cpu().numpy())
        x=torch.from_numpy(rgb).permute(2,0,1).double()/255.
        v=torch.round(255*op(x,c)).to(torch.uint8).permute(1,2,0).numpy()
        assert np.array_equal(v,table)
        obs[c]=dict(derivative_min=float(g.min()),derivative_max=float(g.max()),finite_difference_error=err,
            identity_exact=True,all_256_levels_exact=True,double_map_blocked=True,auxiliary_references_unchanged=True)
    result=dict(cpu_only=True,source=sha(Path(__file__)),fit=sha(ROOT/'fit_gt.json'),torch=torch.__version__,
        module_enabled_in_training=False,gpu_updates=0,cameras=obs)
    (ROOT/'module_test.json').write_text(json.dumps(result,indent=1)+'\n')
    print(result)
if __name__=='__main__':test()
