"""CPU autograd equivalence using all real training slots and synthetic moments."""
import torch
import json,hashlib,os,importlib.util
import numpy as np
from pathlib import Path
from statistics import median
from loss_slot import AREA,index,split_loss
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
torch.set_num_threads(1)
B=Path(__file__).resolve().parent.parent
W=Path('/root/autodl-tmp/_wsjob')
J=W/B.name
path=W/'s1_h35_20261227/coord/D/runtime/engine/utils/paper_losses.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(path)=='c56580cb502c8722c090dc8ae94b432f0ccd81d8811daa90f81b701a350053d8'
spec=importlib.util.spec_from_file_location('native_loss',path)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
native=mod.sparse_inverse_depth_loss
p=json.loads((B/'precision/summary.json').read_bytes())
support=median(z[2] for z in p['records'] if z[2])
assert support==1889
err=0.
err_g=0.
n=0
base=torch.linspace(.08,.27,AREA,dtype=torch.double).reshape(1,320,480)
target=base*.88
target.view(-1)[::3]=0.
for name,h in p['files'].items():
    f=J/'precision'/name
    assert sha(f)==h
    with np.load(f,allow_pickle=False) as a:
        slot=index(*(torch.from_numpy(a[k].astype(np.int64)) for k in ('pix','hi')))
    keys=slot.low
    n+=len(keys)
    gt=target.clone()
    gt.view(-1)[keys]=.355
    original=gt.clone()
    scene=base.clone().requires_grad_()
    loss=native(scene,gt)
    std=torch.autograd.grad(loss,scene)[0].view(-1)
    hi=torch.zeros(AREA*4,dtype=torch.double)
    hi[slot.high]=scene.detach().reshape(-1)[keys]
    hi.requires_grad_()
    for tag,d in [('frame',AREA),('valid',len(keys)),('fixed',support),('floor',max(len(keys),support))]:
        alt=split_loss(native,scene,gt,slot,hi[slot.high],tag,support)
        rest,g=torch.autograd.grad(alt,(scene,hi),allow_unused=True)
        if not len(keys):
            assert g is None and torch.equal(std,rest.view(-1)) and torch.equal(alt,loss)
            continue
        expected=std.clone()
        expected[keys]=0.
        assert torch.equal(expected,rest.view(-1)) and torch.count_nonzero(g)==len(keys)
        err_g=max(err_g,(g[slot.high]-std[keys]*(AREA/d)).abs().max().item())
        if tag=='frame':
            err=max(err,float((alt.detach()-loss.detach()).abs()))
    assert torch.equal(gt,original)
assert err<1.e-12 and err_g<1.e-11 and n==347956 and len(p['files'])==320
for v in ([0,0],[0,1],[0,4]):
    try:index(torch.tensor([0,1]),torch.tensor(v))
    except ValueError:pass
    else:raise AssertionError('bad map accepted')
assert not torch.cuda.is_initialized()
out=dict(check=sha(Path(__file__)),source=sha(B/'solo/loss_slot.py'),native=sha(path),maps=sha(B/'precision/summary.json'),
         cases=320,points=n,median_active=support,frame_loss_abs=err,gradient_abs=err_g,
         off_slot_grad_bitwise=True,old_slot_grad_zero=True,targets_immutable=True,invalid_checked=3,
         notes='Real low/high coordinates. Synthetic CPU float64 depth fields. Original loss. No rasterization, CUDA, optimizer or training.')
(B/'solo/slot_test.json').write_text(json.dumps(out,indent=1)+'\n')
print(out)
