"""CPU-only rollover proof against the genuine, read-only 35K Adam checkpoint.
Screen gradients and radii are deterministic test fixtures, not renderer output.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import io
import sys
import json
import hashlib
import math
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from density import Density, PARAMS, SEEDS, MOMENTS, CAP, BATCH

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from network import Bank
from initialize import sha

SRC = HERE.parent/'continuation/35000/final.pt'


def make():
    net = Bank().cpu()
    return net, net.optimizer()


def load_source():
    net,opt = make()
    d = torch.load(SRC, map_location='cpu', weights_only=False)
    assert d['step']==35000 and d['phase']=='formal'
    net.load_state_dict(d['model'],strict=True)
    opt.load_state_dict(d['optimizer'])
    return net,opt


def equal(a,b):
    if torch.is_tensor(a):
        assert torch.equal(a,b) and a.device==b.device and a.dtype==b.dtype
    elif isinstance(a, dict):
        assert set(a)==set(b)
        for k in a:equal(a[k],b[k])
    elif isinstance(a, (tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:
        assert a==b


def snapshot(net,opt,d):
    return dict(model=net.state_dict(),optimizer=opt.state_dict(),density=d.state_dict(net))


def reload(net,opt,d):
    # Exercise a genuine torch serialization boundary without creating any model file.
    snap = snapshot(net,opt,d)
    stream=io.BytesIO()
    torch.save(snap,stream)
    size=stream.tell()
    stream.seek(0)
    state=torch.load(stream,map_location='cpu',weights_only=False)
    twin,other = make()
    run=Density(twin,enabled=d.enabled)
    run.load_state_dict(state['density'],twin,other)
    twin.load_state_dict(state['model'],strict=True)
    other.load_state_dict(state['optimizer'])
    equal(snap, snapshot(twin,other,run))
    for k in (*SEEDS, 'index', 'T', 'q', 'available'):
        equal(getattr(net,k),getattr(twin,k))
    return twin,other,run,size


def observe(d, model, num=4):
    m=len(model.initial)+len(model.person.rest)
    r=torch.full((m,),3,dtype=torch.int32)
    r[1::2]=10
    g=torch.zeros(m,3)
    g[:,0]=.0001
    # Rigid and human rows are deliberately much more salient.
    g[model.n:,0]=100
    g[model.n-1,0]=10
    for _ in range(num):d.observe(g,r)


def next_adam(net,opt):
    opt.zero_grad(set_to_none=True)
    for k in PARAMS:
        t=getattr(net,k)
        t.grad=torch.full_like(t,.0001)
    opt.step()
    opt.zero_grad(set_to_none=True)


def view(net,ids):
    s=net.scale0[ids]
    center=net.initial[ids]+net.delta[ids].tanh()*(s*1.8).clamp(.035,.18)
    q=net.orientation[ids].numpy()
    rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    scale=s*net.log_scale[ids].clamp(-1.8,1.45).exp()
    cov=(rot*(scale.numpy()**2)[:,None,:])@rot.transpose(0,2,1)
    trans=1.-net.logit[ids].sigmoid().numpy()
    return center.double().numpy(),cov,trans


@torch.no_grad()
def test():
    if not __debug__:raise RuntimeError('assertions required')
    torch.manual_seed(692)
    torch.set_num_threads(1)
    meta=json.loads(SRC.with_suffix('.json').read_bytes())
    assert meta['sha']==sha(SRC)
    net,opt=load_source()
    before=net.n
    dynamic=len(net.index)
    from copy import deepcopy
    orig=deepcopy(snapshot(net,opt,Density(net,enabled=False)))
    oldbuf={k:getattr(net,k) for k in (*SEEDS,'index')}
    # Enabled and disabled observability, including nonfinite input handling.
    control=Density(net,enabled=False)
    bad=torch.full((before,2),float('nan'))
    for mode in (control,Density(net)):
        try:
            mode.observe(bad,torch.ones(before))
        except FloatingPointError:
            pass
        else:
            raise AssertionError('invalid screen gradient was accepted')
    del bad
    observe(control,net)
    for i in range(1,401):assert control.step(net,opt,i) is None
    assert control.n==before
    equal(orig['model'],net.state_dict())
    reload(net,opt,control)
    print('control exact',flush=True)
    d=Density(net)
    for i in range(1,397):assert d.step(net,opt,i) is None
    for i in range(397,400):
        observe(d,net,1)
        assert d.step(net,opt,i) is None
    # Three in-window observations; one more after reload triggers refinement.
    twin,other,run,_=reload(net,opt,d)
    observe(d,net,1)
    observe(run,twin,1)
    event=d.step(net,opt,400)
    assert event==run.step(twin,other,400)
    assert event['added']==BATCH and min(event['clone'],event['split'])>0
    equal(snapshot(net,opt,d),snapshot(twin,other,run))
    print(event,flush=True)
    parents=d.extra
    lo,hi=net.n-BATCH,net.n
    keep=torch.ones(before,dtype=torch.bool)
    keep[parents]=False
    equal(net.index,oldbuf['index'])
    param_ids={id(x) for group in opt.param_groups for x in group['params']}
    assert param_ids==set(map(id,net.parameters()))
    for k in (*SEEDS,*PARAMS):
        prior=oldbuf[k] if k in SEEDS else orig['model'][k]
        now=getattr(net,k)
        equal(prior[before:],now[hi:])
        equal(prior[:before][keep],now[:lo][keep])
        if k in SEEDS:
            equal(prior[parents],now[lo:hi])
            continue
        old_index=next(i for i,t in enumerate(['delta','tint','sky','view_color','logit','log_scale','orientation']) if t==k)
        old_state=orig['optimizer']['state'][old_index]
        state=opt.state[now]
        equal(state['step'],old_state['step'])
        for s in MOMENTS:
            if s not in state:continue
            old,new=old_state[s],state[s]
            equal(old[before:],new[hi:])
            equal(old[:before][keep],new[:lo][keep])
            equal(new[parents],new[lo:hi])
            if k in ('delta','logit','log_scale'):
                assert not new[parents].any()
            else:
                equal(old[parents],new[parents])
    for k,x in orig['model'].items():
        if k not in PARAMS:equal(x,net.state_dict()[k])
    for i,x in orig['optimizer']['state'].items():
        if i not in (0,1,3,4,5,6):equal(x,opt.state_dict()['state'][i])
    # Evaluate moment preservation with a separate scipy rotation implementation.
    class Prior:pass
    pre=Prior()
    for k,x in {**oldbuf,**orig['model']}.items():
        if '.' not in k:setattr(pre,k,x)
    c0,m0,t0=view(pre,parents)
    ca,ma,ta=view(net,parents)
    cb,mb,tb=view(net,torch.arange(lo,hi))
    delta=(cb-ca)*.5
    errors=dict(mean_m=float(np.abs(c0-.5*(ca+cb)).max()),
        covariance_m2=float(np.abs(m0-.5*(ma+mb)-delta[:,:,None]*delta[:,None,:]).max()),
        coincident_transmittance=float(np.abs(t0-ta*tb).max()))
    assert errors['mean_m']<2.e-5 and errors['covariance_m2']<1.e-5 and errors['coincident_transmittance']<1.e-6
    del orig,pre,oldbuf,twin,other,run
    # Restore the resized model and Adam, then apply a common numerical update.
    twin,other,run,checkpoint_bytes=reload(net,opt,d)
    next_adam(net,opt)
    next_adam(twin,other)
    equal(snapshot(net,opt,d),snapshot(twin,other,run))
    print('resized next Adam exact',errors,flush=True)
    del twin,other,run
    events=[event]
    for i in range(401,5001):
        if i%400==0:observe(d,net)
        rec=d.step(net,opt,i)
        if rec is not None:
            events.append(rec)
            print(rec,flush=True)
    assert d.n==before+CAP and len(events)==8
    reload(net,opt,d)
    assert sha(SRC)==meta['sha'] and not torch.cuda.is_initialized()
    proof=dict(verified=True,device='cpu',gradient_source='synthetic screen gradient and visibility fixtures',
               source_step=35000,source_sha256=meta['sha'],script=sha(HERE/'density.py'),
               test_sha=sha(Path(__file__)),initial_static=before,final_static=d.n,dynamic=dynamic,
               adam_update_after_reload_exact=True,disabled_control_exact=True,pre_split_restore_exact=True,
               scene_seed_buffers_exact=True,rigid_and_human_preserved=True,split_checkpoint_bytes=checkpoint_bytes,
               events=events,maximum_error=errors,torch=torch.__version__)
    (HERE/'density_check.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    print(json.dumps(proof))


if __name__=='__main__':
    test()
