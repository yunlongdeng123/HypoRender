"""Optional composite surface ablation, detached LiDAR targets, independent of ownership.
Single image, optical depths in metres, exposure-corrected rectified ray positions.
See README for the intended caller and evaluation protocol. This is not the frozen trainer.
"""
import torch

def nearest_returns(uv,z,valid,size):
    """Keep one physical return per hit pixel at the active resolution."""
    h,w=size
    if uv.shape!=(len(z),2) or valid.shape!=z.shape or valid.dtype!=torch.bool:
        raise ValueError('unaligned rays')
    good=valid&torch.isfinite(uv).all(-1)&torch.isfinite(z)&(z>0)
    p=torch.floor(uv[good].detach()+.5).long()
    inside=(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)
    p=p[inside]
    target=z.new_full((h*w,),float('inf'))
    target.scatter_reduce_(0,p[:,1]*w+p[:,0],z[good][inside].detach(),'amin',include_self=True)
    px=torch.nonzero(torch.isfinite(target)).flatten()
    return px,target[px]

def composite_loss(zsum,alpha,px,depth,sigma_m,eps=1.e-6):
    """Separate losses for calibrated total depth and occupancy on genuine measured hits.
    zsum is accumulated alpha times optical depth across all foreground/background nodes,
    excluding sky. sigma_m is the positive fixed sensor scale, not learned.
    """
    if zsum.shape!=alpha.shape or px.shape!=depth.shape or px.ndim!=1:
        raise ValueError('shape mismatch')
    if not len(px):
        zero=zsum.sum()*0+alpha.sum()*0
        return zero,zero
    a=alpha.flatten()[px]
    expected=zsum.flatten()[px]/a.clamp_min(eps)
    scale=torch.as_tensor(sigma_m,dtype=a.dtype,device=a.device).detach()
    if not torch.isfinite(scale).all() or not (scale>0).all():raise ValueError('invalid uncertainty')
    if scale.ndim and scale.shape!=a.shape:raise ValueError('uncertainty shape')
    if not (torch.isfinite(a)&(a>=0)&(a<=1)&torch.isfinite(expected)&torch.isfinite(depth)&(depth>0)).all():
        raise ValueError('invalid support')
    # Smooth L1-like penalty; fade unreliable expected depth near transparent rays.
    # Occupancy remains active even where the expected depth is not yet usable.
    r=(expected-depth.detach())/scale
    loss=(a.detach()*scale*(torch.hypot(torch.ones_like(r),r)-1)).mean()
    return loss,((1.-a)**2).mean()

def self_test():
    from pathlib import Path
    import os,numpy as np,json,hashlib
    here=Path(__file__).resolve().parent
    q=Path('/root/autodl-tmp/_wsjob')/here.name
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    uv=torch.tensor([[0.,1.],[0.,1.],[-1.,0.],[1.,1.],[1.,0.],[float('nan'),0.]])
    z=torch.tensor([10.,2.,2.,0.,3.,2.])
    p,y=nearest_returns(uv,z,torch.tensor([1,1,1,1,0,1],dtype=torch.bool),(2,2))
    assert p.tolist()==[2] and y.tolist()==[2.]
    for val in [0.,.4,1.]:
        a=torch.full((2,2),val,requires_grad=True)
        m=(a.detach()*3).requires_grad_()
        l,o=composite_loss(m,a,p,y,.2)
        (l+o).backward()
        assert torch.isfinite(a.grad).all() and torch.isfinite(m.grad).all()
        assert (a.grad.flatten()[[0,1,3]]==0).all()
        if val==0.:assert a.grad[1,0]<0 and m.grad[1,0]==0
        else:assert m.grad[1,0]>0
    assert sum(composite_loss(m,a,p[:0],y[:0],.2)).item()==0.
    # Sparse stress test on fixed low-speed projected rays. Only the ray coordinates
    # enter this collision test. No claim of training depth or image quality.
    with np.load(q/'ray_inputs.npz') as r:
        rows=r['records'];src=r['inputs']
    counts=[]
    for i,actor,c,l,u,_ in rows:
        s=torch.from_numpy(src[int(l):int(u)])
        good=torch.ones(len(s),dtype=torch.bool)
        def count(k):
            p,y=nearest_returns(s[:,3:5]/k,s[:,2],good,(640//k,960//k))
            assert y.numel() and y.isfinite().all()
            return len(p)
        counts.append([len(s),count(2),count(1)])
    result=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),views=len(rows),
        ray_observations_480_960=np.sum(counts,axis=0).tolist(),tests=['nearest','invalid','empty','finite','transparent','gradient_sign','unobserved'],
        scope='CPU tests and distinct hit coordinates only. Synthetic model predictions. Measured depth maps for training must be built at the correct exposure from raw returns.')
    path=here/'surface_probe.json'
    data=json.dumps(result,indent=1)+'\n'
    if path.exists():assert path.read_text()==data
    else:path.write_text(data)
    print(result)
if __name__=='__main__':self_test()
