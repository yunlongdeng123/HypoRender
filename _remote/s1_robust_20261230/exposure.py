"""Differentiable local motion and rolling projection prototype, independent of any scene.
Input points are in the camera frame at its pose timestamp, with positive optical z.
Sensor readout runs right to left. Projection output uses rectified K at half resolution.
"""
import torch

def scan_segment(p0,p1,t0,t1,query):
    """World-space positions in metres, relative clock in seconds. Adjacent samples only.
    Missing observations and any raw gap must be excluded by the caller.
    """
    d=t1-t0
    if not torch.all((d>0)&(query>=t0)&(query<=t1)):
        raise ValueError('time outside ordered consecutive observations')
    v=(p1-p0)/d[...,None]
    return p0+(query-t0)[...,None]*v,v

def camera_space(x,velocity,rig,dt):
    """Local first-order point velocity; exact rotation given fixed angular velocity.
    rig rows start with optical-frame velocities for the optical centre and rig.
    velocity includes the point's object translation and rotational velocity.
    """
    d=dt[...,None]
    p=x+(velocity-rig[...,:3])*d
    w=-rig[...,3:6]*d
    r=torch.linalg.vector_norm(w,dim=-1,keepdim=True)
    first=torch.cross(w,p,dim=-1)
    return p+torch.sinc(r/torch.pi)*first+.5*torch.sinc(.5*r/torch.pi)**2*torch.cross(w,first,dim=-1)

def project(x,velocity,rig,clock=0.,steps=6):
    """Return uv, effective exposure offset, convergence error and validity per point.
    rig rows: v_xyz, w_xyz, fx fy cx cy, k1 k2 p1 p2 k3, wait duration width.
    clock: optional residual offset to optimise, in seconds. No target pixels as input.
    """
    if rig.shape[-1]!=18 or x.shape[-1]!=3 or steps<1:raise ValueError('invalid optics')
    rig=rig.expand(x.shape[:-1]+(18,))
    fx,fy,cx,cy,k1,k2,p1,p2,k3,wait,period,width=rig[...,6:].unbind(-1)
    dt=torch.zeros_like(fx)
    valid=(x[...,2]>0)&(period>=0)&(width>0)&(fx>0)&(fy>0)
    for _ in range(steps):
        p=camera_space(x,velocity,rig,dt)
        u,v=(p[...,:2]/p[...,2:].clamp_min(1e-8)).unbind(-1)
        radial=u*u+v*v
        ud=u*(1+radial*(k1+radial*(k2+radial*k3)))+2*p1*u*v+p2*(radial+2*u*u)
        frac=1-(ud*fx+cx+.5)/width
        new=wait+period*frac+clock
        err=(new-dt).abs()
        valid=valid&(p[...,2]>0)
        dt=new
    p=camera_space(x,velocity,rig,dt)
    uv=.5*(p[...,:2]/p[...,2:].clamp_min(1e-8)*rig[...,6:8]+rig[...,8:10])
    valid=valid&(p[...,2]>0)&(frac>=0)&(frac<=1)&(err<1.e-7)&torch.isfinite(uv).all(-1)
    return uv,dt,err,valid

