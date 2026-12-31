"""Rolling camera readout evaluated once per Gaussian centre, before all raster passes.
The track bank uses world units per model second. The rig uses SI and camera axes.
The optical centre already includes its lever-arm contribution. Only unrectified
training images use Brown-Conrady distortion in their output projection.
"""
import copy
import hashlib
import json
from pathlib import Path
import torch


def lens(xyz, coeff, floor, both=False):
    # Clip only the polynomial argument, never fold a far-off-screen point
    # back onto the sensor. Interior covers the calibrated native field.
    x,y=(xyz[:,:2]/xyz[:,2:].clamp_min(floor)).clamp(-.65,.65).unbind(1)
    r=x*x+y*y
    k1,k2,p1,p2,k3=coeff
    b=r*(k1+r*(k2+r*k3))
    xy=2*x*y
    du=x*b+p1*xy+p2*(r+2*x*x)
    if not both:return x+du
    dv=y*b+p2*xy+p1*(r+2*y*y)
    return torch.stack((du,dv),1)*xyz[:,2:]


def offset(xyz, sensor, floor):
    u=lens(xyz,sensor['dist'],floor)
    frac=1.-(u*sensor['fx']+sensor['cx']+.5)/sensor['width']
    return sensor['wait']+sensor['duration']*frac.clamp(0.,1.)[:,None]


def solve(x, motion, sensor, scale, native):
    """All coordinates in normalized optical axes. Relative velocity in units/s.
    First-order camera twist. In this acquisition |omega*dt| < 0.001.
    One predictor, then two differentiable fixed-point updates. The minimum
    denominator protects only points closer than the raster clipping range.
    """
    v,w=sensor['twist']
    rel=-v if motion is None else motion-v
    rate=rel-torch.linalg.cross(w.expand_as(x),x)
    floor=.05*scale
    with torch.no_grad():
        t=offset(x,sensor,floor)
    for _ in range(2):
        t=offset(x+rate*t,sensor,floor)
    # Include rotation of the relative translation neglected by the predictor.
    q=x+rate*t
    if motion is not None:
        q=q-torch.linalg.cross(w.expand_as(x),rel)*t.square()
    else:
        q=q+torch.linalg.cross(w,v)*t.square()
    if native:
        q=torch.cat((q[:,:2]+lens(q,sensor['dist'],floor,True),q[:,2:]),1)
    return q,t


def angular(bank,cam,q):
    """Instantaneous world angular velocity of the normalized quaternion path.
    The residual rotation acts on the right, in the body frame.
    """
    _,a,b,t,inv=bank._scan_query(cam)
    j=bank._scan_j
    qa=bank.base_quaternions[a,j]
    qb=bank.base_quaternions[b,j]
    z=torch.lerp(qa,qb,t)
    dz=qb-qa
    def world_diff(y,dy):
        # Vector part of dy * conjugate(y), divided by squared norm.
        return (y[:,:1]*dy[:,1:]-dy[:,:1]*y[:,1:]+torch.linalg.cross(y[:,1:],dy[:,1:]))/y.square().sum(1,keepdim=True)
    omega=world_diff(z,dz)
    if bank.enabled_residual:
        import math
        ra=bank.residual[a,j,3:]
        rb=bank.residual[b,j,3:]
        h=torch.lerp(ra,rb,t).tanh()
        bound=math.radians(bank.args.editable_pose_rotation_bound_deg)/2
        r=torch.cat((torch.ones_like(t),h*bound),1)
        dr=torch.cat((torch.zeros_like(t),(1.-h.square())*(rb-ra)*bound),1)
        # Rotate local residual spin into world with the base quaternion.
        spin=world_diff(r,dr)
        unit=torch.nn.functional.normalize(z,dim=1)
        a1=torch.linalg.cross(unit[:,1:],spin)
        omega=omega+spin+2*(unit[:,:1]*a1+torch.linalg.cross(unit[:,1:],a1))
    return omega*(.4*inv) # 2 * 0.2 model seconds per physical second


class Rolling:
    def __init__(self,bank):
        raw=Path(__file__).with_name('rolling.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!='@ROLLING@':raise ValueError('optical calibration mismatch')
        table=json.loads(raw)
        self.scale=bank.scale
        if abs(self.scale-table['scale'])>1e-9:raise ValueError('scene scale mismatch')
        rows=table['rows']
        self.rows={(r['raw'],r['camera']):r for r in rows}
        if len(self.rows)!=597 or table['direction']!='RIGHT_TO_LEFT':raise ValueError('readout configuration')
        make=bank.base_positions.new_tensor
        T=make([r['c2w'] for r in rows])
        twists=make([[r['v'],r['omega']] for r in rows])
        twists[:,0]*=self.scale
        for i,r in enumerate(rows):
            r['axes']=T[i,:3,:3].contiguous()
            r['centre']=T[i,:3,3].contiguous()
            r['twist']=twists[i]
        lut=[-1]*(max(bank.actor_ids)+1)
        for a,j in bank.index.items():lut[a]=j
        self.lookup=make(lut,dtype=torch.long)

    def proxy(self,source):
        sensor=self.rows[int(source.raw),source.camera_name]
        if source.legacy_front:
            if source.camera_name!='CAM_FRONT':raise ValueError('only front has a native branch')
            # Training keeps its native RGB, labels, sampling ID, and raster ABI.
            # Query the same physical trajectory as the rectified front export.
            cam=copy.copy(source)
            cam.legacy_front=False
            cam.camera_center=sensor['centre']
            cam.timestamp=sensor['t']
        else:
            if abs(float(source.timestamp)-sensor['t'])>1.e-7:raise ValueError('camera clock mismatch')
            cam=source
        return cam,sensor

    def project(self,bundle,source,cam,sensor,s,d):
        bank=bundle.bank
        p,q,_=bank.pose_for(cam)
        spin=angular(bank,cam,q)
        ids=self.lookup[bundle.dynamic._actor_id]
        if bundle.handoff is not None:ids=torch.cat((ids,bundle.handoff.dense_ids))
        # Features carry translation in normalized units per model second.
        # Re-evaluate the lever arm using the *edited* pose and centres.
        vel=.2*d['features'][:,1:4]+torch.linalg.cross(spin[ids],d['means3D']-p[ids])
        return self.warp(s,None,source,sensor),self.warp(d,vel,source,sensor)

    def warp(self,state,velocity,source,sensor):
        R=sensor['axes']
        xyz=state['means3D']
        x=(xyz-sensor['centre'])@R
        motion=None if velocity is None else velocity@R
        q,_=solve(x,motion,sensor,self.scale,source.legacy_front)
        if source.legacy_front:
            # Convert desired sensor coordinates to the equivalent point in the
            # native raster's fixed view. No second camera or lens correction.
            view=source.world_view_transform
            world=(q-view[3,:3])@view[:3,:3].T
        else:
            world=xyz+(q-x)@R.T
        f=state['features']
        out=dict(state)
        out['means3D']=world.contiguous()
        out['features']=torch.cat((f[:,:-2],q[:,2:],f[:,-1:]),1)
        return out
