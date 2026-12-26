"""Frozen S1 calibration. Input is a composed image and unit rays in the source world.
The rendering package and world state remain untouched. Order is always H,W,3 for rays
and 3,H,W for S1 tensors. Feed precisely the ray sample used during rendering.
"""
from pathlib import Path
import numpy as np
import torch
import hashlib,json

CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
class SkyCamera(torch.nn.Module):
    def __init__(self,offsets,forward,bias):
        super().__init__()
        for k,v,s in [('offsets',offsets,(360*181,3)),('forward_rgb',forward,(3,3,3)),('bias',bias,(3,3))]:
            t=torch.as_tensor(v,dtype=torch.float64).detach().clone()
            if tuple(t.shape)!=s or not t.isfinite().all():raise ValueError(k)
            self.register_buffer(k,t)
        if (torch.linalg.det(self.forward_rgb)<=0).any():raise ValueError('singular/reversing head')
    @classmethod
    def from_fit(cls,grid,config):
        d=json.loads(Path(config).read_bytes())
        if hashlib.sha256(Path(grid).read_bytes()).hexdigest()!=d['models']['supported']:
            raise ValueError('calibration does not match')
        sensors=d['sensors']['supported']
        if [v['camera'] for v in sensors]!=list(CAMS):raise ValueError('misordered sensors')
        with np.load(grid,allow_pickle=False) as f:
            return cls(f['grid'],[v['matrix'] for v in sensors],[v['bias'] for v in sensors])
    def delta(self,d):
        x,y,z=d.unbind(-1)
        u=(torch.rad2deg(torch.atan2(y,x))+180.)%360.
        t=(torch.rad2deg(torch.atan2(z,torch.hypot(x,y)))+90.).clamp(0.,180.)
        k=u.floor().long(); j=t.floor().long().clamp_max(179)
        du=(u-k)[...,None];dt=(t-j)[...,None]
        a=k%360+360*j; b=(k+1)%360+360*j
        v=self.offsets
        return (1-dt)*((1-du)*v[a]+du*v[b])+dt*((1-du)*v[a+360]+du*v[b+360])
    def forward(self,pack,source_dirs,camera_name):
        if 'display_rgb' in pack:raise ValueError('already calibrated')
        k=CAMS.index(camera_name)
        base=pack['render'];env=pack['env_rgb'];alpha=pack['alpha']
        if base.shape!=env.shape or base.ndim!=3 or base.shape[0]!=3:raise ValueError('RGB')
        if alpha.shape!=(1,*base.shape[1:]) or source_dirs.shape!=(*base.shape[1:],3):raise ValueError('shape')
        # Frozen, untouched S1 cube samples equal the exact initial neutral 0.5.
        active=(env.detach()!=.5).any(0)
        y=base.movedim(0,-1)+(1-alpha[0])[...,None]*active[...,None]*self.delta(source_dirs)
        display=y@self.forward_rgb[k]+self.bias[k]
        # Keep raw RGB, alpha, object IDs, features and depths in their own spaces.
        return {**pack,'display_rgb':display.movedim(-1,0)}

