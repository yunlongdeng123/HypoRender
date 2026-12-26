"""Opt-in RGB sidecar for a frozen renderer, with a calibration-only autograd path.

The calibration grid lives in the *source* world. The scene optimizer never
owns the grid or the cameras' 3x4 matrices. Raw, geometric and semantic fields
are preserved. Use display_rgb only for image export or photometric objectives.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .capture import CAMS, TRAIN, PAIRS, SAMPLES, VIEWS_SHA, sha, read


class Appearance(nn.Module):
    def __init__(self, root, checkpoint, *, trainable=False):
        super().__init__()
        root = Path(root)
        fit = read(root/'fit.json')
        if checkpoint != fit['checkpoint'] or fit['views_sha'] != VIEWS_SHA:
            raise ValueError('checkpoint or physical-rig mismatch')
        if tuple(fit['training']) != TRAIN or tuple(fit['pairs'])!=PAIRS or tuple(fit['samples'])!=SAMPLES:
            raise ValueError('training split mismatch')
        path = root/'supported.npz'
        if sha(path) != fit['models']['supported']:
            raise ValueError('calibration digest mismatch')
        self.checkpoint = checkpoint
        with np.load(path, allow_pickle=False) as v:
            for key, shape in [('grid',(65160,3)),('response',(3,4,3))]:
                t = torch.from_numpy(v[key])
                if t.shape != shape or not torch.isfinite(t).all():
                    raise ValueError(key)
                if trainable:
                    self.register_parameter(key,nn.Parameter(t))
                else:
                    self.register_buffer(key,t)
        if (torch.linalg.det(self.response[:,:3])<=0).any():
            raise ValueError('singular or reversing color transform')

    def delta(self, source_dirs):
        x,y,z = source_dirs.unbind(-1)
        u = (torch.rad2deg(torch.atan2(y,x))+180.)%360.
        t = (torch.rad2deg(torch.atan2(z,torch.hypot(x,y)))+90.).clamp(0.,180.)
        k = u.floor().long()
        j = t.floor().long().clamp_max(179)
        du,dt = (u-k)[...,None],(t-j)[...,None]
        a,b = k%360+360*j,(k+1)%360+360*j
        v = self.grid
        return (1-dt)*((1-du)*v[a]+du*v[b])+dt*((1-du)*v[a+360]+du*v[b+360])

    def forward(self, package, source_dirs, camera_name, *, enabled=True, scene_grad=False):
        """source_dirs is H x W x 3 and must correspond to the environment sample."""
        if not enabled:
            return package
        if 'display_rgb' in package:
            raise ValueError('duplicate calibration')
        k = CAMS.index(camera_name)
        base,env,alpha = (package[key] for key in ('render','env_rgb','alpha'))
        if base.ndim!=3 or base.shape[0]!=3 or env.shape!=base.shape or alpha.shape!=(1,*base.shape[1:]):
            raise ValueError('expected CHW RGB and 1HW opacity')
        if source_dirs.shape != (*base.shape[1:],3):
            raise ValueError('ray/image dimensions differ')
        if not scene_grad:
            base,alpha = base.detach(),alpha.detach()
        if self.grid.device != base.device:
            raise ValueError('move calibration to renderer device before use')
        active = (env.detach()!=.5).any(0)
        t = (1-alpha[0])*active
        d = self.delta(source_dirs.detach().to(self.grid))
        x = base.movedim(0,-1).to(d) + t[...,None]*d
        head = self.response[k]
        y = (x-.5) @ head[:3] + head[3] + .5
        return {**package,'display_rgb':y.movedim(-1,0)}

    def render(self,b,camera,*,enabled=True,training=False,scene_grad=False,**kwargs):
        """Use one ray draw for both S1 environmental color and shared correction.

        Retains S1 edit, deletion and auxiliary render options. Call only on
        physical pinhole cameras. A custom camera uses its actual ray generator.
        """
        if not enabled:
            return b.render(camera,training=training,**kwargs)
        if camera.legacy_front or 'env_rgb' in kwargs:
            raise ValueError('requires a physical camera and a fresh shared ray sample')
        dirs = camera.get_world_directions(training).permute(1,2,0)
        env = b.env(dirs).permute(2,0,1)
        p = b.render(camera,training=training,env_rgb=env,**kwargs)
        pv = b.scene.inner.physical_views
        rot = np.asarray(pv.transform)[:3,:3] / float(pv.scale)
        inv = torch.as_tensor(np.linalg.inv(rot),device=dirs.device,dtype=self.grid.dtype)
        source_dirs = dirs.to(inv) @ inv.T
        return self(p,source_dirs,camera.camera_name,scene_grad=scene_grad)

    def training_terms(self,output,raw,camera_name,target,valid,sky):
        """One training view's contribution to the calibrated sum-of-squares loss.

        Use rectified training RGB in [0,1], full valid mask, and sky semantic ID 10.
        Add prior() once per full dataset, independent of the mini-batch partition.
        """
        if raw not in TRAIN:
            raise ValueError('held-out or unknown timestamp')
        k = CAMS.index(camera_name)
        rgb = output['display_rgb']
        if rgb.shape!=(3,320,480) or rgb.shape!=target.shape or sky.shape!=(320,480) or valid.shape!=sky.shape:
            raise ValueError('calibration requires native H=320 W=480')
        valid,sky = valid.detach().bool(),sky.detach().bool()
        # Match the erosion applied before generating calibration sufficient statistics.
        mask = (valid & sky)[None,None].to(rgb)
        interior = -F.max_pool2d(-F.pad(mask,(6,6,1,1)),(3,13),stride=1)[0,0] > .5
        row = slice((raw//4)%4,None,4)
        col = slice(raw%4,None,4)
        err = (rgb-target.detach().to(rgb))[:,row,col]
        pix = err[:,valid[row,col]].square().sum()
        pair = interior[row,6+raw%4:474:4]
        grad = (err[:,:,3:]-err[:,:,:-3])[:,pair].square().sum()
        return pix,grad*(SAMPLES[k]/(2*PAIRS[k]))

    def prior(self):
        target = torch.eye(4,3,device=self.response.device,dtype=self.response.dtype)
        counts = self.response.new_tensor(SAMPLES)
        return self.grid.square().sum() + .005 * (((self.response-target)**2).sum((1,2))*counts).sum()

