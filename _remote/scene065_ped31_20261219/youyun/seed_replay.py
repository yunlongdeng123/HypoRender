"""Rebuild static rows from the migrated LiDAR, without CUDA kNN or training."""
import argparse
from pathlib import Path
import os
import json
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch
from scipy.spatial import cKDTree

from loader_cpu import R, JOB, spec, train, CpuFactories, loader, editable_models
import models
from scene.gaussian_model import GaussianModel
from utils.sh_utils import RGB2SH
from utils.graphics_utils import BasicPointCloud


class CPU(CpuFactories):
    @staticmethod
    def arange(*args, **kw):
        return torch.arange(*args, **dict(kw,device='cpu'))


class Rows(models.RoadStatic):
    def __init__(self,bank):
        self.bank=bank

    @property
    def get_xyz(self):
        return self._xyz

    def prune_points(self, drop):
        assert not self.optimizer.state
        for name in ('_xyz','_features_dc','_rotation','_scaling','research_uid','_sgcm_lineage_ids'):
            setattr(self,name,getattr(self,name)[~drop])
        # Native pruning updates the tensors inside existing optimizer groups.
        for group in self.optimizer.param_groups:
            group['params'][0]=getattr(self,group['name'])

    def groups(self):
        params=[dict(name=name,params=[getattr(self,name)]) for name in ('_xyz','_features_dc','_rotation','_scaling')]
        self.optimizer=NS(state={},param_groups=params)


def capture(self, pcd, scale):
    self._xyz=torch.from_numpy(pcd.points).float()
    self._features_dc=RGB2SH(torch.from_numpy(pcd.colors).float())[:,None,:]
    self._rotation=torch.zeros(len(self._xyz),4)
    self._scaling=torch.zeros(len(self._xyz),3)
    self.groups()


@torch.no_grad()
def run():
    assert spec.ROOT==JOB and not torch.cuda.is_initialized()
    key=spec.verify()
    args=train.OmegaConf.load(R/'config_C.json')
    assert args.random_init_point==args.dynamic_random_init_point==0
    train.guard.verify(spec.BASE)
    path=Path(args.source_path)
    mat=np.loadtxt(path/'transform_matrix.txt')
    def read(f):
        return loader.o3d.io.read_point_cloud(str(f))
    source=read(path/'points3d.ply')
    clouds=[read(f) for f in sorted(path.glob('points3d_dynamic_*.ply'))]
    assert len(clouds)==len(args.dynamic_actor_ids)
    world=np.asarray(source.points)
    actors=np.concatenate([np.asarray(c.points) for c in clouds])
    dist=cKDTree(actors).query(world,eps=0,k=1,distance_upper_bound=.1,workers=2)[0]
    mask=dist>=.1
    xyz=(np.pad(world[mask],((0,0),(0,1)),constant_values=1)@mat.T)[:,:3]
    times=np.asarray(source.normals)[mask,:1]
    assert not (np.rint((times+1.98)/.02).astype(int)%5==4).any()
    data=BasicPointCloud(xyz,np.zeros_like(xyz),None,times)
    with patch.object(editable_models,'torch',CPU()),patch.object(models,'torch',CPU()), \
         patch.object(GaussianModel,'create_from_pcd',capture),patch.object(models,'atomic') as receipt:
        rows=Rows(train.native.TrackBank(args))
        rows.create_from_pcd(data,1.)
        ids=receipt.call_args[0][1]['road_ids']
        assert ids==json.loads((spec.BASE/'evidence/road_initialization_latest.json').read_bytes())['road_ids']
    rows._sgcm_lineage_ids=rows.research_uid.clone()
    selection=train.apply_capture_mask(rows,args.capture_box_mask,args.capture_box_receipt)
    guard=train.guard.clean_static(rows,spec.BASE)
    color=train.road_color.clean_color(rows,spec.BASE)
    assert not rows.optimizer.state and not torch.cuda.is_initialized()
    return dict(binding=key,status='CPU_STATIC_ORDER_PASSED', scope='Remote source points and row operations, no CUDA kNN, no model fitting',
                static_ply=len(world),after_distance_filter=len(xyz),after_body_and_road=selection['rows_before'],
                max_xyz_error=selection['native_xyz_max_abs_error_model_units'],removed_vehicle=selection['removed'],
                removed_person=selection['rows_after']-len(rows.get_xyz),remaining=len(rows.get_xyz),
                surviving_lineage=guard['kept_lineage_sha256'],road_ids_exact=len(ids),color_corrections=color['updated'],
                zero_sh=color['zero_sh'],optimizer_updates=0)


if __name__=='__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or __debug__ is False:
        raise RuntimeError('CPU-only check with assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    target=parser.parse_args().output
    result=run()
    with target.open('x') as f:
        json.dump(result, f, indent=2)
    print(result)
