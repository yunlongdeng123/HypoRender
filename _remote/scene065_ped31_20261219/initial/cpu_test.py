"""CPU-only synthetic tensor ABI tests. The real-scene checks are separate."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import guard as g
import road_color as rc


class Fixture:
    def __init__(self, xyz, ids):
        self.get_xyz = torch.tensor(xyz)
        self._features_dc = torch.nn.Parameter(torch.zeros(len(xyz),1,3))
        self._features_rest = torch.nn.Parameter(torch.arange(len(xyz)*6).reshape(len(xyz),2,3).float())
        self.research_uid = torch.tensor(ids)
        self._sgcm_lineage_ids = self.research_uid.clone()
        self.surgery = None
        self.optimizer = SimpleNamespace(state={})

    def prune_points(self,reject):
        for name in ('get_xyz','_features_dc','_features_rest','research_uid','_sgcm_lineage_ids'):
            v = getattr(self,name)
            val = v[~reject]
            setattr(self,name,torch.nn.Parameter(val) if isinstance(v,torch.nn.Parameter) else val)


class TestContract(unittest.TestCase):
    def test_step_zero(self):
        ids = np.arange(12,dtype=np.int64)*3
        xyz = np.arange(36,dtype=np.float32).reshape(-1,3)
        reject = np.isin(ids,[3,9])
        model = Fixture(xyz,ids)
        stats = dict(after=int((~reject).sum()),kept_lineage_sha256=g._sha(ids[~reject]))
        root = g.OLD.resolve()
        with patch.object(g,'_active_root',root), patch.object(g,'_read',return_value=dict(root=str(root),static=stats)), \
             patch.object(g,'seed_mask',return_value=(xyz,ids,reject,stats)):
            g.clean_static(model,root)
            with self.assertRaises(ValueError):
                g.clean_static(model,root)
        self.assertTrue(np.array_equal(model.get_xyz,xyz[~reject]))
        keep = model._features_rest.clone()
        before = np.zeros((4,3),np.float32)
        after = before.copy()
        after[[0,3]] = [0.2,-.4,.5]
        plan = (stats,xyz[-4:],np.array([0,3]),before,after,{})
        with patch.object(rc,'plan',return_value=plan):
            model.optimizer.state['x'] = 1
            with self.assertRaises(ValueError):
                rc.clean_color(model,root)
            model.optimizer.state.clear()
            rc.clean_color(model,root)
            with self.assertRaises(ValueError):
                rc.clean_color(model,root)
        self.assertTrue(torch.equal(keep,model._features_rest))
        self.assertTrue(np.array_equal(g._array(model._features_dc[-4:,0]),after))
        self.assertTrue(np.all(g._array(model._features_dc[:-4])==0))
        self.assertTrue(np.array_equal(model.get_xyz,xyz[~reject]))
        self.assertTrue(model._features_dc.requires_grad)

    def test_foreground(self):
        box = dict(xyz=[0,0,12],track_id=g.TRACK,rotation=np.eye(3),type=2,dimensions=[1.,.6,1.7])
        objects = {g.TRACK:box}
        geometry = (np.eye(4),1.,{51:(0,objects)})
        labels = np.zeros((320,480),np.uint8)
        labels[160,240]=10
        z = torch.zeros(1,320,480)
        z[0,160,238] = 5.
        cam = SimpleNamespace(world_view_transform=torch.eye(4),camera_name='CAM_FRONT',raw=51,
            timestamp=(51-99)*.02, fx=400,fy=400,cx=240,cy=160,pts_depth=z,objects=labels)
        with patch.object(g,'geometry',return_value=geometry):
            m = g.protect(51,cam)
            self.assertGreater(m.sum(),0)
            self.assertFalse(m[160,240] or m[160,238])
            with self.assertRaises(ValueError):
                g.protect(54,cam)
            objects['front'] = dict(xyz=[0.,0.,5.],track_id='front',type=1,dimensions=[4.,2.,1.8],yaw=0.)
            self.assertFalse(g.protect(51,cam).any())
            objects['front']['xyz'][2] = 25.
            self.assertTrue(np.array_equal(m,g.protect(51,cam)))


if __name__=='__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestContract))
    if not result.wasSuccessful():
        raise SystemExit(1)
    receipt = dict(status='SYNTHETIC_TORCH_ABI_ONLY',torch=torch.__version__, tests=result.testsRun,
                   sha256={k:g.digest(g.HERE/k) for k in ('cpu_test.py','guard.py','road_color.py')})
    with (g.HERE/'cpu_test.json').open('x') as f:
        json.dump(receipt,f,indent=2)
