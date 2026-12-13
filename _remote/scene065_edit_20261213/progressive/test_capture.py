"""Physical request and recovery guards. No raster, weights or GPU job."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from test_a3_reference import capture as runner
import ready

class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans=ready.load()
        cls.frames=json.loads(gzip.decompress((ready.adapter.DATA/"physics/map_tracks.json.gz").read_bytes()))["frames"]
        cls.track=ready.read(ready.HERE.parent/"candidates.json")["aliases"]["a9"]

    def test_all_poses(self):
        result=ready.motion(self.plans,self.frames,self.track)
        self.assertEqual(len(result),10)
        self.assertEqual(set(result.values()),{68,75,188,199})
        for case in result:
            for i in range(199):
                op=ready.edit(self.plans,case,i)
                self.assertLessEqual(sum((any(op["ego_delta"]),any(op["a9_delta"]),bool(op["delete"]))),1)
        self.assertEqual(sum(map(len,ready.schedule().values()))*3,225)

    def test_reject_retimed_or_compound(self):
        for case,field,bad in (("right05","ego_delta_map_m",[0.,0.,0.]),
                               ("delete_a3","a3_active",True),
                               ("creep05","ego_delta_map_m",[1.,0.,0.]),
                               ("stop_forward10","timestamp_us",0)):
            d=copy.deepcopy(self.plans)
            d[case][58][field]=bad
            with self.subTest(case=case),self.assertRaises(ValueError):
                ready.motion(d,self.frames,self.track)

    def test_unreviewed_full_or_reused_path(self):
        for name in ("../another","x/y","foo.bar",""):
            with self.assertRaises(ValueError):
                runner.path_for(name)
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/"binding.json"
            runner.immutable(marker,{"case":"creep05"})
            with self.assertRaises(ValueError):
                runner.immutable(marker,{"case":"creep10"})

    def test_sparse_capture_and_resume(self):
        class Engine:
            def render(self,i,k,*,layers=False,ego_delta=(0.,0.,0.),a9_delta=(0.,0.,0.),delete=None):
                pose=np.eye(4)
                pose[:3,3]=ego_delta
                owner=np.zeros((4,4),np.uint8)
                owner[1,1]=10
                return dict(rgb=np.full((4,4,3),i+k+int(any(a9_delta)),np.uint8),
                            alpha=np.ones((4,4)),depth=np.ones((4,4)),owner=owner,
                            timestamp=.1*i,K=np.eye(3),T_map_camera=pose,shadow=np.zeros(1),
                            gold_max_error=0,checkpoint=ready.MODEL)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"ready.json").write_text("{}")
            with patch.object(runner,"CHECKS",root):
                runner.immutable(root/"binding.json",dict(case="creep05",probe=True,
                                 ready=runner.sha(root/"ready.json")))
                fn=lambda:runner.capture(Engine(),root,self.plans,"creep05",True)
                fn()
                before=runner.manifest(root,"creep05",True)
                fn()
                self.assertEqual(runner.manifest(root,"creep05",True),before)
                with self.assertRaises(ValueError):
                    runner.manifest(root,"creep05",False)
                (root/"native/creep05/front/raw145/native.png").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    fn()

if __name__=="__main__":
    unittest.main()
