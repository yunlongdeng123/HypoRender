"""Local tests for joint01. Synthetic pixels only, no remote paths required."""
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch
import unittest

import numpy as np

import full_overlap_join as control
import full_overlap_joint as joint


class TestJoint(unittest.TestCase):
    def test_separate_release(self):
        self.assertEqual(control.VERSION,"join01")
        self.assertEqual(control.core.VERSION,"join01")
        self.assertEqual(joint.join.VERSION,"joint01")
        self.assertEqual(joint.core.VERSION,"joint01")

    def test_prior_pinning(self):
        with patch.object(Path,"exists",return_value=False):
            self.assertEqual(joint.prior("right10")[1],joint.SIGNED01)
            with patch.dict(joint.REQUEST,pole="full_pole02"):
                with self.assertRaises(ValueError):
                    joint.prior("right025")
                with patch.dict(joint.REQUEST,sha256="a"*64):
                    self.assertEqual(joint.prior("right025"),(joint.HERE/"full_pole02","a"*64))
        prior={"directory":"full_pole02","summary_sha256":"b"*64}
        with patch.object(Path,"exists",return_value=True),patch.object(joint,"read",return_value={"pole":prior}):
            self.assertEqual(joint.prior("right025")[1],"b"*64)
            with patch.dict(joint.REQUEST,pole="full_pole01"):
                with self.assertRaises(ValueError):
                    joint.prior("right025")

    def test_not_triggered_alternate_window(self):
        recam=np.full((5,4,3),33,np.uint8)
        c=Obj(scene=Obj(case="right10"),pole_doc={"rows":{99:dict(changed=0)}})
        y,mask=joint.pole_input(c,99,0,None,None,None,recam)
        self.assertIs(y,recam)
        self.assertIsNone(mask)

    def setUp(self):
        self.im=np.full((4,6,3),57,np.uint8)
        self.patched=self.im.copy()
        self.patched[1:3,2,:]=104
        self.owner=np.zeros(self.im.shape[:2],np.uint8)
        self.row=dict(raw=58,reason="corrected",changed=2,timestamp_us=500,camera_timestamp_s=5.,
                      owner_sha256="o",condition_sha256="c",source_sha256="s",original_sha256="r")
        pair=dict(raw=58,timestamp_us=500,exposure_s=5.,camera="front_left",condition={"sha256":"c"},
                  source={"sha256":"s"})
        self.c=Obj(scene=Obj(case="right025",timestamps={58:500}),
                   native={58:dict(raw=58,camera_timestamp_s=5.,files={"owner.png":"o"})},
                   windows={0:({58:pair},None)},pole_doc=dict(rows={58:self.row},code={}))

    def check_pixels(self,candidate,variant):
        detail=dict(changed=2,reason="corrected",owner_spill=0,exterior_spill=0)
        method=joint.pole.g
        if variant==2:
            import full_pole_clean as method
            self.c.pole_doc["code"]["full_pole_clean.py"]="pinned"
        with patch.object(joint.pole,"pixel",side_effect=[candidate,self.im]), \
             patch.object(joint,"read",return_value={"pole":{"fit":"synthetic"}}), \
             patch.object(joint.pole.g,"project",return_value=None), \
             patch.object(method,"correct",return_value=(self.patched,detail)) as replay:
            y,m=joint.pole_input(self.c,58,0,{"sha256":"r"},self.im,self.owner,self.im)
            replay.assert_called_once()
            self.assertTrue(np.array_equal(y,candidate))
            self.assertEqual(int(m.sum()),2)

    def test_frozen_replay(self):
        self.check_pixels(self.patched,1)
        self.check_pixels(self.patched,2)

    def test_bad_clock_or_wrong_source(self):
        for key,bad in [("raw",59),("timestamp_us",501),("original_sha256","x"),
                        ("source_sha256","x"),("condition_sha256","x"),("owner_sha256","x")]:
            with patch.dict(self.row,{key:bad}),self.assertRaises(ValueError):
                self.check_pixels(self.patched,1)

    def test_bad_pixels_or_dynamic_spill(self):
        wrong=self.patched.copy()
        wrong[1:3,2,:]=98
        with self.assertRaises(ValueError):
            self.check_pixels(wrong,1)
        self.owner[1,2]=1
        with self.assertRaises(ValueError):
            self.check_pixels(self.patched,1)


if __name__=="__main__":
    unittest.main()
