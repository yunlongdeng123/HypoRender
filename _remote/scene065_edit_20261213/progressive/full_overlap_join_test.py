"""Offline synthetic unit tests for the original selector and join01 adapter."""
from contextlib import nullcontext
from types import SimpleNamespace as Obj
from unittest.mock import patch
import unittest

import numpy as np

import full_overlap_join as j
import full_overlap_refine as original


def windows():
    return {s:([dict(raw=i,key=f"raw{i:03d}",step=i-s,timestamp_s=i/10,condition=s)
               for i in range(s,s+121)],
               [dict(key=f"raw{i:03d}",step=i-s,index=i-s,timestamp_s=i/10,path=(s,i),sha256="demo")
                for i in range(s,s+121)]) for s in (0,78)}


def raw(*alerts):
    return dict(sync_pass=not alerts,cameras=list(j.CAM),sync_failures=[
        dict(raw=i,issue="motion_matches_shifted_input",camera="front_right",lag=1) for i in alerts],
        limits=j.visual.LIMITS,timestamp_us=list(range(199)))


class TestJoin(unittest.TestCase):
    def choose(self,doc,best):
        a=j.core.tri_audit
        def pixel(path,_):
            s,i=path
            return np.full((5,6,3),abs(i-best) if s else 0,np.uint8)
        with patch.object(a,"checks",return_value=(None,None)), \
             patch.object(a,"Camera",side_effect=lambda *args:Obj(windows=windows())), \
             patch.object(a,"png",side_effect=pixel):
            return j.choice(None,Obj(bound=nullcontext),doc)

    def test_clean(self):
        self.assertEqual(self.choose(raw(),104),(99,{}))
        self.assertEqual(j.driver.VERSION,j.core.VERSION)
        self.assertEqual(original.VERSION,"overlap01")
        self.assertEqual(original.core.VERSION,"overlap01")

    def test_handover(self):
        for i,best in [(99,104),(97,92),(78,78),(119,120)]:
            doc=raw(i)
            cut,note=self.choose(doc,best)
            self.assertEqual(cut,best)
            out=raw()
            out.update(handover=note,first_of_second=cut,stream_stats={
                cam:dict(pts_checked=199,timing=dict(suspects=0)) for cam in j.CAM})
            self.assertTrue(j.tri_cut.valid(doc,out))
            self.assertFalse(j.tri_cut.valid(doc,dict(out,first_of_second=99)))
            w=windows()
            for t in range(199):
                start,cond,f=j.selected(w,t,cut)
                self.assertEqual(start,0 if t<cut else 78)
                self.assertEqual(cond,start)
                self.assertEqual(f["path"],(start,t))

    def test_ineligible(self):
        for problems in [(51,99),(98,99),(120,),(77,),(198,)]:
            with self.assertRaises(ValueError):
                self.choose(raw(*problems),104)
        doc=raw(99)
        doc["sync_failures"][0]["issue"]="camera_swap"
        with self.assertRaises(ValueError):
            self.choose(doc,104)
        with self.assertRaises(ValueError):
            self.choose(dict(raw(99),sync_pass=True),104)

    def test_wrong_raw(self):
        w=windows()
        w[0][1][99]["key"]="raw098"
        with self.assertRaises(ValueError):
            j.selected(w,99,104)

    def test_real_overlap_kernel(self):
        # Synthetic calibration puts the paired field in the leftmost 72 columns.
        pose=np.eye(4)
        a=dict(T_map_camera=pose,K=np.eye(3))
        k=np.eye(3)
        k[0,2]=760
        peer=dict(T_map_camera=pose,K=k)
        target=np.zeros((480,832,3),np.uint8)+85
        im=target.copy()
        im[:,:,0]+=30
        im[:,22:60:3]+=20
        z,stats=j.core.correct(a,[peer],np.zeros(target.shape[:2],np.uint8),target,im)
        baseline,_=original.core.correct(a,[peer],np.zeros(target.shape[:2],np.uint8),target,im)
        self.assertTrue(np.array_equal(z,baseline))
        self.assertTrue(np.array_equal(z[:,204:-204],im[:,204:-204]))
        self.assertFalse(np.array_equal(z[:,:72],im[:,:72]))
        self.assertFalse(np.array_equal(z[:,:72],target[:,:72]))
        self.assertGreater(stats["core_high_frequency_result"],0)


if __name__=="__main__":
    unittest.main()
