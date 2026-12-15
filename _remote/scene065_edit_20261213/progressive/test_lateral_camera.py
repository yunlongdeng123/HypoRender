import unittest
import numpy as np
from lateral_camera import displacement,poses


class PoseTest(unittest.TestCase):
    def test_direction(self):
        s=np.array([[.6,0,.8,123],[.8,0,-.6,34],[0,1,0,17],[0,0,0,1.]])
        t=s.copy()
        t[0,3]+=.25
        np.testing.assert_allclose(displacement(s,t,[.25,0,0]),[.15,0,.2])

    def test_non_translation(self):
        for x in [np.diag([-1,1,1,1]),np.diag([1,2,1,1])]:
            with self.assertRaises(ValueError):displacement(x,x,[0,0,0])
        with self.assertRaises(ValueError):displacement(np.eye(4),np.eye(4),[.1,0,0])

    def test_time(self):
        rows=[]
        for i in range(121):
            t=np.eye(4)
            t[0,3]=i*.002
            rows.append(dict(raw=78+i,step=i,source_T=np.eye(4),target_T=t,ego_delta_m=t[:3,3]))
        x=poses(rows)
        self.assertEqual(x.shape,(62,12))
        np.testing.assert_allclose(x[:31,3],np.arange(31)*.008)
        self.assertEqual(x[31:,3].max(),0)
        rows[-1]["raw"]-=1
        with self.assertRaises(ValueError):poses(rows)
