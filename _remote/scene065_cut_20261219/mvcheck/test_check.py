"""CPU regressions for calibration, occlusion and preservation."""
import unittest
import numpy as np
from check import H,B,refine,exclusions
from depth import check_pair

def probe(turn=0.):
    rng=np.random.default_rng(123)
    rgb=rng.integers(40,180,(H,B,3),dtype='uint8')
    T=np.eye(4)
    c,s=np.cos(turn),np.sin(turn)
    T[:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]]
    boxes=dict(a17=[200,150,360,296],a3=[443,180,477,210])
    return dict(K=np.array([[520.,0,240],[0,520,160],[0,0,1]]),T=T,region=exclusions(boxes),
                owner_boxes=boxes,owner=np.zeros((H,B),'uint8'),dynamic=np.zeros((H,B),'f'),
                depth=10*np.ones((H,B),'f'),base=rgb,image=rgb+10,fixed=rgb)

class TestAudit(unittest.TestCase):
    def test_no_output_drift(self):
        a,b=probe(),probe(.78)
        a['image']=a['base'].copy()
        out,n=refine(a,[b])
        self.assertTrue(np.array_equal(out,a['image']))
        self.assertEqual(n,0)

    def test_does_not_import_other_camera(self):
        a,b=probe(),probe(.78)
        out,n=refine(a,[b])
        b['image'].fill(0)
        b['base'].fill(0)
        again,_=refine(a,[b])
        self.assertTrue(np.array_equal(out,again))
        self.assertGreater(n,0)
        self.assertTrue(np.array_equal(out[:,:-100],a['image'][:,:-100]))
        self.assertTrue(np.array_equal(out[a['region']!=0],a['image'][a['region']!=0]))

    def test_occlusions_removed(self):
        a,b=probe(),probe()
        b['image']=b['base']
        r=check_pair(a,b)
        self.assertLess(r['roundtrip_p95_px'],1.e-3)
        self.assertAlmostEqual(r['static']['before'],10.)
        self.assertAlmostEqual(r['static']['after'],0.)
        b['depth'][:,:120]=5.
        b['owner'][:,120:180]=18
        b['dynamic'][:,180:240]=.1
        z=check_pair(a,b)
        self.assertLess(z['consistent_depth'],z['proposed'])
        self.assertLess(z['owner_accepted'],z['consistent_depth'])
        self.assertLess(z['static']['n'],z['owner_accepted'])
        self.assertEqual(z['co_visible_a17'],0)
        b['depth'].fill(2.)
        self.assertEqual(check_pair(a,b)['static']['n'],0)

if __name__=='__main__':
    unittest.main()
