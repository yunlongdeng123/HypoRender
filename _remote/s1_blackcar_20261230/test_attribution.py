"""CPU-only tests for attribution.py. Run with hyporender-cpu Python -IB."""
import runpy, unittest
from pathlib import Path
a=runpy.run_path(str(Path(__file__).with_name('attribution.py')))
np=a['np']

class TestAttribution(unittest.TestCase):
    def test_composite(self):
        # A front layer at .50, static .60 behind it and another .25 behind both.
        w,d=a['weights']([.85],[.50],[.30])
        np.testing.assert_allclose(w,[[.50,.30,.05,.15]],atol=1e-14)
        np.testing.assert_allclose(d,[.05],atol=1e-14)
        w,_=a['weights']([.99999988],[.9],[.1])
        assert w[0,2]==0
        with self.assertRaises(AssertionError):
            a['weights']([.8],[.6],[.5])
        with self.assertRaises(AssertionError):
            a['weights']([np.nan],[.6],[.1])

    def test_occlusion_and_missing_mask(self):
        x=np.array([.4,.5,.65,.99])
        r=a['depth_flags'](x,np.array([10.,10.,11.,9.]),np.full(4,10.))
        for name,b in [('weak',0),('hit',1),('far',2),('near',3)]:
            self.assertEqual(np.flatnonzero(r[name]).tolist(),[b])
        ray=dict(beam=np.array([71]),core=np.array([True]),valid=np.array([True]),ref=np.array([10.]),
                 proxy=np.array([[False,False]]),alpha=np.array([[.95,.5]]),
                 owner=np.array([[.15,.4]]),static=np.array([[.8,.1]]),
                 z=np.array([[10.,12.]]),solo_z=np.array([[10.,10.]]),solo_alpha=np.array([[1.,1.]]))
        x=a['summary'](a['pair'](ray,ray))
        self.assertEqual(x['proxy_both'],0)
        self.assertEqual(x['front']['mean']['a3'],.15)
        self.assertEqual(x['right']['mean']['static'],.8)
        self.assertIsNone(x['right']['deletion'])
        alt=a['summary'](a['pair'](ray,ray,1))
        self.assertEqual(alt['both_hit'],0)
        self.assertEqual(alt['solo_both_hit'],1)
        self.assertEqual(alt['front']['mean']['a3'],.4)
        with self.assertRaises(AssertionError):
            a['pair'](ray,dict(ray,beam=np.array([72])))

    def test_deletion_partition(self):
        ref=np.full((4,2),10.)
        alpha=np.array([[1,.5,.8,.2]]*2).T
        z=np.array([[10.,12.,8.,10.]]*2).T
        fields=a['depth_flags'](alpha,z,ref)
        d={'del_'+k:v for k,v in fields.items()}
        d.update(del_alpha=alpha,del_z=z,ref=ref,diff=np.zeros((4,2,3)),hit=np.ones((4,2),bool))
        rec=a['deletion'](d,0)
        self.assertEqual([rec[k] for k in ('at_original_depth','farther','nearer','low_coverage')],[1]*4)
        self.assertEqual(rec['covered'],3)
        self.assertEqual(rec['corrected_unchanged'],4)

    def test_frozen_scene(self):
        summary=a['run'](['U10','V10'])
        for tag,n,hit in [('U10',739,204),('V10',773,249)]:
            arm=summary['arm_results'][tag]
            self.assertEqual(arm['eligible']['both_hit'],n)
            sample=arm['frames']['079']
            self.assertEqual(sample['projected_pairs'],458)
            self.assertEqual(sample['primary']['beams'],313)
            self.assertEqual(sample['primary']['both_hit'],hit)
            self.assertEqual(sample['proxy_intersection']['beams'],309)
            self.assertEqual(sample['core']['beams'],299)
            self.assertIsNone(arm['frames']['074']['primary']['right']['deletion'])
            self.assertFalse(arm['frames']['099']['eligible'])
            for c in ('front','right'):
                d=sample['primary'][c]
                self.assertAlmostEqual(sum(d['mean'].values()),1,places=5)
                self.assertEqual(d['deletion']['at_original_depth'],0)
                self.assertEqual(d['deletion']['nearer'],0)
                self.assertEqual(d['deletion']['farther'],d['deletion']['covered'])
                self.assertEqual(d['deletion']['n'],313)

if __name__=='__main__':
    unittest.main()

