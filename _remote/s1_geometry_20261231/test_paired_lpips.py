"""Synthetic safety checks plus optional end-to-end replay against original rows."""
import sys,unittest,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from paired_lpips import evaluate
def row(i,c='L',v=4.,n=128):
    return dict(actor='x',raw=i,camera=c,speed_mps=v,pixels_480=n,region_hash='r',xyxy=[1,1,5,5],target_lpips=.2)
class Contract(unittest.TestCase):
    def test_boundary(self):
        g=[row(0),row(0,'F',n=127),row(1),row(1,'F'),row(2,v=None),row(3,v=3.99)]
        d=evaluate(g,g,g,front='F',side='L')
        self.assertIsNone(d['net_share'])
        self.assertIsNone(d['positive_share'])
        self.assertEqual([d['groups'][k]['n'] for k in ['all','motion','unpaired','paired','unknown_speed','slow']],[5,3,1,1,1,1])
    def test_cancellation(self):
        g=[row(0),row(1,'F')]
        a=[dict(g[0],target_lpips=.3),dict(g[1],target_lpips=.1)]
        d=evaluate(g,a,g,front='F',side='L')
        self.assertIsNone(d['net_share'])
        self.assertEqual(d['positive_share'],1.)
    def test_invalid(self):
        g=[row(0)]
        for bad in [[],g*2,[row(1)],[dict(row(0),region_hash='other')],[dict(row(0),xyxy=[1,1,4,5])],
                    [dict(row(0),target_lpips=float('nan'))],[row(0,n=200)]]:
            with self.assertRaises(ValueError):evaluate(g,bad,g)
    def test_replay(self):
        path=Path('/root/autodl-tmp/_wsjob')/HERE.name/'cohort/rows.json'
        if not path.is_file():self.skipTest('Requires on-host measurements')
        g=json.loads(path.read_bytes())
        model=lambda t:[dict(r,**r[t]) for r in g]
        m=json.loads((HERE/'cohort_summary.json').read_bytes())
        for t in ('S10','G10'):
            d=evaluate(g,model(t),model('Omni40'))
            self.assertEqual([d['groups'][k]['n'] for k in ['all','motion','unpaired','paired']],[2079,555,75,75])
            self.assertAlmostEqual(d['net_share'],m['share'][t]['net_fraction'],places=10)
            self.assertAlmostEqual(d['positive_share'],m['share'][t]['gross_fraction'],places=10)
if __name__=='__main__':unittest.main()
