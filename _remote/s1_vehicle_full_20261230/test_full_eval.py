#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Small CPU regression checks, independent of GPU and training jobs."""
import runpy,unittest
from pathlib import Path
f=runpy.run_path(str(Path(__file__).with_name('full_eval.py')))
np=f['np']
def record(i,c,x=0.):
    return dict(raw=i,camera=c,psnr=25.+x,ssim_y=.5+x/20,lpips=.4-x/20,ssim_centers=16)
def sample(i,c,a,p,x=0.):
    return dict(record(i,c,x),actor=a,pixels_480=p,pixels=4*p,xyxy=[0,0,96,96],
                crop_psnr=25.+x,crop_ssim_y=.55+x/20)
def entry(split,count,x=0.):
    return dict(status='PASS',schema=1,script=f['sha'](f['SRC']),protocol=f['PROTO'],inputs={},weights={},
        roster=['a3','a8','a18'],label=str(count),evidence={'training_views':count,'training_split':str(count)},
        available=len(split),images=[record(*k,x) for k in split],vehicles=[sample(4,f['CAMS'][0],'a3',128,x)])
class Check(unittest.TestCase):
    def test_split(self):
        a,h,t=map(f.get,('ALL','HELD','TRAIN'))
        self.assertEqual((len(a),len(h),len(t)),(597,117,480))
        self.assertEqual(set(a),set(t)|set(h))
        self.assertFalse(set(t)&set(h))
        self.assertIn((79,'CAM_FRONT_RIGHT'),h)
        self.assertIn((198,'CAM_FRONT_LEFT'),t)
    def test_average(self):
        c=f['CAMS'][0]
        q=[sample(4,c,'a3',128,2),sample(9,c,'a3',180,1),sample(4,c,'a8',140,0),sample(198,c,'a18',35,4)]
        d=f['group']([record(4,c),record(9,c),record(198,c)],q,['a3','a8','a18'])
        r=d['all_597']
        self.assertEqual(r['vehicle']['views']['psnr'],26.)
        self.assertEqual(r['vehicle']['equal_actors']['psnr'],25.75)
        self.assertEqual(r['vehicle']['absent'],['a18'])
        self.assertEqual(r['under128']['by_actor']['a18']['n'],1)
        self.assertEqual(d['historical_117']['missing'],115)
        self.assertIsNone(d['historical_480']['vehicle']['equal_actors']['lpips'])
    def test_pair(self):
        a=entry(f['ALL'],597,1)
        b=entry(f['HELD'],480)
        q=f['paired'](a,b)
        self.assertFalse(q['same_training_split'])
        self.assertEqual(q['historical_117_seen_in_training'],[True,False])
        self.assertEqual((q['available'],q['missing']),(117,480))
        d=q['gain']['all_597']
        self.assertAlmostEqual(d['whole']['psnr'],1.)
        self.assertAlmostEqual(d['vehicle']['equal_actors']['lpips'],.05)
        self.assertAlmostEqual(d['vehicle']['equal_actors']['ssim_y'],.05)
        b['vehicles'][0]['xyxy'][0]=1
        with self.assertRaises(AssertionError):
            f['paired'](a,b)
        b['vehicles'].clear()
        with self.assertRaises(AssertionError):
            f['paired'](a,b)
    def test_bad_prediction(self):
        c=f['CAMS'][0]
        k=(79,c)
        v=dict(raw=79,camera=c,native='a'*64,physical=True,legacy_front=False)
        m=dict(files={f['filename'](k):v})
        s={'rows':{k:dict(K=np.eye(3))}}
        f['validate_rows'](m,[k],s)
        for bad in [dict(legacy_front=True),dict(physical=False),dict(K=np.eye(3)),dict(raw=78),dict(native='x')]:
            with self.assertRaises(AssertionError):
                f['validate_rows'](dict(files={f['filename'](k):dict(v,**bad)}),[k],s)
        for bad in [dict(legacy_front=True),dict(physical=False),dict(corrected=True),dict(calibrated=True)]:
            with self.assertRaises(AssertionError):
                f['validate_rows'](dict(m,**bad),[k],s)
        with self.assertRaises(AssertionError):
            f['validate_rows'](m,f['ALL'],s)
    def test_optical_window(self):
        a=np.ones((24,24),bool)
        self.assertEqual(int(f['valid_ssim'](a).sum()),14**2)
        a[12,12]=False
        self.assertEqual(int(f['valid_ssim'](a).sum()),14**2-11**2)
        self.assertEqual(f['box'](np.array([959]),960),(864,960))
        self.assertEqual(f['box'](np.array([0]),960),(0,96))
    def test_json_labels(self):
        for bad in ('../old','/tmp/file','../tmp','.',''):
            with self.assertRaises(AssertionError):
                f['label'](bad)
    def test_inventory(self):
        p=f['OUT']/'inventory.json'
        if not p.is_file():
            self.skipTest('Run --check --write to create the inventory')
        q=f['read'](p)
        self.assertEqual(q['physical_gt_verified_at_even_pixels'],597)
        self.assertEqual(q['legacy_front_different'],199)
        self.assertEqual(q['support_sha'],'9ae9ac8684edffaad4f96b49b1838ffaa81572c03cd950ae0ead4a4507db84dc')
        self.assertEqual(q['small_vehicle_views']['historical_480']['a18'],2)
    def test_omni_reference(self):
        p=f['OUT']/'Omni40_117.json'
        if not p.is_file():
            self.skipTest('Run --omni117 --write to create a native reference')
        q=f['read'](p)
        self.assertEqual(q['evidence']['training_views'],597)
        self.assertEqual(q['summary']['historical_480']['available'],0)
        g=q['summary']['historical_117']
        self.assertEqual(g['vehicle']['views']['n'],377)
        self.assertEqual(g['vehicle']['equal_actors']['n'],15)
        self.assertAlmostEqual(g['whole']['psnr'],28.26235098,places=5)
        self.assertAlmostEqual(g['vehicle']['equal_actors']['lpips'],.13564445,places=5)
if __name__=='__main__':
    unittest.main(verbosity=2)

