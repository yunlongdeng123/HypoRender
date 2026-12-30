"""CPU replay of the blocked historical adapter. No real optimizer, subprocess or device."""
from pathlib import Path
import sys,os,runpy,unittest,tempfile,copy
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import preflight as gate
sys.path.insert(0,str(gate.CODE))
import child597,sequence,history_binding
os.environ['CUDA_VISIBLE_DEVICES']=''
class TestBoundData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current=gate.decision()
    def test_recomputed_block(self):
        self.assertEqual(self.current,gate.read(gate.OUT))
        self.assertEqual(self.current['status'],'BLOCK')
        blocks={v['code'] for v in self.current['findings'] if v['severity']=='block'}
        self.assertTrue({'LEGACY_PROJECTED_ID_ORDER','CROSS_CAMERA_ID','VISIBLE_WITHOUT_LABEL','CORE_OTHER_TRACK'}<=blocks)
    def test_incomplete_data(self):
        with tempfile.TemporaryDirectory(dir=gate.M) as scratch:
            absent=Path(scratch)/'missing.json'
            with patch.object(gate,'OUT',absent):
                with self.assertRaises(gate.iq.QualityError):gate.ready('absent')
                d=dict(self.current,status='PASS')
                absent.write_text(gate.json.dumps(d))
                with patch.object(gate,'decision',return_value=self.current):
                    with self.assertRaises(gate.iq.QualityError):gate.ready('forged')
                clean=dict(d,findings=[])
                absent.write_text(gate.json.dumps(clean))
                (Path(scratch)/'PAUSE_AFTER_STAGE').touch()
                with patch.object(gate,'F',Path(scratch)),patch.object(gate,'decision',return_value=clean):
                    with self.assertRaisesRegex(gate.iq.QualityError,'pause'):gate.ready('paused')
    def test_staging_and_launchers(self):
        # Use dummy arguments. Even if the gate regresses, no stage can be started.
        pwd=os.getcwd()
        try:
            os.chdir(gate.CODE)
            with patch('os.execv',side_effect=AssertionError),patch('subprocess.Popen',side_effect=AssertionError),patch.object(sequence,'J',None):
                for title,call,args in (
                    ('data-promotion',lambda:runpy.run_path(str(gate.CODE/'test_data_all.py'),run_name='__main__'),['--write']),
                    ('training-queue',sequence.main,['q999','pilot999','fit999','pilot']),
                    ('training-queue',sequence.main,['q999','pilot999','fit999','25000']),
                    ('stage-10000',lambda:sequence.stage(None,None,'10000'),[]),
                    ('initialization-or-training',child597.main,['--invalid']),
                    ('optimizer',lambda:child597.execute(None,None,None,None,None,None),[])):
                    with self.subTest(title=title),patch.object(sys,'argv',['test',*args]):
                        with self.assertRaisesRegex(gate.iq.QualityError,title+' blocked'):call()
        finally:os.chdir(pwd)
    def test_history_rejects_any_other_change(self):
        pins=child597.pins()
        history_binding.verify_read_only(pins)
        bad=copy.deepcopy(pins)
        bad['files'][str(gate.CODE/'data_all.py')]='0'*64
        with self.assertRaises(RuntimeError):history_binding.verify_read_only(bad)
if __name__=='__main__':unittest.main()
