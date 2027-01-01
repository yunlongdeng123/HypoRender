"""No CUDA. Exercise admission, stop, replay, accounting and export checks in isolation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
if os.name=='nt':
    sys.modules.setdefault('fcntl',types.SimpleNamespace())
import scale as c


def record(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(c.dump(data))


def draws():
    return [dict(step=10401+i,raw=i,camera_name='CAM_FRONT',pose_timestamp=i*.02,
                 time_shift=None,loss=.18) for i in range(11)]


class Scale(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        n = Path(root.name).resolve()
        s = n/'scale25'
        s.mkdir()
        self.hw = {'boot':'test','gpu':'GPU-1'}
        patcher = patch.multiple(c,N=n,S=s,PILOT=s/'pilot',FIT=n/'fit1',H=n/'code',
                                 DECISION=n/'probe_v3/decision.json',RESULTS=n/'results.json')
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_non_overlapping_branches(self):
        self.assertEqual(c.plan('warm')[3],c.plan('15000')[3])
        self.assertEqual(c.plan('next')[3],c.plan('replay')[3])
        self.assertEqual(c.plan('replay')[2].name,'replay10400')
        self.assertTrue(c.plan('next')[3].is_relative_to(c.PILOT))
        self.assertEqual(sum(b-a for a,b in c.FORMAL.values()),15000)
        for name in c.FORMAL:
            first,stop,out,parent = c.plan(name)
            self.assertEqual(parent,c.ck(c.FIT/str(first),first))
            self.assertTrue(out.is_relative_to(c.FIT))
            self.assertFalse(parent.is_relative_to(c.PILOT))
        with self.assertRaises(KeyError):
            c.plan('25001')

    def test_review_binding(self):
        record(c.RESULTS,{'sample':75})
        doc = dict(decision='scale_to_25000',checkpoint=c.G10,
                   evidence=str(c.RESULTS),evidence_sha256=c.sha(c.RESULTS))
        record(c.DECISION,doc)
        self.assertEqual(c.checked_decision(),c.sha(c.DECISION))
        for key in doc:
            record(c.DECISION,dict(doc,**{key:'wrong'}))
            with self.assertRaises(RuntimeError):
                c.checked_decision()
        record(c.DECISION,doc)
        record(c.RESULTS,{'sample':74})
        with self.assertRaises(RuntimeError):
            c.checked_decision()

    def test_stop_and_legacy_marker(self):
        old = c.N/'PAUSE_AFTER_STAGE'
        old.write_text('10K reviewed')
        with patch.object(c,'PAUSE',c.sha(old)):
            c.no_hold()
            new = c.S/'PAUSE_AFTER_STAGE'
            new.touch()
            with self.assertRaises(RuntimeError):
                c.no_hold()
            new.unlink()
            old.write_text('new stop')
            with self.assertRaises(RuntimeError):
                c.no_hold()

    def test_replay_policy(self):
        actual = c.compare_replay(draws(),draws())
        self.assertEqual(actual,dict(identical_draws=11,max_abs_loss_error=0))
        for key,value in (('loss',.18012),('loss',float('nan')),('raw',199),
                          ('camera_name','CAM_FRONT_RIGHT'),('time_shift',.001),('step',10500)):
            changed = draws()
            changed[0][key] = value
            with self.assertRaises(RuntimeError):
                c.compare_replay(draws(),changed)

    def pilot(self):
        for name,(first,stop) in c.TRIAL.items():
            log = c.plan(name)[2]/'steps.jsonl'
            log.parent.mkdir(parents=True,exist_ok=True)
            log.write_text(''.join(c.dump(r)+'\n' for r in draws()))
            record(c.S/(name+'.json'),dict(log=c.sha(log),restore='exact',start=first,stop=stop,
                   parent=c.G10 if name=='warm' else 'warm',checkpoint_sha256=name,
                   cuda_seconds=stop-first))
        record(c.S/'preview.json',dict(checkpoint='next',views=18,status='PASS',updates=0,
                                     step=10600,preview=[dict(digest=i) for i in range(18)]))
        return c.pilot_proof(self.hw)

    def test_smoke_accounting_and_tamper(self):
        proof = self.pilot()
        self.assertEqual(proof['cuda_seconds'],600)
        self.assertEqual(proof['replay_cuda_seconds'],11)
        self.assertEqual(proof['counted_updates'],0)
        for name, field, value in (('preview','views',17),('preview','updates',1),
                                   ('warm','cuda_seconds',399),('next','restore','skipped'),
                                   ('replay','log','wrong')):
            path = c.S/(name+'.json')
            doc = c.read(path)
            record(path,dict(doc,**{field:value}))
            with self.assertRaises(RuntimeError):
                c.pilot_proof(self.hw)
            record(path,doc)

    def test_prevent_unverified_continuation(self):
        proof = self.pilot()
        record(c.S/'plan.json',dict(hardware=self.hw))
        record(c.S/'controller.json',dict(pid=os.getppid()))
        parent = c.plan('15000')[3]
        record(parent.with_suffix('.pt.json'),dict(sha256=c.G10))
        with patch.object(c,'hardware',return_value=self.hw), patch.object(c,'no_hold'):
            with self.assertRaises(FileNotFoundError):
                c.admission('15000')
            record(c.S/'pilot_pass.json',proof)
            self.assertEqual(c.admission('15000'),c.G10)
            with self.assertRaises(RuntimeError):
                c.admission('25000')
            record(c.S/'controller.json',dict(pid=-1))
            with self.assertRaises(RuntimeError):
                c.admission('15000')

    def test_protect_incomplete_attempt(self):
        c.plan('15000')[2].mkdir(parents=True)
        with patch.object(c,'launch') as launch:
            with self.assertRaises(RuntimeError):
                c.train('15000')
            launch.assert_not_called()

    def test_export_and_corruption(self):
        proof = self.pilot()
        files = {}
        for i in range(597):
            p = c.N/'F25'/f'{i}.png'
            record(p,dict(i=i))
            files[p.name] = dict(native=c.sha(p))
        record(c.N/'F25/manifest.json',dict(files=files,checkpoint='new',views=597,
               step=25000,optimizer_updates=0,training_split='all_597'))
        record(c.N/'F25_contributions.json',dict(rows=list(range(597)),views=597,
               updates=0,checkpoint='new'))
        record(c.S/'F25.json',dict(manifest=c.sha(c.N/'F25/manifest.json'),step=25000,
               dense=c.sha(c.N/'F25_contributions.json'),actors=list(range(16)),tag='F25',
               views=597,checkpoint='new',status='PASS',updates=0,smoke=False))
        meta = dict(complete=True,updates=25000,views=597,stages={
            name:dict(cuda_seconds=5000,checkpoint_sha256='new') for name in c.FORMAL})
        with patch.dict(sys.modules,{'check_steps':types.SimpleNamespace(check=lambda *a,**kw:meta)}), \
             patch.object(c,'idle'), patch.object(c,'no_hold'), patch.object(c,'hardware',return_value=self.hw):
            c.final(self.hw)
            done = c.read(c.S/'done.json')
            self.assertEqual(done['status'],'GPU_COMPLETE')
            self.assertEqual(done['pilot'],proof)
            self.assertEqual(done['extension_cuda_seconds'],15000)
            record(p,{'corrupt':True})
            with self.assertRaises(RuntimeError):
                c.final(self.hw)

    def test_old_receipt_immutable(self):
        target = c.S/'plan.json'
        c.store(target,{'a':1})
        with self.assertRaises(RuntimeError):
            c.store(target,{'a':2})
        self.assertEqual(c.read(target),{'a':1})
        with self.assertRaises(RuntimeError):
            c.store(c.N/'old.json',{})


if __name__=='__main__':
    unittest.main()
