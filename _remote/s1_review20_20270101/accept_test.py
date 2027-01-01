"""Fast contract tests. The real LPIPS replay lives in accept.py --preflight."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accept as a


class EvidenceChecks(unittest.TestCase):
    def setUp(self):
        ck = '01' * 32
        path = str(a.N / 'fit1/20000/complete_020000.pt')
        self.base = dict(code='code', pins='pins', runtime='runtime', script='script',
                         views_path='path', views_sha='hash', cameras=['L', 'F', 'R'],
                         files={'x': {'rgb': 'old'}})
        self.manifest = dict(self.base, status='PASS', step=20000, tag='F20', views=597,
                             training_views=597, checkpoint_path=path, checkpoint=ck,
                             physical=True, legacy_front=False, training_split='all_597',
                             calibrated=False, corrected=False, optimizer_updates=0,
                             resolution=[960, 640], files={'x': {'rgb': 'new'}})
        self.pins = dict(manifest='manifest', dense='dense', proof='proof')
        self.proof = dict(status='PASS', step=20000, tag='F20', views=597, checkpoint=ck,
                          updates=0, smoke=False, manifest='manifest', dense='dense', checkpoint_path=path)
        self.done = dict(status='GPU_COMPLETE', step=20000, checkpoint=ck, manifest='manifest',
                         proof='proof')

    def check(self):
        a.bindings(self.manifest, self.base, self.proof, self.done, self.pins)

    def test_valid_receipt(self):
        self.check()

    def test_wrong_commitments(self):
        for doc, key, value in [(self.done, 'proof', 'wrong'), (self.manifest, 'step', 10000),
                                (self.proof, 'updates', 1), (self.manifest, 'views', 117),
                                (self.manifest, 'checkpoint', a.G10), (self.proof, 'smoke', 0),
                                (self.manifest, 'files', self.base['files']),
                                (self.manifest, 'corrected', True), (self.base, 'code', 'changed')]:
            with self.subTest(key=key), patch.dict(doc, {key: value}):
                with self.assertRaises(AssertionError):
                    self.check()

    def test_write_once(self):
        with tempfile.TemporaryDirectory() as d, patch.object(a, 'OUT', Path(d).resolve()), patch.object(a, 'room'):
            name = 'evidence.json'
            proof = {'checkpoint': 'a'}
            digest = a.dump(name, proof, False)
            self.assertEqual(a.dump(name, proof, True), digest)
            with self.assertRaises(AssertionError):
                a.dump(name, {'checkpoint': 'b'}, False)
            with self.assertRaises(AssertionError):
                a.dump('../forbidden.json', proof, False)
            self.assertEqual(json.loads((a.OUT/name).read_bytes()), proof)


if __name__ == '__main__':
    unittest.main()
