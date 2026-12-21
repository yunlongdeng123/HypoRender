"""CPU only. The reference set comes from the four-moment pilot and is read-only."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import qwen_resident as r


class TestResident(unittest.TestCase):
    def test_coverage(self):
        refs=r.references()
        self.assertEqual(len(refs),3)
        device={'gpu':'cpu-only-fixture','boot':'test'}
        checks=[r.compare(b,b) for b in refs]
        self.assertEqual(sum(v['bytes'] for v in checks),3*832*480*4)
        probe=dict(passed=True,rows=refs,comparison=checks,identity=r.control(device)[0])
        self.assertTrue(r.validate(probe,device))
        self.assertFalse(r.validate(dict(probe,passed=False),device))
        with self.assertRaises(ValueError):
            r.validate(dict(probe,rows=refs[:2]),device)
        with self.assertRaises(ValueError):
            r.validate(probe,dict(device,boot='changed'))
        with self.assertRaises(ValueError):
            r.compare(refs[0],refs[1])

    def test_rgba_and_rgb(self):
        native=r.references()[0]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'single_alpha_test.png'
            with Image.open(native['rgba']) as image:
                rgba=image.copy()
            rr,g,b,a=rgba.getpixel((3,5))
            rgba.putpixel((3,5),(rr,g,b,a^1))
            rgba.save(path)
            changed=dict(native,rgba=str(path),rgba_sha256=r.sha(path))
            self.assertFalse(r.compare(native,changed)['equal'])
            with self.assertRaises(ValueError):
                r.compare(native,dict(changed,rgba_sha256='invalid'))
            with Image.open(native['frame_path']) as im:
                rgb=im.copy()
            rgb.putpixel((3,5),(rr^1,g,b))
            rgb.save(path)
            other=dict(native,frame_path=str(path),frame_sha256=r.sha(path),frame_rgb_sha256=r.digest(rgb.tobytes()))
            self.assertFalse(r.compare(native,other)['equal'])

    def test_bad_arm(self):
        with patch.object(r.f,'hardware',side_effect=AssertionError('must not query GPU')):
            for phase in ('probe','clip','all','smoke','formal'):
                with self.assertRaisesRegex(ValueError,'Pass the input SHA'):
                    r.run(SimpleNamespace(stage=phase,run_gpu_for_input_sha256=''))


if __name__=='__main__':
    unittest.main()
