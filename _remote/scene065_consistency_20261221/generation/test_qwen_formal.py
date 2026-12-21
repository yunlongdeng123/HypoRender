"""CPU-only contracts. Test stand-ins are isolated from the live job and never published."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image,ImageOps
import qwen_formal as q
from qwen_formal_engine import rgba_record,evaluate,vae_sha


class TestFormal(unittest.TestCase):
    def test_review_order(self):
        with tempfile.TemporaryDirectory() as d,patch.object(q,'OUT',Path(d)):
            with self.assertRaises(FileNotFoundError):
                q.reviews()
            for stage in ('four','clip'):
                q.save(q.OUT/stage/'inputs.json',dict(rows=[]))
                output=q.OUT/stage/'outputs.json'
                q.save(output,dict(stage=stage,input_sha256=q.sha(output.with_name('inputs.json')),
                      assets_sha256=q.sha(q.ASSETS),review_sha256=None,rows=[]))
                q.save(q.OUT/stage/'review.json',dict(outputs_sha256=q.sha(output),verdict='fail',
                      approved_cameras=list(q.CAMS),reviewer='unit',notes='negative fixture'))
            with self.assertRaisesRegex(ValueError,'Review failed'):
                q.reviews()

    def test_frame_restart(self):
        with tempfile.TemporaryDirectory() as d,patch.object(q,'OUT',Path(d)):
            q.save(q.OUT/'four/inputs.json',dict(timesteps=[],versions=[]))
            engine=q.Session(dict(fixture='test'),dict(boot='none'),None)
            src=engine.data['rows'][0]
            binding=dict(version=q.key(engine.identity),phase='formal',index=0)
            base=q.image(src)
            # Non-model test image and timing metadata, under the temporary directory only.
            im=ImageOps.invert(base).convert('RGBA')
            folder=engine.root/'formal/00000'
            state=folder/'input.json'
            q.save(state,dict(input=src,initial_generator_bytes=[0],seed=42,identity=binding,vae_sha256=vae_sha(base)))
            entry=dict(identity=binding,raw=src['raw'],camera=src['camera'],steps=8,
                       source_condition_sha256=src['source_condition_sha256'],cold_restore=False,
                       input_state=str(state),state_sha256=q.sha(state),vs_input_35k=evaluate(base,im.convert('RGB')),
                       cuda_seconds_by_module=dict(text=[1.],encode=[1.],dit=[.25]*8,decode=[1.]),cuda_s=5.,
                       wall_s=6.,peak_allocated_bytes=1,peak_reserved_bytes=1,**rgba_record(folder/'test.png',im))
            q.save(folder/'complete.json',dict(entry=entry,content_sha256=q.key(entry)))
            self.assertEqual(engine.frame('formal',0,src,existing=True),entry)
            self.assertEqual(q.summary([entry])['forwards'],8)
            with self.assertRaises(ValueError):
                engine.frame('formal',0,engine.data['rows'][1],existing=True)
            with self.assertRaisesRegex(ValueError,'Incomplete smoke'):
                engine.frame('initial',0,src,existing=True)
            with self.assertRaises(ValueError):
                q.check_result(dict(entry,cuda_s=605.),src,binding)
            with self.assertRaises(ValueError):
                q.check_result(entry,src,dict(binding,version='stale'))
            Path(entry['rgba']).write_bytes(b'invalid temporary fixture')
            with self.assertRaisesRegex(ValueError,'File digest'):
                engine.frame('formal',0,src,existing=True)
            self.assertIsNone(engine.engine)

    def test_missing_arm(self):
        with self.assertRaisesRegex(ValueError,'Pass the current'):
            q.execute(type('Unarmed',(),dict(run_gpu_for_input_sha256=None))())


if __name__=='__main__':
    unittest.main()
