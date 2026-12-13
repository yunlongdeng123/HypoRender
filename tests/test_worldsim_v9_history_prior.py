import copy
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image

from motion_proj.worldsim_v9.history_prior import mix_rgba
from motion_proj.worldsim_v9.reference_probe import call_seed
from motion_proj.worldsim_v9.reference_probe import write, prediction


class HistoryPriorTests(unittest.TestCase):
    def test_seed_schedule_unique_across_frames_and_layers_but_matched_across_groups(self):
        manifest={"seed":42,"seed_policy":"unique_frame_layer_v1"}
        values=[]
        for raw in range(199):
            for layer in ('static','a20'):
                c={"raw":raw,"layer":layer,"group":"C"}
                d={**c,"group":"D"}
                self.assertEqual(call_seed(manifest,c),call_seed(manifest,d))
                values.append(call_seed(manifest,c))
        self.assertEqual(len(values),len(set(values)))
        self.assertNotIn(42,values)
        self.assertEqual(call_seed({"seed":42},{"raw":1,"layer":"static"}),42)

    def test_premultiplied_mix_ignores_hidden_donor_color_and_preserves_outside_bytes(self):
        current=np.array([[[20,40,60,255],[117,31,219,0]]],dtype='u1')
        donor=np.array([[[255,0,255,0],[80,90,100,255]]],dtype='u1')
        weight=np.array([[.5,0]],dtype='f4')
        out=mix_rgba(current,donor,weight)
        np.testing.assert_array_equal(out[0,0,:3],current[0,0,:3])
        self.assertEqual(out[0,0,3],128)
        np.testing.assert_array_equal(out[0,1],current[0,1])
        np.testing.assert_array_equal(mix_rgba(current,donor,np.zeros_like(weight)),current)

    def test_dual_stream_uses_past_memory_not_target_feedback_or_future(self):
        from motion_proj.worldsim_v9.history_prior import conditions
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);memory=root/'memory'
            def job(group,raw):return dict(group=group,raw=raw,layer='static',window='opening',state='static',versions={'v':1},primary='assets/current.png',prompt='frozen',output=prediction(group,'static',raw))
            for path,color in [(root/'assets/current.png',20),(root/'assets/ref.png',50)]:
                path.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(32,32),(color,)*3).save(path)
            for base,group,raw,seed,color in [(memory,'C',0,43,80),(memory,'C',2,43,100),(root,'D',0,42,240)]:
                p=base/prediction(group,'static',raw);p.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(32,32),(color,)*3).save(p)
                write(p.with_suffix('.json'),{'job':job(group,raw),'status':'prediction_complete','raw_prediction_before_postprocessing':True,'effective_call':{'seed':seed}})
            manifest=dict(seed=42,history_policy='aligned_dual_stream_v1',memory_root=str(memory),memory_seed=43,
                references={'static':'assets/ref.png'},windows={'opening':[0,1,2]},history={'maximum_frame_gap':2},
                num_inference_steps=40,sampling={},model_recipe={},local_prior={'strength':.5})
            with patch('motion_proj.worldsim_v9.history_prior.history_geometry',return_value={'eligible':True,'score':1}),patch('motion_proj.worldsim_v9.history_prior._static',return_value=(Image.new('RGB',(32,32),(21,)*3),{'changed_pixels':1,'pixels':1})):
                c=conditions(root,manifest,job('D',1))
                self.assertEqual(c['seed'],42);self.assertEqual(c['local_history']['donor_seed'],43)
                self.assertEqual(c['local_history']['donor']['raw'],0)
                self.assertTrue(c['local_history']['donor']['path'].startswith(str(memory)))
                self.assertEqual(len(c['ordered_images']),2)
                p=(memory/prediction('C','static',0)).with_suffix('.json');x=__import__('json').loads(p.read_text());x['effective_call']['seed']=45;write(p,x)
                with self.assertRaisesRegex(ValueError,'记忆流seed'):conditions(root,manifest,job('D',1))


if __name__=='__main__':unittest.main()
