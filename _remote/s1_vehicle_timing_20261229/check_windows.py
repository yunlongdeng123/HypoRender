"""CPU dry run of the real growth window with one always-visible placeholder.

No trainer, GPU, scene tensors or optimizer are opened. Does not predict real gradient magnitudes.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from plan import ARMS, HERE, cap_function, config

T = Path('/root/autodl-tmp/_wsjob/s1_h35_20261227/coord/D/runtime')
sources = {}


def source(rel):
    data = (T/rel).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == json.loads((T.parent/'build.json').read_bytes())['files'][rel]
    sources[rel] = digest
    return data.decode()


def run():
    cap = cap_function()
    real = ast.parse(source('base_code/train_pair.py'))
    node, = [n for n in real.body if isinstance(n, ast.FunctionDef) and n.name == 'densify']
    assert not node.decorator_list
    scope = {'print':lambda *args,**kwargs: None, 'json':json}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'train_pair.py', 'exec'), scope)
    train = source('code/train.py')
    assert train.index('c=native.densify(dynamic') < train.index('dynamic.controlled_optimizer_step()')
    assert 'viewspace_point_tensor.grad[update_filter, :2]' in source('engine/scene/gaussian_model.py')
    assert 'self.abc_confidence >= self.abc_args.ablation_densify_confidence' in source('base_code/confidence.py')
    render = source('code/rendering.py')
    assert "self.arm=method" in render and "if geometry in ['RB','RS'] else None" in render
    args = SimpleNamespace(dynamic_densify_until_iter=15000, densify_from_iter=500,
        densification_interval=100, densify_grad_threshold=1., opacity_reset_interval=3000,
        prune_big_point=0, thresh_opa_prune=0., densify_grad_t_threshold=0.)
    # Stub max_radii2D and torch.maximum for a single visible row. Store only window counts.
    scope['torch'] = SimpleNamespace(maximum=max)
    class Counter:
        def __init__(self):
            self.max_radii2D = [0]
            self.get_xyz = range(672078)
            self.events = []
            self.width = {480:0,960:0}
        def add_densification_stats(self, width, visible):
            self.width[width] += 1
        def densify_and_prune(self,*args):
            self.events.append([step,self.width[480], self.width[960]])
            self.width = {480:0,960:0}
            if fill:  # artificial immediate saturation after each release
                self.get_xyz = range(row['limit'])
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for fill in (False,True):
            model = Counter()
            for step in range(1,15001):
                row = config(arm,step,cap)
                args.dynamic_densify_until_num_points = row['limit']
                changed = scope['densify'](model,args,step,row['rgb'][0],0,[1],1.,True)
                assert changed == (model.events[-1][0]==step if model.events else False)
            hr = max(0,601-ARMS[arm][0])
            assert model.events[0] == [600,600-hr,hr]
            if fill:
                expected = [600,5100,10100,12600] if ARMS[arm][1] else [600]
                assert [s for s,_,_ in model.events]==expected
                assert all(l+h==100 for _,l,h in model.events[1:])
                result[arm]['instant_fill'] = model.events
            else:
                assert len(model.events)==144 and model.events[-1][0]==14900
                result[arm]['always_open_first_two'] = model.events[:2]
    out = dict(type='synthetic CPU counters with native scheduling only',sources=sources,
               columns=['absolute_step','480_grid_RGB_steps','960_grid_RGB_steps'],counter_examples=result)
    (HERE/'window_check.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v['instant_fill'] for k,v in result.items()}))


if __name__=='__main__':
    assert __debug__
    run()
