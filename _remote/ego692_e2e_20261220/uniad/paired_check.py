"""Compare the same raw windows without scoring an execution mode as ground truth."""
from pathlib import Path
import json
import argparse
import numpy as np


def compare(cpu, gpu):
    for a, expected in [(cpu, 'cpu'), (gpu, 'cuda')]:
        assert a['device'] == expected and a['model'] == 'uniad'
    for k in ['adapter', 'loader', 'anchor', 'blind', 'seed', 'sampling_hz', 'plan_dt', 'offset', 'frame']:
        if cpu[k] != gpu[k]:
            raise ValueError('mismatched ' + k)
    assert len(cpu['steps']) == len(gpu['steps']) > 0
    steps = []
    for x,y in zip(cpu['steps'], gpu['steps']):
        for k in ['raw','packet','history']:
            assert x[k] == y[k]
        gap = np.asarray(x['xy']) - np.asarray(y['xy'])
        assert gap.shape == (6,2) and np.isfinite(gap).all()
        d = np.linalg.norm(gap, axis=-1)
        steps.append(dict(raw=x['raw'], history=x['history'], mean_m=float(d.mean()),
                          worst_m=float(d.max()), final_m=float(d[-1])))
    return dict(anchor=cpu['anchor'], steps=steps, adapter=cpu['adapter'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cpu', type=Path)
    p.add_argument('gpu', type=Path)
    a = p.parse_args()
    print(json.dumps(compare(json.loads(a.cpu.read_bytes()), json.loads(a.gpu.read_bytes())), indent=2))
