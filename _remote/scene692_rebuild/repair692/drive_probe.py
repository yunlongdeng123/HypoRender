"""CPU-side hook parity using only the original archived 692 observation."""
from drive_policy import (E, OUT, ROOT, MODELS, seed, open_model, observe_model, check_plan, sha, read, write)
from observation import load
import sys
import torch
import numpy as np


def main(m):
    torch.set_num_threads(2)
    assert not torch.cuda.is_available() and m in MODELS
    path=E/m/'70.json'
    ref=read(path)
    assert ref['device']=='cpu' and ref['steps'][0]['raw']==60
    seed()
    model,origin=open_model(m,'cpu')
    capture,pre=observe_model(model,m)
    seed()
    with torch.no_grad():
        out=model.predict_action(*load(60,E/'full'))
    _,xy=check_plan(out,origin)
    delta=float(np.abs(xy-ref['steps'][0]['xy']).max())
    print('interface',m,delta,capture[-1]['detections']['count'],len(pre))
    assert not torch.cuda.is_initialized() and len(capture)==1 and delta<=.05
    write(OUT/(m+'.cpu-interface.json'),dict(model=m,raw=60,cpu=True,
          source='Historical full-height-v2 camera raw060. Hook parity only.',
          max_delta=delta,detector_rows=capture[-1]['detections']['count'],
          track_rows=capture[-1].get('tracks',{}).get('count'),
          reference=sha(path),worker=sha(ROOT/'drive_policy.py'),cuda=False))


if __name__=='__main__':
    main(sys.argv[1])
