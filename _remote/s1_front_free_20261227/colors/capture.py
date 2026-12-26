"""Export D 10K/15K sufficient statistics with the frozen scene-065 capture kernel."""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/'s1_surface_20261226'
KERNEL = BASE/'appearance/capture.py'
PIN = 'c2aedd66a32fe0f3bb53f8169041dcbc376b1a6926585fb1a654f058b3b92169'
STEPS = {'10k':10000, '15k':15000}
assert __debug__ and hashlib.sha256(KERNEL.read_bytes()).hexdigest()==PIN
spec = importlib.util.spec_from_file_location('_surface_rgb_capture', KERNEL)
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


def checked_step(name, info):
    step = STEPS[name]
    assert info['step']==step and info['method']=='SH'
    assert not info.get('smoke',False)
    return step


def collect(b,p,out):
    """Call under torch.no_grad after the 117 raw physical views were exported."""
    import torch
    assert not torch.is_grad_enabled()
    p,out = Path(p),Path(out)
    assert out.name=='holdout' and out.parent.name=='job'
    root = out.parent.parent
    info = cap.read(p.with_suffix('.pt.json'))
    step = checked_step(root.name,info)
    digest = cap.sha(p)
    assert digest==info['sha256']
    keys = {f'{i:03}_{c}.png' for i in cap.HELD for c in cap.CAMS}
    assert keys=={f.name for f in (out/'pred').glob('*.png')}
    dst = root/'appearance'
    data = cap.run(b,digest,out,dst)
    assert data['capture']==PIN and data['save_held'] and data['raw_replay_max']<=1
    assert len(data['files'])==120 and len(data['train'])==160 and len(data['held'])==39
    cap.save(dst/'stage.json',dict(step=step, checkpoint=digest, source=cap.sha(__file__),
        capture_sha=cap.sha(dst/'capture.json'), kernel=PIN, files=len(data['files'])))
    return data
