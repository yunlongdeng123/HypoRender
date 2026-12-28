"""Common provenance and row alignment for the frozen 960x640 Z/Omni readout."""
from pathlib import Path
import os,sys,hashlib,math,json
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
Z=HERE.parent/'views'
sys.path.insert(0,str(Z))
import bindings as z
from bindings import read,save,sha
import numpy as np
OMNI=z.W/z.B7.name/'omni'
RGB=z.W/z.B6.name/'rgb'
PINS={OMNI/'complete.json':'4e53f8878aae5f8788daa05a50dc9b7795d305979792434d2648350ee7ef7f89',
    z.B6/'native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
    z.B6/'hires_color.py':'e07839d0455b4fb25ad915c37ac6720238e721f11b8706971df82b79149f8b06',
    Z/'score.py':'29e416a421017fcc0b21f7da0b00d85a6b76e2653c41db0d39f1df6bf91de96d',
    Z/'records/photo_15000.json':'71a2877286bdc8103e8e63288d5ffa95c7063841dfc1159e93b2977cf32d131e',
    RGB/'manifest.json':'4f38d8ff46a098a46573d4a2b3bf3a991cb03bae562c3531863420c4fe8b096b'}
assert __debug__ and all(sha(p)==h for p,h in PINS.items())
REF=HERE/'omni40.json'
EXPECTED=[(i,c) for i in z.HELD for c in z.CAM]
GROUPS=('all',*z.CAM)
METRICS=('psnr','ssim_y','lpips')
COLS=(*METRICS,'edge_err','hf_err','border_mae','border_err')
omni=read(OMNI/'complete.json')
assert omni['steps']==40000 and omni['trained_on_all_597'] and omni['model_updates']==0
assert omni['checkpoint']=='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'
assert omni['sources']['script']==sha(z.B7/'omni/render960.py')
def key(r):return r['raw'],r['camera']
def by_id(items):
    table={key(r):r for r in items}
    assert set(table)==set(EXPECTED) and len(table)==len(items)==117
    return table
def view_name(i,c):return f'{i:03}_{c}.png'
def stage(step):
    assert step in z.FORMAL
    src=Z/'records'/f'photo_{step}.json'
    folder=z.J/'scale_z'/str(step)
    attested=folder/'evaluated.json'
    if attested.is_file():assert sha(src)==read(attested)['metric_files']['photo']
    evalroot=folder/'eval'
    info=read(src)
    m=read(evalroot/'manifest.json')
    assert info['order']==['H15','trial'] and info['trial']==info['tag']==m['tag']==str(step)
    assert info['step']==m['step']==step and info['status']==m['status']=='PASS'
    assert info['source']==sha(Z/'score.py') and info['scorer']==sha(z.EVAL/'photo.py')
    assert info['calibration_checkpoint']==m['calibration_checkpoint']==z.H15 and m['fit']==z.PINS[z.FIT]
    assert m['checkpoint']==info['checkpoint'] and m['resolution']==[960,640]
    assert m['optimizer_updates']==info['optimizer_updates']==0 and m['formal'] and m['views']==117
    assert info['manifest']==info['manifest_sha256']==sha(evalroot/'manifest.json')
    assert m['held']==z.HELD and m['offsets']==z.PINS[z.OFFSET]
    assert [key(r) for r in info['views']]==EXPECTED
    assert set(m['files'])=={view_name(*v) for v in EXPECTED}
    assert len(info['views'])==117
    for c in GROUPS:
        for k in COLS:
            rows=[r[k] for r in info['views'] if k in r and c in ('all',r['camera'])]
            if rows:assert np.mean(rows,axis=0).tolist()==info['summary'][c][k]
    return evalroot,m,info,sha(src)

