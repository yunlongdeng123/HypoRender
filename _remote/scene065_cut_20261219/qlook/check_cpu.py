"""Run after bash qlook.sh prepare four. Reads only compact metadata and crop images."""
import os
from pathlib import Path
import sys

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
from a17 import HERE, P, AB, W, DIMS, sha, read, save, trial, foreground, load_image, digest
import numpy as np
from PIL import Image

root=HERE/'four'
plan=read(root/'manifest.json')
preview=read(root/'checks/C_dry_run.json')
assert preview['status']=='CPU_CALL_PREVIEW' and preview['gpu_executed'] is False
origin=read(root/'source.json')
assert origin['code_sha256']==sha(HERE/'a17.py')
assert origin['raws']==[10,28,35,45] and origin['fixed_reference']['reference_raw']==10
assert len(preview['calls'])==len(plan['jobs'])==4
checks=[]
for job,call in zip(plan['jobs'],preview['calls']):
    assert call['job']==job and call['seed']==42 and call['num_inference_steps']==8
    assert [a['role'] for a in call['ordered_images']]==['current_geometry','fixed_appearance']
    raw=job['raw']
    stem='raw%03d'%raw
    frame=load_image(root/job['primary'])
    proof=read(root/(stem+'.json'))
    with Image.open(root/(stem+'_support.png')) as image:
        weights=np.array(image)
    x,y,u,v=proof['crop']
    assert weights.shape==(320,480) and digest(weights)==proof['mask_sha256']
    assert frame.shape[:2]==DIMS[::-1]
    target=weights[y:v,x:u]>0
    crop=np.asarray(Image.fromarray(frame).resize((u-x,v-y),Image.Resampling.LANCZOS))
    layer,ok=foreground(crop,target)
    _,bad=foreground(np.roll(crop,45,1),target)
    assert ok['accepted'] and not bad['accepted']
    before=load_image(Path(proof['source']))
    candidate=before.copy()
    candidate[y:v,x:u][target&layer]=255-before[y:v,x:u][target&layer]
    changed=(candidate!=before).any(2)
    assert changed.any() and not changed[weights==0].any()
    checks.append(dict(raw=raw,visible=proof['visible'],shape_roundtrip=ok,
                       rolled_45px_negative=bad,synthetic_outside_changes=0,
                       input_sha256=sha(root/job['primary']),owner_sha256=proof['owner_sha256']))
r=read(trial.TURBO/'download_receipt_20261215.json')
sizes=[(trial.TURBO/item['file']).stat().st_size for item in r['files']]
assert sizes==[item['bytes'] for item in r['files']]
hist=Path('/root/HypoRender/deliverables/research/scene065_edit_20261213/progressive/gpu/qwen_turbo_ab/timing.json')
prior=next(a for a in read(hist)['samples'] if a['layer']=='a10')['turbo']
record=dict(status='cpu_contract_check',gpu_executed=False,downloaded=False,
            weights_verified_by='original pinned receipt and file sizes only',
            weight_files_checked=len(sizes),model_bytes_including_configs=sum(sizes),
            source=origin,steps=8,seed=42,camera='front',checks=checks,
            provenance={str(p.name):sha(p) for p in
                (Path(__file__),HERE/'qlook.sh',HERE/'a17.py',root/'manifest.json',root/'checks/C_dry_run.json',
                 AB/'trial.py',P/'tri_qwen_kernel.py',P/'lateral_qwen_vehicle.py',hist)},
            historical_a10={k:prior[k] for k in ('seconds','peak_reserved_gib','peak_allocated_gib','stages')})
save(HERE/'cpu_check.json',record)
print('CPU only:',len(checks),'appearance probe contracts,',len(sizes),'asset sizes')
