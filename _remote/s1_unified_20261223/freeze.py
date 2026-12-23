"""Save lightweight CPU evidence. No image, checkpoint, array or training state is exported."""
from assemble import *
from launch065 import identity,SOURCES
import os

assert __debug__
assert read(D/'ready.json')['hash']==identity()['hash']
assert not (D/'runs').exists()
p=D/'identity_control/score'
if not (p/'visual.json').exists():
    import subprocess
    from launch065 import CPU
    p.parent.mkdir(exist_ok=True)
    data=read(W/'scene065_consistency_20261221/omni/all/inputs.json')
    items=[dict(raw=x['raw'],camera=x['camera'],**x['images']['native']) for x in data['rows']
           if x['raw'] in (44,49,78,118,145,194)]
    assert len(items)==18
    save(p.parent/'eval.json',dict(images=items,engineering=True,identity_only='archived native reused to verify the scoring path'))
    subprocess.run([CPU,'-Bu',A/'compare065.py',p.parent],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
v=read(p/'visual.json')
r=read(p/'rows.json')
assert len(v['rows'])==18 and r
for x in v['rows']:
    assert x['scores']['native']==x['scores']['updated']
for x in r:
    for k in ['mae','residual','px']:
        assert x[k] is None or x[k][1]==x[k][3]
old=A.parent/'scene065_consistency_20261221/records'
receipt=read(old/'verified.json')
for k in ('visual.json','consistency.json'):
    assert sha(old/k)==receipt['files'][k]
old_vis=read(old/'visual.json')['groups']['all']
targets=('assembly','ready','test065','optics_check','clock_check','priors','bridge692')
for k in targets:copy(D/(k+'.json'),A/'records'/(k+'.json'))
copy(D/'control/summary.json',A/'records/baseline.json')
obs=read(D/'obs/all.json')['rows']
summary={}
for name,c in [('LF',2),('F',1),('RF',3)]:
    rows=[x for x in obs if x['camera']==c and x['train']]
    summary[name]=dict(views=len(rows),measured=sum(x['depth'] for x in rows),
        vehicle_measured=sum(x['vehicle_depth'] for x in rows),valid_mean=sum(x['valid'] for x in rows)/len(rows))
proof=dict(stage='CPU_VERIFIED_BEFORE_GPU',boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    smoke_started=False,formal_started=False,updates=0,diffusion=0,auto_start=False,
    tests={k:read(D/f'obs/{k}.json')['views'] for k in ('four','clip','all')},training=summary,
    archived_visual={k:old_vis[k] for k in ('native','omni')},archive=receipt['files'],
    identity=dict(views=len(v['rows']),rows=len(r),comparisons='native passed through updated slot; matched MAE, residual, valid pairs, shifts, PSNR, SSIM, LPIPS exactly'),
    attempts=['Legacy PLY-to-depth coincidence did not yield hidden road pixels',
              'Near-plane clipping alone did not recover them',
              'Calibrated front road map, training RGB only, per-ray retained actor check: 2 pixels over 2 times',
              'Alternative all-camera backprojected sparse ground gave no qualifying witness. Excluded.'],
    sources={p.name:sha(p) for p in sorted(A.glob('*.py'))},
    files={p.name:sha(p) for p in sorted((A/'records').glob('*.json')) if p.name!='cpu.json'})
save(A/'records/cpu.json',proof)
print(summary)

