"""Record remote evidence without collecting models, images or latents."""
from geometry import A,D,save,read,sha,check,require
from pathlib import Path
import sys

out=D/'paired/light'
gen=D/'generation'
q=gen/'qwen_full'
idx=read(q/'inputs_597.json')
files=read(gen/'qwen/assets.json')
require(files['verified_files']==17 and files['verified_weight_files']==4,'weights')
require(idx['recipe']['source']=='same_camera_35k_only' and idx['recipe']['reference'] is None and
        idx['recipe']['full_frame'] and len(idx['rows'])==597,'scope')
summary=dict(route='qwen',recipe=idx['recipe'],inputs=597,input_index_sha256=sha(check(q/'inputs_597.json')),
             input_source=idx['source_manifest_sha256'],asset_sha256=sha(check(gen/'qwen/assets.json')),
             assets=files,preflight={},generated_frames=0,smoke_passed=False,optimizer_updates=0)
for stage,n in [('four',12),('clip',39)]:
    p=q/stage/'inputs.json'
    x=read(p)
    require(len(x['rows'])==n and not x['photo'] and not x['mask'] and not x['model_calls'],'preflight')
    summary['preflight'][stage]=dict(inputs=n,raws=sorted({r['raw'] for r in x['rows']}),
        input_sha256=sha(check(p)),versions=x['versions'],shape=x['vae_shape'],grid=x['vision_grid'],
        timesteps=x['timesteps'],launcher_sha256=sha(check(A/'generation/qwen_full_pilot.py')))
save(out/'qwen.json',summary)
save(out/'receipt.json',dict(experiment=A.name,phase='CPU_ONLY',gpu_launches=0,generation=0,training=0,
    environment='yunzhisuan',boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    evaluator_python=sys.executable,source_dir=str(A),output_dir=str(D),hashes={
       str(p):sha(check(p)) for p in [*sorted(A.glob('*.py')),*sorted((A/'generation').glob('*.py')),
         D/'motion/index.json',D/'paired/tests.json',D/'paired/control.json',D/'paired/all/results.json',
         gen/'recon_recam/plan.json',gen/'recon_recam/cpu.json',gen/'recon_recam/stack.json',
         out/'qwen.json',out/'observations.csv',out/'summary.json',out/'samples.json', D/'evidence/gallery.json']},
    held_out=list(range(4,199,5)),input_canvas=[832,480],pilot=[45,78,118,145],clip=list(range(39,52)),
    power_actions=0,downstream_inference=False))
print(sha(check(out/'qwen.json')),sha(check(out/'receipt.json')))

