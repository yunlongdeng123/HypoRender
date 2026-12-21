"""Explicitly armed four-moment or short-clip pilot only. No automatic promotion."""
import argparse
import fcntl
import subprocess
import time
from qwen_full import (D, OUT, MODEL, CODE, CAMS, STAGES, PROMPT, SIZE, SIGMAS,
                       Path, image, inputs, read, require, save, sha, digest)

def plan(stage):
    book=inputs()
    p=OUT/stage/'inputs.json'
    data=read(p)
    index=read(OUT/'inputs_597.json')
    require(data['code_sha256']==index['full_runner_sha256']==sha(Path(__file__).with_name('qwen_full.py')),'Input code')
    require(data['stage']==stage and data['prompt']==PROMPT==index['recipe']['prompt'],'Prompt or stage')
    require(data['steps']==8 and data['seed']==42 and data['output_resolution']==632,'Settings')
    keys=[(c,i) for i in STAGES[stage] for c in CAMS]
    require([(r['camera'],r['raw']) for r in data['rows']]==keys,'Window coverage')
    for r,k in zip(data['rows'],keys):
        require(all(r[n]==x for n,x in book[k].items()),'Camera or condition')
        image(r)
    require(sha(D/'qwen/assets.json')=='604d07c493ab7b2ac02df82012567af53d866a0a3cdc46fcbb752ef72662ae1a','Model verification')
    for f,a in read(D/'qwen/assets.json')['hashes'].items():
        require((MODEL/f).stat().st_size==a['bytes'],f)
    return data

def accepted():
    summary=OUT/'four/outputs.json'
    report=read(summary)
    review=read(OUT/'four/review.json')
    require(report['input_sha256']==sha(OUT/'four/inputs.json') and len(report['rows'])==12,'Missing pilot')
    require(review['outputs_sha256']==sha(summary) and review['verdict']=='pass','Four-frame review required')
    require(review['reviewer'].strip() and review['notes'].strip(),'Missing review')
    for row in report['rows']:
        require(sha(row['frame_path'])==row['frame_sha256'] and sha(row['rgba'])==row['rgba_sha256'],'Pilot drift')
    require(review['approved_cameras']==list(CAMS),'All views required')
    return sha(OUT/'four/review.json')

def pilot(stage,token):
    data=plan(stage)
    p=OUT/stage/'inputs.json'
    require(token==sha(p),'Explicit current input digest required')
    review=accepted() if stage=='clip' else None
    require(not (OUT/stage/'outputs.json').exists(),'Already generated')
    require(subprocess.check_output(['findmnt','-no','FSTYPE','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs','Cloud mount')
    smi=lambda q:subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader'],text=True).strip()
    gpu=smi('--query-gpu=name,uuid,memory.total')
    require('GPU-' in gpu and len(gpu.splitlines())==1 and not smi('--query-compute-apps=pid'),'Check GPU availability')
    import torch, accelerate, diffusers, transformers
    from diffusers import QwenImage21Pipeline
    from motion_proj.worldsim_v9.reference_inference import denoise_residency
    require(sha(CODE/'motion_proj/worldsim_v9/reference_inference.py')=='a8a7146b911a5496ae8edf2cff79e02c43b2cc85a9c5ad7ffd3d8bd05173d91d','Runtime')
    require([str(torch.__version__),diffusers.__version__,transformers.__version__,accelerate.__version__]==data['versions'],'Versions')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16')
    attempt=OUT/stage/'attempts'/str(time.time_ns())
    meta=dict(stage=stage,gpu=gpu,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
              input_sha256=sha(p),runner_sha256=sha(__file__),review_sha256=review,
              assets_sha256=sha(D/'qwen/assets.json'),status='PILOT_ONLY',optimizer_updates=0)
    save(attempt/'started.json',meta)
    cuda=torch.device('cuda:0')
    pipe=QwenImage21Pipeline.from_pretrained(MODEL,torch_dtype=torch.bfloat16,local_files_only=True)
    accelerate.cpu_offload(pipe.text_encoder,cuda,offload_buffers=True)
    pipe.vae.to(cuda)
    require(pipe._execution_device==cuda and list(pipe.config.sample_sigmas)==SIGMAS,'Device or sampling')
    original=pipe.image_processor.preprocess
    seen=[]
    def observed(*a,**kw):
        value=original(*a,**kw)
        seen.append(digest(value.cpu().numpy().tobytes()))
        return value
    pipe.image_processor.preprocess=observed
    rows=[]
    for row in data['rows']:
        seen.clear()
        count=[]
        placement=denoise_residency(pipe,cuda,torch)
        callback=placement['callback_on_step_end']
        def after(module,i,t,values):
            require(torch.isfinite(values['latents']).all(),'Nonfinite latent')
            count.append(i)
            return callback(module,i,t,values)
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            out=pipe(prompt=PROMPT,image=image(row),width=832,height=480,output_resolution=632,
                     num_inference_steps=8,true_cfg_scale=1.,use_kv_cache=True,negative_prompt=None,
                     generator=torch.Generator(cuda).manual_seed(42),callback_on_step_end=after).images[0]
        require(seen==[row['vae_sha256']] and out.size==SIZE and out.mode=='RGBA','VAE or canvas')
        require(count==list(range(8)) and pipe.scheduler.timesteps.tolist()==data['timesteps'],'Sampler drift')
        rgb=out.convert('RGB')
        dest=attempt/row['camera']/('raw%03d.png'%row['raw'])
        dest.parent.mkdir(exist_ok=True)
        rgba=dest.with_suffix('.rgba.png')
        out.save(rgba)
        rgb.save(dest)
        a=out.getchannel('A')
        record=dict(raw=row['raw'],camera=row['camera'],source_condition_sha256=row['source_condition_sha256'],
                    frame_path=str(dest),frame_sha256=sha(dest),frame_rgb_sha256=digest(rgb.tobytes()),
                    rgba=str(rgba),rgba_sha256=sha(rgba),alpha_minmax=list(a.getextrema()),
                    alpha_nonopaque=832*480-a.histogram()[255],steps=len(count),
                    seconds=time.monotonic()-start,reserved_bytes=torch.cuda.max_memory_reserved())
        require(record['frame_rgb_sha256']!=row['condition']['rgb_sha256'],'Input copy')
        save(dest.with_suffix('.json'),record)
        rows.append(record)
    save(OUT/stage/'outputs.json',dict(**meta,rows=rows,review_required=True))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    p.add_argument('--run-gpu-for-input-sha256')
    a=p.parse_args()
    if a.run_gpu_for_input_sha256:
        with (D/'gpu.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pilot(a.stage,a.run_gpu_for_input_sha256)
    else:
        print('CPU only',a.stage,len(plan(a.stage)['rows']),sha(OUT/a.stage/'inputs.json'))
