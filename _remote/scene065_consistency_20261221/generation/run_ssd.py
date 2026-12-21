"""GPU-only ReCam after prepare.py. A fresh process handles each window, including cold replay."""
from pathlib import Path
import argparse
import fcntl
import multiprocessing as mp
import shutil
import subprocess
import time
from prepare import (CAMERAS, CONFIG, OUT, QWEN, REC, SRC, WINDOWS, check_image, index, read,
                     object_sha, rgb_sha, sha, write)
from common import dependency_identity, hardware
from run_window import load_tensor, score_rgb
from PIL import Image
import numpy as np

def verify(folder, binding):
    doc=read(folder/'complete.json')
    assert doc['binding']==binding and len(doc['frames'])==121
    assert len(doc['calls'])==binding['steps'] and doc['cuda_s']>0 and doc['reserved_bytes']>0
    assert sha(doc['latents'])==doc['latents_sha256']
    for i,r in enumerate(doc['frames']):
        assert r['raw']==binding['start']+i
        check_image(r)
    return doc

def infer(folder, binding, pair_path, restore):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from recamdriving.pipeline import PipelineConfig, ReCamDrivingPipeline
    torch.set_num_threads(4)
    assert hardware()==binding['device'] and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert sha(pair_path)==binding['pair_sha256']
    pair=read(pair_path)
    assert pair['route']==binding['route'] and pair['camera']==binding['camera']
    assert all(r['source']==r['condition'] for r in pair['rows'])
    attempt=folder/str(time.time_ns())
    attempt.mkdir(parents=True)
    write(attempt/'binding.json',binding)
    dep=CONFIG['dependencies']
    begin=time.monotonic()
    cache=read(OUT/'ssd/receipt.json')
    for k in ('model','vae'):
        assert cache[k]['source']==dep[k] and sha(cache[k]['path'])==cache[k]['sha256']==dep[k+'_sha256']
    pipeline=ReCamDrivingPipeline.from_pretrained(cache['model']['path'],vae_path=cache['vae']['path'],device='cuda')
    calls=[]
    forward=pipeline.model.forward
    def observed(*args,**kwargs):
        start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            v=forward(*args,**kwargs)
        stop.record()
        assert torch.isfinite(v).all()
        stop.synchronize()
        calls.append(start.elapsed_time(stop)/1000)
        write(attempt/'progress.json',dict(calls=calls,peak_bytes=torch.cuda.max_memory_reserved()))
        return v
    pipeline.model.forward=observed
    decode=pipeline.vae.decode
    def finite_decode(*args,**kwargs):
        tensor=decode(*args,**kwargs)
        assert torch.isfinite(tensor).all()
        return tensor
    pipeline.vae.decode=finite_decode
    with torch.inference_mode():
        if restore:
            previous=verify(restore,binding)
            checkpoint=torch.load(previous['latents'],map_location='cpu',weights_only=True)
            assert checkpoint['binding']==binding
            src,cond=(checkpoint[key].to('cuda') for key in ('source','condition'))
        else:
            src=pipeline.encode_video(load_tensor(pair,'source'))
            cond=pipeline.encode_video(load_tensor(pair,'condition'))
        for x in (src,cond):
            assert tuple(x.shape)==(1,16,31,60,104) and torch.isfinite(x).all()
        path=attempt/'latents.pt'
        torch.save(dict(binding=binding,source=src.cpu(),condition=cond.cpu()),path)
        frames=pipeline.generate_from_latents(src,cond,0.,config=PipelineConfig(num_inference_steps=binding['steps'],seed=0))
    assert len(frames)==121 and len(calls)==binding['steps']
    rows=[]
    for x,r in zip(frames,pair['rows']):
        dest=attempt/('raw%03d.png'%r['raw'])
        x=x.convert('RGB')
        x.save(dest,compress_level=3)
        digest=rgb_sha(x)
        assert digest!=r['condition']['rgb_sha256']
        with Image.open(r['condition']['path']) as ref:
            metrics=score_rgb(np.asarray(x),np.asarray(ref))
        rows.append(dict(raw=r['raw'],path=str(dest),sha256=sha(dest),rgb_sha256=digest,
                         source_condition_sha256=r['source_condition_sha256'],vs_input=metrics))
    hashes=[r['rgb_sha256'] for r in rows]
    assert len(set(hashes))==121
    if restore:
        assert hashes==[r['rgb_sha256'] for r in previous['frames']]
    for r in rows:
        check_image(r)
    write(folder/'complete.json',dict(binding=binding,calls=calls,frames=rows,latents=str(path),
          latents_sha256=sha(path),cuda_s=sum(calls),wall_s=time.monotonic()-begin,optimizer_updates=0,
          cold_restore=str(restore) if restore else None,reserved_bytes=torch.cuda.max_memory_reserved()))

def validate(route):
    root=OUT/route
    pre=read(root/'cpu.json')
    plan=read(root/'plan.json')
    assert pre['plan_sha256']==sha(root/'plan.json') and plan['code']==sha(Path(__file__).with_name('prepare.py'))
    assert plan['source_manifest_sha256']==sha(SRC)==CONFIG['prepared_manifest_sha256']
    assert plan['route']==route==pre['route']
    assert plan['qwen_manifest_sha256']==(sha(QWEN) if route=='qwen_recam' else None)
    assert (plan['steps'],plan['seed'],plan['cut_raw'])==(50,0,99)
    assert [(s['camera'],s['start'],s['end']) for s in plan['pairs']]==[(c,a,b) for c in CAMERAS for a,b in WINDOWS]
    native=index(read(SRC)['rows'])
    q=index(read(QWEN)['rows']) if route=='qwen_recam' else None
    for s in plan['pairs']:
        assert sha(s['path'])==s['sha256']
        pair=read(s['path'])
        assert pair['camera']==s['camera'] and pair['route']==route
        assert [r['raw'] for r in pair['rows']]==list(range(s['start'],s['end']+1))
        for r in pair['rows']:
            key=(r['camera'],r['raw'])
            assert key[0]==s['camera'] and r['source']==r['condition']
            original=native[key]['condition']
            assert r['source_condition_sha256']==original['sha256']
            if q:
                assert q[key]['source_condition_sha256']==original['sha256']
                assert r['source']['sha256']==q[key]['frame_sha256']
                assert r['source']['rgb_sha256']==q[key]['frame_rgb_sha256']
            else:
                assert r['source']==original
            assert sha(r['source']['path'])==r['source']['sha256']
    return plan,pre

def merge(route, results):
    rows=[]
    for camera in CAMERAS:
        for i in range(199):
            start=0 if i<99 else 78
            v=results[camera,start]['frames'][i-start]
            assert v['raw']==i
            rows.append(dict(camera=camera,raw=i,frame_path=v['path'],frame_sha256=v['sha256'],
                             frame_rgb_sha256=v['rgb_sha256'],source_condition_sha256=v['source_condition_sha256'],
                             donor_window=[start,start+120]))
    index(rows)
    return dict(route=route,rows=rows,canvas_wh=[832,480],source_manifest_sha256=sha(SRC),
                steps=50,seed=0,cut_raw=99,physical_offset_m=0)

def worker_check(pre):
    # Run in the same interpreter and process context as real inference.
    import torch, torchvision
    from recamdriving.pipeline import PipelineConfig, ReCamDrivingPipeline
    from recamdriving.video import preprocess_frame
    from common import ENV_PYTHON
    import sys
    assert Path(sys.executable).absolute()==ENV_PYTHON
    assert (torch.__version__,torchvision.__version__)==(pre['torch'],pre['torchvision'])
    assert PipelineConfig().seed==0 and PipelineConfig().num_inference_steps==50
    print('Worker dependencies ready',sys.executable,torch.__version__)

def run(route,stage):
    plan,pre=validate(route)
    proc=mp.get_context('spawn').Process(target=worker_check,args=(pre,))
    proc.start()
    proc.join()
    assert proc.exitcode==0
    if stage=='check':
        print('CPU verified six 121-frame inputs, no model loaded')
        return
    device=hardware()
    assert len(device['gpu'].splitlines())==1 and 'GPU-' in device['gpu']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['findmnt','-no','FSTYPE','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs'
    assert shutil.disk_usage(OUT).free>4*1024**3
    from recam_cache import verify_cache
    from common import VENDOR,ffmpeg_binary
    refs=pre['dependencies']
    cache=verify_cache()
    assert cache==read(OUT/'ssd/receipt.json')
    for k in ('model','vae'):
        assert cache[k]['source']==refs[k] and cache[k]['sha256']==refs[k+'_sha256']==CONFIG['dependencies'][k+'_sha256']
    assert subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()==refs['vendor_commit']
    assert not subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain'],text=True)
    assert sha(ffmpeg_binary())==refs['ffmpeg_sha256']
    for name,key in [('pipeline','pipeline'),('camera','camera'),('video','video_preprocessing')]:
        assert sha(VENDOR/'src/recamdriving'/(name+'.py'))==refs[key+'_sha256']
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    assert free>=20000
    base=dict(route=route,device=device,runner=sha(__file__),cache=cache,preflight=sha(OUT/route/'cpu.json'))
    root=OUT/route/object_sha(base)
    lookup={(s['camera'],s['start']):s for s in plan['pairs']}
    def window(name,camera,start,steps,restore=None,formal=False):
        entry=lookup[camera,start]
        folder=root/name
        binding=dict(**base,phase='formal' if formal else 'engineering',steps=steps,camera=camera,
                     start=start,pair_sha256=entry['sha256'])
        if not (folder/'complete.json').exists():
            assert stage!='formal' or formal, 'Run smoke for current machine and inputs first'
            proc=mp.get_context('spawn').Process(target=infer,args=(folder,binding,entry['path'],restore))
            proc.start()
            proc.join()
            assert proc.exitcode==0,folder
        result=verify(folder,binding)
        assert result['cold_restore']==(str(restore) if restore else None)
        for src,x in zip(read(entry['path'])['rows'],result['frames'],strict=True):
            assert x['source_condition_sha256']==src['source_condition_sha256'] and x['raw']==src['raw']
            with Image.open(src['condition']['path']) as a,Image.open(x['path']) as b:
                assert score_rgb(np.asarray(b),np.asarray(a))==x['vs_input']
        print('VERIFIED',name,round(result['cuda_s'],2),result['reserved_bytes'],flush=True)
        return result
    front='CAM_FRONT'
    first=window('smoke/start',front,0,12)
    replay=window('smoke/cold',front,0,12,root/'smoke/start')
    assert [x['rgb_sha256'] for x in first['frames']]==[x['rgb_sha256'] for x in replay['frames']]
    engineering=[first,replay]
    while sum(w['cuda_s'] for w in engineering)<600:
        engineering.append(window('smoke/extra%02d'%len(engineering),front,0,12))
    engineering.append(window('smoke/next',front,78,1))
    gate=dict(**base,engineering_cuda_s=sum(w['cuda_s'] for w in engineering),
              engineering_steps=sum(len(w['calls']) for w in engineering),cold_replay_identical_frames=121,
              next_window_entry=True,window_digests=[object_sha(w) for w in engineering])
    if stage=='smoke':
        write(root/'smoke.json',gate)
        print(root/'smoke.json')
        return
    assert read(root/'smoke.json')==gate
    results={(c,i):window(f'formal/{c}/{i:03d}',c,i,50,formal=True) for c,i in lookup}
    manifest=merge(route,results)
    manifest.update(smoke_sha256=sha(root/'smoke.json'),plan_sha256=pre['plan_sha256'],
                    root=str(root),formal_cuda_s=sum(w['cuda_s'] for w in results.values()),formal_steps=300,
                    windows=[object_sha(w) for w in results.values()])
    write(root/'manifest.json',manifest)
    write(OUT/route/'latest.json',dict(path=str(root/'manifest.json'),sha256=sha(root/'manifest.json')))
    print(root/'manifest.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('route',choices=['recon_recam','qwen_recam'])
    p.add_argument('stage',choices=['check','smoke','formal'])
    a=p.parse_args()
    if a.stage=='check':
        run(a.route,a.stage)
    else:
        with (OUT/'gpu.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(a.route,a.stage)
