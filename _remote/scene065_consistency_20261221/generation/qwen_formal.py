"""Original path Qwen. No model call without both reviews, GPU lease and explicit input digest."""
import argparse
import fcntl
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time

from PIL import Image

from qwen_full import (CAMS, CODE, D, MODEL, OUT, PIP, PROMPT, SIZE, STAGES, Path, digest, image,
                       inputs, read, require, save, sha)
from qwen_full_pilot import plan
from qwen_formal_engine import Inference, vae_sha, verify_image
from qwen_assets import sha as stream_sha

INDEX=OUT/'inputs_597.json'
PIN='b1d9e89717ef5ab9be607df1a374e1fca65c3c3a17f910b3b26190cca10650c1'
FINAL=D/'qwen/manifest.json'
ASSETS=D/'qwen/assets.json'
HERE=Path(__file__).resolve().parent
NEXT_PY=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/env/bin/python')
RESIDENCY=CODE/'motion_proj/worldsim_v9/reference_inference.py'


def key(x):
    return digest(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode())


def audit():
    require(sha(INDEX)==PIN,'Changed 597-image input manifest')
    require(sha(RESIDENCY)=='a8a7146b911a5496ae8edf2cff79e02c43b2cc85a9c5ad7ffd3d8bd05173d91d','Runtime')
    book=inputs()
    data=read(INDEX)
    small={}
    for stage in STAGES:
        subset=plan(stage)
        for r in subset['rows']:
            small[r['camera'],r['raw']]=r['vae_sha256']
    for r in data['rows']:
        k=r['camera'],r['raw']
        require(all(r[n]==v for n,v in book[k].items()),'Image source')
        im=image(r)
        if k in small:
            require(vae_sha(im)==small[k],'VAE reference drift')
    require(len(data['rows'])==597 and len(small)==48,'Original path')
    require(NEXT_PY.exists(),'ReCam interpreter missing')
    return data


def review(stage,prev):
    folder=OUT/stage
    outputs=folder/'outputs.json'
    verdict=folder/'review.json'
    report=read(outputs)
    v=read(verdict)
    require(report['stage']==stage and report['input_sha256']==sha(folder/'inputs.json'),'Pilot input binding')
    require(report['assets_sha256']==sha(ASSETS) and report['review_sha256']==prev,'Pilot predecessor')
    require(v['verdict']=='pass' and v['outputs_sha256']==sha(outputs),'Review failed or stale')
    require(v['reviewer'].strip() and v['notes'].strip() and v['approved_cameras']==list(CAMS),'Incomplete review')
    expected=read(folder/'inputs.json')['rows']
    require(len(report['rows'])==len(expected),'Missing pilot views')
    for r,src in zip(report['rows'],expected):
        require(all(r[k]==src[k] for k in ('raw','camera','source_condition_sha256')) and r['steps']==8,'Pilot alignment')
        require(sha(r['rgba'])==r['rgba_sha256'] and sha(r['frame_path'])==r['frame_sha256'],'Pilot files')
        with Image.open(r['frame_path']) as im:
            require(im.mode=='RGB' and im.size==SIZE and digest(im.tobytes())==r['frame_rgb_sha256'],'Pilot RGB')
    return sha(verdict)


def reviews():
    four=review('four',None)
    return dict(four=four,clip=review('clip',four))


def hardware():
    def smi(query):
        return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader'],text=True).strip()
    gpu=smi('--query-gpu=name,uuid,memory.total,driver_version')
    require('GPU-' in gpu and len(gpu.splitlines())==1 and not smi('--query-compute-apps=pid'),'GPU busy or missing')
    require(subprocess.check_output(['findmnt','-no','FSTYPE','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs','Missing cloud mount')
    require(shutil.disk_usage(OUT).free>4<<30,'Insufficient SSD')
    return dict(gpu=gpu,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def check_model(model):
    for f,ref in read(ASSETS)['hashes'].items():
        path=model/f
        require(path.stat().st_size==ref['bytes'],path)
        if path.resolve()!=(MODEL/f).resolve() or ref['bytes']<20_000_000:
            require(stream_sha(path)==ref['sha256'],path)


def version(reviews_):
    files=['qwen_full.py','qwen_full_pilot.py','qwen_formal.py','qwen_formal_engine.py','qwen_next.py']
    return dict(scripts={f:sha(HERE/f) for f in files},source=PIN,assets=sha(ASSETS),
                pipeline=sha(PIP),runtime=sha(RESIDENCY),reviews=reviews_)


def check_result(result,src,identity):
    require(result['identity']==identity and result['steps']==8,'Mixed computation')
    require(all(result[k]==src[k] for k in ('raw','camera','source_condition_sha256')),'Input order drift')
    state=read(result['input_state'])
    require(sha(result['input_state'])==result['state_sha256'] and state['identity']==identity and
            state['input']==src and state['seed']==42 and state['initial_generator_bytes'],'Checkpoint')
    timings=result['cuda_seconds_by_module']
    require({k:len(v) for k,v in timings.items()}==dict(text=1,encode=1,dit=8,decode=1),'Missing module times')
    require(all(math.isfinite(t) and t>0 for v in timings.values() for t in v),'Invalid timing')
    require(math.isclose(result['cuda_s'],sum(map(sum,timings.values())),abs_tol=1.e-7) and
            result['wall_s']+.05>=result['cuda_s'] and result['peak_allocated_bytes']>0,'CUDA accounting')
    native=image(src)
    require(vae_sha(native)==state['vae_sha256'],'Input preprocessing')
    verify_image(result,native)


def summary(rows):
    return dict(images=len(rows),forwards=8*len(rows),cuda_s=sum(r['cuda_s'] for r in rows),
                dit_cuda_s=sum(sum(r['cuda_seconds_by_module']['dit']) for r in rows),
                wall_s=sum(r['wall_s'] for r in rows),peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),
                mean_rgb_mae_vs_35k=sum(r['vs_input_35k']['mae'] for r in rows)/len(rows),
                alpha_nonopaque=sum(r['alpha_nonopaque'] for r in rows),optimizer_updates=0)


class Session:
    def __init__(self,identity,device,model):
        self.identity=identity
        self.device=device
        self.model=model
        self.root=OUT/'formal'/key(identity)
        self.eng=self.root/'engineering'/key(device)
        self.engine=None
        self.data=read(INDEX)
        self.smoke=self.eng/'smoke.json'
        self.sample=read(OUT/'four/inputs.json')
        self.execution=time.time_ns()

    def frame(self,phase,seq,src,restore=None,existing=False):
        formal=phase=='formal'
        folder=(self.root if formal else self.eng)/phase/f'{seq:05d}'
        binding=dict(version=key(self.identity),phase=phase,index=seq)
        if not formal:
            binding['device']=self.device
        path=folder/'complete.json'
        if path.exists():
            result=read(path)
            require(result['content_sha256']==key(result['entry']),'Receipt drift')
            entry=result['entry']
            check_result(entry,src,binding)
            require(entry['cold_restore']==bool(restore),'Replay flag')
            return entry
        require(not existing,'Incomplete smoke')
        if self.engine is None:
            self.engine=Inference(self.model,self.sample['versions'],self.sample['timesteps'])
        attempt=folder/'attempts'/str(time.time_ns())
        save(attempt/'start.json',dict(device=self.device,binding=binding,execution=self.execution))
        entry=self.engine.call(src,attempt,binding,restore=restore)
        entry['device']=self.device
        entry['execution']=self.execution
        if formal:
            entry['smoke_sha256']=sha(self.smoke)
        check_result(entry,src,binding)
        save(path,dict(content_sha256=key(entry),entry=entry))
        print('FRAME',phase,seq,src['camera'],src['raw'],round(entry['cuda_s'],3),entry['frame_rgb_sha256'],flush=True)
        return entry

    def starter(self):
        return self.frame('initial',0,self.data['rows'][0])

    def engineering(self,existing):
        # Replay writes a separate attempt under the same immutable input binding.
        first=self.frame('initial',0,self.data['rows'][0],existing=True)
        coldpath=self.eng/'cold/complete.json'
        if coldpath.exists():
            cold=read(coldpath)
        else:
            require(not existing,'Cold replay missing')
            self.engine=Inference(self.model,self.sample['versions'],self.sample['timesteps'])
            attempt=self.eng/'cold/attempts'/str(time.time_ns())
            cold=self.engine.call(self.data['rows'][0],attempt,first['identity'],restore=first)
            cold['device']=self.device
            cold['execution']=self.execution
            save(coldpath,cold)
        check_result(cold,self.data['rows'][0],first['identity'])
        require(cold['cold_restore'] and cold['execution']!=first['execution'],'Cold process missing')
        require(all(first[k]==cold[k] for k in ('frame_rgb_sha256','rgba_pixel_sha256','state_sha256','vs_input_35k')),'Cold restoration')
        end=self.eng/'next.json'
        if not end.exists():
            require(not existing,'Next-stage receipt missing')
            subprocess.run([str(NEXT_PY),'-Bu',str(HERE/'qwen_next.py'),str(coldpath),str(end)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=''),check=True)
        require(read(end)['frame_rgb_sha256']==cold['frame_rgb_sha256'] and read(end)['source']==sha(coldpath),'ReCam handoff')
        rows=[first,cold]
        elapsed=sum(r['cuda_s'] for r in rows)
        while elapsed<600 or len(rows)<4:
            n=len(rows)-2
            # Cover the other two cameras even if one inference exceeds the gate duration.
            r=self.frame('engineering',n,self.data['rows'][(n+1)%597],existing=existing)
            rows.append(r)
            elapsed+=r['cuda_s']
            print('ENGINEERING_SECONDS',round(elapsed,2),flush=True)
        gate=dict(version=self.identity,device=self.device,**summary(rows),
                  entries=[key(r) for r in rows],recam=sha(end),cold_rgb_and_rgba_equal=True,
                  restoration='Reload model and saved independent call state, exact 8-step replay from initial RNG')
        save(self.smoke,gate)
        return gate

    def formal(self,gate):
        require(read(self.smoke)==gate and gate['cuda_s']>=600,'No engineering pass')
        rows=[self.frame('formal',i,r) for i,r in enumerate(self.data['rows'])]
        require(len(rows)==597 and len({(r['camera'],r['raw']) for r in rows})==597,'Output count')
        require(len({r['frame_rgb_sha256'] for r in rows})==597,'Repeated output')
        require(reviews()==self.identity['reviews'],'Review changed during execution')
        manifest=dict(route='qwen',recipe=self.data['recipe'],canvas_wh=list(SIZE),rows=rows,
                      source_manifest_sha256=self.data['source_manifest_sha256'],
                      provenance=dict(version=self.identity,version_root=str(self.root),
                                      engineering=dict(smoke=str(self.smoke),sha256=sha(self.smoke)),
                                      formal=summary(rows),source='35K same image only',raw_alpha_retained=True))
        versioned=self.root/'manifest.json'
        save(versioned,manifest)
        save(FINAL,manifest)
        require(sha(versioned)==sha(FINAL),'Manifest mismatch')
        print('COMPLETE',str(FINAL),sha(FINAL),summary(rows),flush=True)


def first_process(identity,device,model):
    Session(identity,device,model).starter()


def execute(args):
    require(args.run_gpu_for_input_sha256==PIN,'Pass the current inputs_597.json hash')
    with (D/'gpu.lock').open('a') as hold:
        fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=version(reviews())
        if FINAL.exists():
            manifest=read(FINAL)
            require(manifest['provenance']['version']==identity,'Existing output belongs to a different version')
            require(len(manifest['rows'])==597 and sha(FINAL)==sha(OUT/'formal'/key(identity)/'manifest.json'),'Final manifest drift')
            for i,src in enumerate(read(INDEX)['rows']):
                check_result(manifest['rows'][i],src,dict(version=key(identity),phase='formal',index=i))
            print('Existing output verified',sha(FINAL))
            return
        device=hardware()
        check_model(args.model_dir)
        session=Session(identity,device,args.model_dir)
        save(session.root/'version.json',identity)
        print('VERSION',session.root,session.eng,flush=True)
        if args.stage!='formal' and not (session.eng/'initial/00000/complete.json').exists():
            proc=mp.get_context('spawn').Process(target=first_process,args=(identity,device,args.model_dir))
            proc.start()
            proc.join()
            require(proc.exitcode==0,'Engineering startup failed')
        if args.stage=='formal':
            require(session.smoke.is_file(),'Run smoke with current inputs and device')
        gate=session.engineering(args.stage=='formal')
        print('SMOKE VERIFIED',session.smoke,gate['cuda_s'],flush=True)
        if args.stage!='smoke':
            session.formal(gate)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',nargs='?',default='check',choices=['check','smoke','formal','all'])
    ap.add_argument('--run-gpu-for-input-sha256')
    ap.add_argument('--model-dir',type=Path,default=MODEL)
    args=ap.parse_args()
    audit()
    if args.stage=='check':
        print('CPU input audit passed',PIN,'review files present',[(OUT/s/'review.json').exists() for s in STAGES])
    else:
        execute(args)
