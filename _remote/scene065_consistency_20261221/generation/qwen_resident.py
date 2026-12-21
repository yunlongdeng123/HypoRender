"""Resident DiT + VAE variant. Exact same-view RGBA probes are mandatory before use."""
import argparse
import fcntl
import gc
import multiprocessing as mp
import time
from pathlib import Path
from PIL import Image

import qwen_formal as f
from qwen_formal_engine import Inference
from qwen_full import (D,OUT,MODEL,CAMS,SIZE,read,require,save,sha,digest,image)
from qwen_full_pilot import accepted,plan

PINS=dict(four='e0573dbd08bb2df4719f2abbe4a7333b8d8d7ba8428d6f291e4b25622fb25b07',
          clip='b0e923ffdbff8098d735e99098809a1b90ce0c3b480e866d18bb33d55db76cd9')
MODE='resident_dit_vae_native_text_cpu_offload'


class Resident(Inference):
    def __init__(self,*args):
        super().__init__(*args)
        start=time.monotonic()
        self.pipe.transformer.to(self.cuda)
        self.pipe.vae.to(self.cuda)
        self.torch.cuda.synchronize()
        self.placement=time.monotonic()-start
        # Keep placement throughout each call. Do not alter the per-call cache or RNG.
        self.place=lambda *_:dict(callback_on_step_end=lambda p,i,t,v:v)
        layer=self.pipe.text_encoder.model.visual.patch_embed.proj
        native=layer._conv_forward
        def timed(*a,**kw):
            begin=self.torch.cuda.Event(enable_timing=True)
            end=self.torch.cuda.Event(enable_timing=True)
            begin.record()
            out=native(*a,**kw)
            end.record()
            self.patch.append((begin,end))
            return out
        layer._conv_forward=timed

    def call(self,*args,**kwargs):
        self.patch=[]
        entry=super().call(*args,**kwargs)
        require(len(self.patch)==1,'Unexpected patch projection count')
        start,end=self.patch[0]
        patch=start.elapsed_time(end)/1000.
        times=entry['cuda_seconds_by_module']
        entry.update(mode=MODE,placement_once_s=self.placement,
                     patch_within_text_cuda_s=patch,text_excluding_patch_cuda_s=times['text'][0]-patch)
        print('RESIDENT',entry['camera'],entry['raw'],dict(wall=round(entry['wall_s'],3),
              patch=round(patch,3),peak_gib=round(entry['peak_reserved_bytes']/(1<<30),3),
              **{k:round(sum(v),3) for k,v in times.items()}),flush=True)
        return entry


def compare(baseline,candidate):
    require(all(baseline[k]==candidate[k] for k in ('raw','camera','source_condition_sha256','steps')),'Mispaired probe')
    for r in (baseline,candidate):
        require(sha(r['rgba'])==r['rgba_sha256'] and sha(r['frame_path'])==r['frame_sha256'],'Image file changed')
    with Image.open(baseline['rgba']) as a,Image.open(candidate['rgba']) as b:
        require(a.mode==b.mode=='RGBA' and a.size==b.size==SIZE,'Unexpected native canvas')
        x,y=a.tobytes(),b.tobytes()
        equal=x==y
        rgba_sha=digest(x)
    with Image.open(baseline['frame_path']) as a,Image.open(candidate['frame_path']) as b:
        require(a.mode==b.mode=='RGB' and a.size==b.size==SIZE,'Unexpected RGB canvas')
        require(digest(a.tobytes())==baseline['frame_rgb_sha256'] and digest(b.tobytes())==candidate['frame_rgb_sha256'],'RGB drift')
        equal=equal and a.tobytes()==b.tobytes()
    return dict(raw=baseline['raw'],camera=baseline['camera'],equal=equal,bytes=len(x),
                native_rgba_sha256=rgba_sha,resident_rgba_sha256=digest(y))


def references():
    native=read(OUT/'four/outputs.json')
    require(native['input_sha256']==PINS['four'] and native['assets_sha256']==sha(f.ASSETS),'Native provenance')
    baseline=[r for r in native['rows'] if r['raw']==45]
    require([r['camera'] for r in baseline]==list(CAMS) and len(native['rows'])==12,'Native coverage')
    return baseline


def control(device):
    info=dict(device=device,mode=MODE,code=sha(__file__),version=f.version({}),
              native=sha(OUT/'four/outputs.json'),inputs=PINS['four'])
    root=OUT/'resident'/f.key(info)
    return info,root


def validate(gate,device):
    info,_=control(device)
    require(gate['identity']==info,'Probe identity changed')
    if not gate['passed']:
        return False
    require(len(gate['rows'])==len(gate['comparison'])==3,'Incomplete probe')
    for b,r,c in zip(references(),gate['rows'],gate['comparison']):
        require(compare(b,r)==c and c['equal'],'Stale comparison')
    return True


def probe(device,model):
    info,root=control(device)
    gate_path=root/'gate.json'
    if gate_path.exists():
        gate=read(gate_path)
        validate(gate,device)
        return gate,None
    stage=plan('four')
    prior=references()
    candidates=[]
    attempt=root/'attempts'/str(time.time_ns())
    save(attempt/'start.json',info)
    engine=None
    reason=None
    try:
        engine=Resident(model,stage['versions'],stage['timesteps'])
        for baseline,src in zip(prior,stage['rows'][:3]):
            require(src['raw']==45 and src['camera']==baseline['camera'],'Native key')
            r=engine.call(src,attempt/src['camera'],info)
            require(read(r['input_state'])['vae_sha256']==src['vae_sha256'],'Preprocess drift')
            candidates.append(r)
            save(attempt/src['camera']/'result.json',r)
    except RuntimeError as error:
        if 'out of memory' not in str(error).lower():
            raise
        reason='Resident OOM'
    tests=[compare(a,b) for a,b in zip(prior,candidates)]
    ok=len(tests)==3 and all(r['equal'] for r in tests)
    gate=dict(identity=info,rows=candidates,comparison=tests,passed=ok,
              fallback_reason=None if ok else (reason or 'Native RGBA or RGB mismatch'),
              status='EXECUTION_EQUIVALENCE_ONLY',optimizer_updates=0)
    save(gate_path,gate)
    print('EQUIVALENCE',str(gate_path),ok,tests,flush=True)
    return gate,engine


def clip(device,model,gate,engine):
    review=accepted()
    data=plan('clip')
    require(not (OUT/'clip/outputs.json').exists(),'Existing clip')
    use=validate(gate,device)
    if engine is None:
        engine=(Resident if use else Inference)(model,data['versions'],data['timesteps'])
    attempt=OUT/'clip/attempts'/str(time.time_ns())
    meta=dict(stage='clip',gpu=device['gpu'],boot=device['boot'],input_sha256=PINS['clip'],
              runner_sha256=sha(__file__),review_sha256=review,assets_sha256=sha(f.ASSETS),
              mode=MODE if use else 'native',gate_sha256=sha(control(device)[1]/'gate.json'),
              status='PILOT_ONLY',optimizer_updates=0)
    save(attempt/'started.json',meta)
    rows=[]
    for src in data['rows']:
        path=attempt/src['camera']/('raw%03d'%src['raw'])
        r=engine.call(src,path,meta)
        require(read(r['input_state'])['vae_sha256']==src['vae_sha256'],'VAE drift')
        r['seconds']=r['wall_s']
        r['reserved_bytes']=r['peak_reserved_bytes']
        save(path/'result.json',r)
        rows.append(r)
        print('CLIP',len(rows),r['camera'],r['raw'],r['wall_s'],flush=True)
    save(OUT/'clip/outputs.json',dict(**meta,rows=rows,review_required=True))


def initial(identity,device,model):
    f.Inference=Resident
    f.first_process(identity,device,model)


def run_formal(args,device,gate):
    # Match the existing controller while selecting the resident class in both processes.
    require(validate(gate,device),'Resident mode not verified')
    identity=f.version(f.reviews())
    identity.update(mode=MODE,resident=sha(__file__),probe_sha256=sha(control(device)[1]/'gate.json'))
    f.Inference=Resident
    session=f.Session(identity,device,args.model_dir)
    save(session.root/'version.json',identity)
    print('VERSION',session.root,session.eng,flush=True)
    if f.FINAL.exists():
        require(sha(f.FINAL)==sha(session.root/'manifest.json'),'Different final manifest')
        for i,src in enumerate(session.data['rows']):
            session.frame('formal',i,src,existing=True)
        print('Existing formal manifest verified',flush=True)
        return
    if args.stage!='formal' and not (session.eng/'initial/00000/complete.json').exists():
        p=mp.get_context('spawn').Process(target=initial,args=(identity,device,args.model_dir))
        p.start()
        p.join()
        require(p.exitcode==0,'Engineering startup failed')
    if args.stage=='formal':
        require(session.smoke.exists(),'Run smoke first')
    engineering=session.engineering(args.stage=='formal')
    print('SMOKE VERIFIED',session.smoke,engineering['cuda_s'],flush=True)
    if args.stage!='smoke':
        session.formal(engineering)


def run(args):
    if args.stage=='check':
        for stage,pin in PINS.items():
            require(sha(OUT/stage/'inputs.json')==pin,'Pilot input hash')
            print('CPU',stage,len(plan(stage)['rows']),pin)
        return
    formal=args.stage in ('all','smoke','formal')
    token=f.PIN if formal else PINS['four' if args.stage=='probe' else 'clip']
    require(args.run_gpu_for_input_sha256==token,'Pass the input SHA for the requested stage')
    if formal:
        f.audit()
        f.reviews()
    elif args.stage=='clip':
        accepted()
        require(not (OUT/'clip/outputs.json').exists(),'Existing clip')
    references()
    with (D/'gpu.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device=f.hardware()
        f.check_model(args.model_dir)
        gate,engine=probe(device,args.model_dir)
        ok=validate(gate,device)
        if args.stage=='probe':
            print('MODE',MODE if ok else 'native')
            return
        if not ok or formal:
            del engine
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            engine=None
        if not formal:
            clip(device,args.model_dir,gate,engine)
            return
        if ok:
            run_formal(args,device,gate)
            return
    print('Equivalent resident mode unavailable. Using the original placement.',flush=True)
    f.execute(args)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='?',default='check',choices=['check','probe','clip','smoke','formal','all'])
    p.add_argument('--run-gpu-for-input-sha256')
    p.add_argument('--model-dir',type=Path,default=MODEL)
    run(p.parse_args())
