"""Whole-sequence 692 Turbo restoration. The outer queue owns the shared GPU lease."""
import argparse
import fcntl
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import time

from qbind692 import (ROOT, STATE, OUT, REC, SIZE, PAIRS, PROMPT, RES, SEED, SIGMAS, NATIVE,
                      ASSETS_SHA, PIPE_SHA, CHECKPOINT, read, save, require, artifacts, inputs, rgb, sha, key)
from qengine692 import Engine, prepare, check_images, vae_digest, Image

CHECK=ROOT/'qwen_check.json'
CODE=['qbind692.py','qengine692.py','qhandoff692.py','qwen692.py']
CAMERAS=['front','front_left','front_right']
SPEC=dict(scene='7458568461947999548_700_000_720_000',checkpoint=CHECKPOINT,step=40000,
          size=list(SIZE),times=198,views=len(PAIRS),source='dense_40k',rgb_reference=False,cameras=CAMERAS)
RECIPE=dict(model='Qwen/Qwen-Image-2.1-Turbo',asset_sha256=ASSETS_SHA,pipeline_sha256=PIPE_SHA,
            steps=8,seed=SEED,sigmas=SIGMAS,prompt=PROMPT,width=960,height=640,output_resolution=RES,
            guidance=1.,kv_cache_per_image=True,history=False,photo=False,optimizer_updates=0)


def code():
    return {name:sha(ROOT/name) for name in CODE}


def handoff(*paths):
    result=subprocess.check_output([REC/'env/bin/python','-Bu',ROOT/'qhandoff692.py',*paths],
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':''},text=True,timeout=180)
    data=json.loads(result.strip().splitlines()[-1])
    require(data['preprocess_sha256']=='1dc7f317918f47fc880909c770333a839f6954ddc79772991f260bf3fbafd64a',
            'ReCam vendor version')
    return data


def check():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    assets=artifacts()
    dense=ROOT.parent/'hires/output/dense'
    panel=dense/'four_070_0.png'
    card=read(dense/'ready.json')
    require(card['sha']==CHECKPOINT and card['files'][panel.name]==sha(panel),'Dense reconstruction')
    with Image.open(panel) as im:
        require(im.mode=='RGB' and im.size==(2880,640),'Unexpected dense panel')
        # The middle panel is the dense reconstruction. No reference image goes to Qwen.
        data=prepare(im.crop((960,0,1920,640)))
    transfer=handoff(panel)
    receipt=dict(verified=True,contract=SPEC,code=code(),recipe=RECIPE,assets=assets['revision'],
                 files=len(assets['files']),preprocess=data,recam=transfer,planned_frames=len(PAIRS),
                 source='dense_40k reconstruction for CPU preprocessing only',cuda_calls=0)
    save(CHECK,receipt,mutable=True)
    print('QWEN_CHECK',sha(CHECK),len(PAIRS),data['grid'],flush=True)


def hardware():
    def query(arg):
        return subprocess.check_output(['nvidia-smi',arg,'--format=csv,noheader'],text=True,timeout=15).strip()
    gpu=query('--query-gpu=name,uuid,memory.total,driver_version')
    require('GPU-' in gpu and len(gpu.splitlines())==1 and not query('--query-compute-apps=pid'),'GPU busy')
    require(shutil.disk_usage(ROOT).free>4<<30,'Low disk space')
    return dict(gpu=gpu,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def context():
    assets=artifacts()
    ck=read(CHECK)
    require(ck['verified'] and ck['code']==code() and ck['recipe']==RECIPE and ck['contract']==SPEC
            and ck['assets']==assets['revision'],'Run the CPU check')
    version,rows=inputs()
    manifest=read(NATIVE/'manifest.json')
    require(all(manifest[k]==v for k,v in SPEC.items()) and sha(NATIVE/'manifest.json')==version,'Native identity')
    require(len({r['rgb_sha256'] for r in rows})==len(rows),'Duplicate native images')
    recipe=dict(native_manifest=version,check=sha(CHECK),code=code(),recipe=RECIPE)
    device=hardware()
    return dict(binding=key(recipe),device=device,version=recipe,timesteps=ck['preprocess']['timesteps']),rows


def inspect(item,src,identity):
    require(item['identity']==identity and item['native_sha256']==src['sha256']
            and item['raw']==src['raw'] and item['camera']==src['camera'],'Frame substitution')
    state=read(item['input_path'])
    require(sha(item['input_path'])==item['input_sha256'] and state['source']==src
            and state['identity']==identity and state['generator'] and state['seed']==42
            and state['steps']==item['steps']==8,'Source state')
    times=item['times']
    require({k:len(v) for k,v in times.items()}==dict(text=1,encode=1,dit=8,decode=1),'Forward count')
    require(all(t>0 and math.isfinite(t) for seq in times.values() for t in seq)
            and math.isclose(sum(map(sum,times.values())),item['cuda_s'],abs_tol=1.e-6)
            and item['wall_s']+.05>=item['cuda_s'] and item['peak_reserved']>0,'CUDA timing')
    im=rgb(src)
    require(vae_digest(im)==state['vae'],'Condition pixels')
    check_images(item,im)


def summarize(rows):
    return dict(images=len(rows),forwards=8*len(rows),optimizer_updates=0,
                cuda_s=sum(x['cuda_s'] for x in rows),wall_s=sum(x['wall_s'] for x in rows),
                peak_reserved_bytes=max(x['peak_reserved'] for x in rows),
                alpha_nonopaque=sum(x['alpha_nonopaque'] for x in rows),
                mean_mae=sum(x['metrics']['mae'] for x in rows)/len(rows))


def publish(entry):
    path=OUT/str(entry['camera'])/('%03d.png'%entry['raw'])
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        os.link(entry['path'],path)
    require(sha(path)==entry['sha256'],'Stale published frame')
    row={k:entry[k] for k in ['camera','raw','sha256','rgb_sha256','native_sha256','metrics','cuda_s','steps']}
    return dict(row,path=str(path),record=key(entry),mode=entry['mode'])


class Run:
    def __init__(self,binding,rows):
        self.b=binding
        self.rows=rows
        self.root=STATE/binding['binding']
        self.eng=self.root/'engineering'/key(binding['device'])
        self.gate=self.eng/'smoke.json'
        self.engine=None
        self.process=time.time_ns()
        save(self.root/'version.json',binding['version'])

    def frame(self,phase,i,mode,restore=None,existing=False):
        formal=phase=='formal'
        src=self.rows[i]
        # Replay uses the same initial generator image state in a new process.
        identity=dict(version=self.b['binding'],phase='baseline' if restore else phase,index=i)
        if not formal:
            identity['device']=self.b['device']
        root=(self.root if formal else self.eng)/phase/f'{i:04d}'
        receipt=root/'complete.json'
        if receipt.exists():
            stamp=read(receipt)
            entry=stamp['entry']
            require(stamp['key']==key(entry) and entry['cold_restore']==bool(restore),'Receipt')
            require(formal or entry['mode']==mode,'Smoke mode drift')
            inspect(entry,src,identity)
            if formal:
                expected=self.root/'engineering'/key(entry['hardware'])/'smoke.json'
                require(sha(expected)==entry['smoke_sha256'] and read(expected)['mode']==entry['mode'],'Gate')
            return entry
        require(not existing,'Missing completed image '+str(root))
        if self.engine is None:
            self.engine=Engine(self.b['timesteps'])
        attempt=root/'attempts'/str(time.time_ns())
        save(attempt/'start.json',dict(device=self.b['device'],mode=mode,identity=identity))
        entry=self.engine.call(src,attempt,identity,mode,restore=restore)
        entry.update(execution=self.process,hardware=self.b['device'])
        if formal:
            entry['smoke_sha256']=sha(self.gate)
        inspect(entry,src,identity)
        save(receipt,dict(key=key(entry),entry=entry))
        print('QWEN_FRAME',phase,i,src['camera'],src['raw'],mode,
              round(entry['wall_s'],3),entry['peak_reserved'],flush=True)
        return entry

    def replay(self,bases,mode,existing):
        rows=[]
        for i,base in enumerate(bases):
            item=self.frame('replay_'+mode,i,mode,restore=base,existing=existing)
            require(item['execution']!=base['execution'],'No process restart')
            rows.append(item)
            if any(item[k]!=base[k] for k in ('input_sha256','rgba_pixel_sha256','rgb_sha256','metrics')):
                return rows,False
        return rows,True

    def engineering(self,existing=False):
        if not existing and not all((self.eng/'baseline'/f'{i:04d}'/'complete.json').exists() for i in range(3)):
            first=mp.get_context('spawn').Process(target=initial,args=(self.b,self.rows))
            first.start()
            first.join()
            require(first.exitcode==0,'First process failed')
        bases=[self.frame('baseline',i,'calibrate',existing=True) for i in range(3)]
        mode='layout' if all(x['trial']['use'] for x in bases) else 'original'
        fallback=self.eng/'layout_fallback.json'
        if fallback.exists():
            mode='original'
        try:
            replay,ok=self.replay(bases,mode,existing)
        except (RuntimeError,ValueError) as e:
            if existing or mode!='layout':
                raise
            replay,ok=[],False
            save(fallback,dict(reason=str(e)[:300],mode='original'))
        if not ok and mode=='layout':
            if not fallback.exists():
                save(fallback,dict(reason='RGBA mismatch',previous=[key(x) for x in replay],mode='original'))
            mode='original'
            replay,ok=self.replay(bases,mode,existing)
        require(ok,'Reference cold RGBA replay mismatch')
        nxt=self.eng/'handoff.json'
        if not nxt.exists():
            require(not existing,'Missing handoff')
            path=self.eng/'native0.json'
            save(path,self.rows[0])
            source=self.eng/'replay_{}'.format(mode)/'0000'
            # The receipt wraps the entry. Pass the actual cold image to the native video processor.
            save(source/'handoff_entry.json',replay[0])
            save(nxt,handoff(source/'handoff_entry.json',path))
        step=read(nxt)
        require(step['source_sha256']==replay[0]['sha256'] and step['condition_sha256']==self.rows[0]['sha256'],
                'ReCam transition')
        done=bases+replay
        seconds=sum(r['cuda_s'] for r in done)
        # Always cross one time boundary per camera in addition to cold replay.
        while seconds<600 or len(done)<9:
            i=len(done)-3
            row=self.frame('smoke',i,mode,existing=existing)
            seconds+=row['cuda_s']
            done.append(row)
            print('QWEN_SMOKE_SECONDS',round(seconds,3),flush=True)
        result=dict(binding=self.b['binding'],device=self.b['device'],mode=mode,
                    projections=[r['trial'] for r in bases],cold_rgb_and_rgba_equal=True,
                    restoration='Reload model and independent saved RNG, replay 8 steps from initial noise',
                    entries=[key(r) for r in done],recam=step,**summarize(done))
        save(self.gate,result)
        save(ROOT/'qwen_smoke.json',result,mutable=True)
        print('QWEN_GATE',mode,round(seconds,2),flush=True)
        return result

    def formal(self):
        require(self.gate.exists(),'Run smoke before formal')
        gate=self.engineering(existing=True)
        require(gate['cuda_s']>=600 and gate['cold_rgb_and_rgba_equal'],'Smoke')
        save(OUT/'version.json',self.b['version'])
        rows=[]
        entries=[]
        previous=0
        for i,src in enumerate(self.rows):
            prior=(self.root/'formal'/f'{i:04d}'/'complete.json').exists()
            entry=self.frame('formal',i,gate['mode'])
            rows.append(publish(entry))
            entries.append(entry)
            previous+=int(prior)
            save(ROOT/'qwen_progress.json',dict(completed=len(rows),reused=previous,total=len(PAIRS),
                 last=rows[-1],mode=gate['mode'],binding=self.b['binding']),mutable=True)
        require(len({r['rgb_sha256'] for r in rows})==len(PAIRS),'Duplicate outputs')
        require(self.b['version']['native_manifest']==sha(NATIVE/'manifest.json') and code()==self.b['version']['code'],
                'Inputs or code changed during execution')
        final=dict(route='qwen',native_manifest_sha256=self.b['version']['native_manifest'],
                   binding=self.b['binding'],scene=SPEC['scene'],checkpoint=CHECKPOINT,rows=rows,
                   canvas_wh=list(SIZE),recipe=RECIPE,formal=summarize(entries),
                   smoke_sha256=sorted({x['smoke_sha256'] for x in entries}))
        save(OUT/'manifest.json',final)
        print('QWEN_COMPLETE',len(rows),sha(OUT/'manifest.json'),flush=True)


def initial(binding,rows):
    run=Run(binding,rows)
    for i in range(3):
        run.frame('baseline',i,'calibrate')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['check','smoke','formal'])
    mode=p.parse_args().stage
    STATE.mkdir(exist_ok=True)
    with (STATE/'worker.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='check':
            check()
        else:
            runner=Run(*context())
            if mode=='smoke':
                runner.engineering()
            else:
                runner.formal()
