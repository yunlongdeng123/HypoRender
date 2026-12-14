"""只运行当前授权的固定参考 C 扩展，不接管其他任务或电源。"""
import json, os, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(os.environ.get('WORLDSIM_FIXED_REFERENCE_ROOT', Path(__file__).resolve().parent)).resolve()
RUN = ROOT / 'run'
SOURCE = ROOT.parent / 'S1_dual_qwen_199_20261202'
S1 = ROOT.parent / 'shadow_takeover_20261201'
sys.path.insert(0, str(ROOT/'code'))
from motion_proj.worldsim_v9.reference_probe import read, write, prediction
from motion_proj.worldsim_v9.fixed_reference_extension import finalize_frame

ENV = os.environ.copy()
ENV.update(PYTHONPATH=':'.join([str(ROOT/'code'),str(ROOT.parent/'S1_qwen_probe_20261201/compat'),str(ROOT.parent/'S1_qwen_probe_20261201/runtime')]),
           HF_HUB_OFFLINE='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
PY='/root/autodl-tmp/envs/qwen-image21/bin/python'

def status(phase, **kw):
    write(ROOT/'status.json',dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),power_policy='KEEP_ON',**kw))

def invoke(name, args, cpu=False):
    env=ENV.copy()
    if cpu: env['CUDA_VISIBLE_DEVICES']=''
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/f'logs/{name}.log').open('a') as log:
        proc=subprocess.Popen([PY,'-Bu',*map(str,args)],env=env,stdout=log,stderr=subprocess.STDOUT)
        write(ROOT/'active_child.json',dict(pid=proc.pid,name=name,args=[str(x) for x in args],started_unix=time.time()))
        rc=proc.wait()
    if rc: raise RuntimeError(f'{name} exit={rc}; see logs/{name}.log')

def memory_gate(stage):
    values=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip()
    free,used,total=map(int,values.split(','))
    write(ROOT/f'evidence/{stage}_memory.json',dict(free_mib=free,used_mib=used,total_mib=total,unix=time.time(),minimum_free_gib=23))
    if free < 23*1024: raise MemoryError(f'显存余量不足，按用户要求停止新调用: {free}MiB free')

def infer(name, root, count):
    memory_gate(name)
    invoke(name,['-m','motion_proj.worldsim_v9.reference_inference','--run',root,'--group','C','--limit',count,
                 '--model','/root/autodl-tmp/models/Qwen/Qwen-Image-2.1',
                 '--model-receipt','/root/autodl-tmp/models/Qwen/Qwen-Image-2.1/download_receipt_20261201.json','--cap-gib',22])

def completed():
    m=read(RUN/'manifest.json')
    jobs=m['jobs']
    calls=[]
    for j in jobs:
        p=(RUN/j['output']).with_suffix('.json')
        if p.exists() and read(p).get('status')=='prediction_complete':calls.append(read(p))
    ready=[]
    for raw in m['frame_ids']:
        if all((RUN/prediction('C',layer,raw)).is_file() for layer in ('static','a20')):
            finalize_frame(RUN,SOURCE,raw)
            ready.append(raw)
    write(ROOT/'progress.json',dict(frame_ids=ready,frames=len(ready),target=108,new_completed_calls=len(calls),
         new_steps=sum(x['num_steps'] for x in calls),seconds=sum(x['seconds'] for x in calls),
         max_reserved_gib=max((x['peak_reserved_gib'] for x in calls),default=0),unix=time.time()))
    return calls,ready

def main():
    import numpy as np
    from PIL import Image
    t=time.time()
    write(ROOT/'authorization.json',dict(user_request='固定扩散基线优先扩展约100帧；显存足够才启动；不够先不弄',power_policy='KEEP_ON',history57='DEFERRED',unix=t))
    status('SMOKE_FIRST_4_CALLS')
    infer('smoke_first4',ROOT/'smoke',4)
    status('SMOKE_PROCESS_RESTORE_AND_CONTINUE')
    infer('smoke_restored2',ROOT/'smoke',2)
    for raw in (11,12,57):finalize_frame(ROOT/'smoke',SOURCE,raw)
    invoke('smoke_evaluate',['-m','motion_proj.worldsim_v9.reference_evaluation','--run',ROOT/'smoke',
          '--exports',ROOT/'smoke/exports','--source-s1',S1,'--output',ROOT/'smoke_metrics','--groups','C','--frames',11,12,57],cpu=True)
    sm=[]
    for j in read(ROOT/'smoke/manifest.json')['jobs']:
        x=read((ROOT/'smoke'/j['output']).with_suffix('.json'))
        assert x['num_steps']==40 and all(v['shape'][1]==4 for v in x['condition_vae'])
        sm.append(x)
    write(ROOT/'smoke_acceptance.json',dict(engineering_pass=True,calls=len(sm),steps=sum(x['num_steps'] for x in sm),
         seconds=sum(x['seconds'] for x in sm),wall_seconds=time.time()-t,
         max_reserved_gib=max(x['peak_reserved_gib'] for x in sm),restart_after4=True,native_composition=True,evaluation=True))
    status('FORMAL_ENTRY_EXACT_REPLAY')
    infer('formal_first1',RUN,1)
    with Image.open(ROOT/'smoke/groups/C/02_background/raw011.png') as a, Image.open(RUN/'groups/C/02_background/raw011.png') as b:
        error=int(np.abs(np.asarray(a).astype(int)-np.asarray(b).astype(int)).max())
    write(ROOT/'formal_first_prediction_replay.json',dict(max_RGBA_error=error,passed=error==0,counts_as_formal_call=True))
    if error:raise ValueError('首个正式调用与 smoke 不精确，保留现场停止')
    while True:
        calls,frames=completed()
        status('FORMAL_GENERATION',completed_calls=len(calls),completed_frames=len(frames),target_calls=178)
        if len(calls)==178:break
        infer(f'formal_batch_after_{len(calls):03d}',RUN,min(12,178-len(calls)))
    status('CPU_EVALUATION',completed_frames=108)
    invoke('evaluate_108',['-m','motion_proj.worldsim_v9.reference_evaluation','--run',RUN,'--exports',RUN/'exports',
          '--source-s1',S1,'--output',ROOT/'metrics','--groups','C','N'],cpu=True)
    calls,frames=completed()
    assert len(frames)==108
    write(ROOT/'inference_ledger.json',dict(new_formal_calls=len(calls),new_formal_steps=sum(x['num_steps'] for x in calls),
         engineering_smoke_calls=6,engineering_smoke_steps=240,reused_prior_calls=35,reused_prior_steps=1400,
         scene_updates=0,model_updates=0,new_PE_calls=0,power_policy='KEEP_ON'))
    status('GPU_AND_CPU_EVALUATION_COMPLETE',completed_frames=108,wall_seconds=time.time()-t)

if __name__=='__main__':
    try:main()
    except Exception as error:
        status('STOPPED_MEMORY_INSUFFICIENT' if isinstance(error,MemoryError) or 'out of memory' in str(error).lower() else 'STOPPED_ENGINEERING_FAILURE',
               error=repr(error),traceback=traceback.format_exc())
        raise
