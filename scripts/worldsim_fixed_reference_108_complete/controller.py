"""固定参考108帧续作：真实smoke、精确恢复、正式推理、CPU验收；交付前不关机。"""
from pathlib import Path
import os,sys,subprocess,json,time,traceback,hashlib,shutil
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from motion_proj.worldsim_v9.reference_probe import read,write,prediction
from motion_proj.worldsim_v9.history_probe_runtime import complete_pairs
PY='/root/autodl-tmp/envs/qwen-image21/bin/python';SOURCE=ROOT.parent/'shadow_takeover_20261201'
ENV=os.environ.copy();ENV.update(PYTHONPATH=':'.join([str(ROOT/'code'),str(ROOT.parent/'S1_qwen_probe_20261201/compat'),str(ROOT.parent/'S1_qwen_probe_20261201/runtime')]),
 HF_HUB_OFFLINE='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

def status(phase,**kw):write(ROOT/'status.json',dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),power_policy='OFF_AFTER_VERIFIED_DELIVERY',**kw))
def records(root):
    return [read(p.with_suffix('.json')) for j in read(root/'manifest.json')['jobs'] if not j['bypass'] and (p:=root/j['output']).is_file() and p.with_suffix('.json').is_file() and read(p.with_suffix('.json')).get('status')=='prediction_complete']
def invoke(name,args,cpu=False):
    env=ENV.copy()
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/f'logs/{name}.log').open('ab') as log:
        p=subprocess.Popen([PY,'-Bu',*map(str,args)],stdout=log,stderr=subprocess.STDOUT,env=env)
        while p.poll() is None:
            write(ROOT/'active_child.json',dict(pid=p.pid,name=name,args=list(map(str,args)),heartbeat_unix=time.time()));time.sleep(5)
        if p.returncode:raise RuntimeError(f'{name} exit={p.returncode}; logs/{name}.log')
def infer(name,root,limit):
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<23*1024:raise MemoryError(f'free GPU memory {free}MiB below23GiB; no preemption')
    invoke(name,['-m','motion_proj.worldsim_v9.reference_inference','--run',root,'--group','C','--limit',limit,
      '--model','/root/autodl-tmp/models/Qwen/Qwen-Image-2.1','--model-receipt','/root/autodl-tmp/models/Qwen/Qwen-Image-2.1/download_receipt_20261201.json','--cap-gib',27])
def evaluate(name,run,groups,frames=None):
    args=['-m','motion_proj.worldsim_v9.reference_evaluation','--run',run,'--exports',run/'exports','--source-s1',SOURCE,'--output',ROOT/name,'--groups',*groups]
    if frames:args+=['--frames',*frames]
    invoke(name,args,True)
def compare(a,b):
    import numpy as np
    from PIL import Image
    with Image.open(a) as x,Image.open(b) as y:return int(np.abs(np.asarray(x).astype(int)-np.asarray(y).astype(int)).max())
def ledger():
    sections={}
    for name in ['smoke','smoke_replay','run']:
        if not (ROOT/name/'manifest.json').exists():continue
        rows=records(ROOT/name)
        sections[name]={'new_calls':sum(x.get('generated_here',True) for x in rows),'reused_calls':sum(not x.get('generated_here',True) for x in rows),'new_steps':sum(x['num_steps'] for x in rows if x.get('generated_here',True)),'seconds':sum(x.get('seconds',0) for x in rows),'peak_reserved_gib':max((x.get('peak_reserved_gib',0) for x in rows),default=0)}
    write(ROOT/'inference_ledger.json',dict(sections=sections,new_training_updates=0,new_scene_updates=0,new_PE_calls=0))
def main():
    sm=ROOT/'smoke';run=ROOT/'run'
    status('REAL_SMOKE_FIRST4');infer('smoke_first4',sm,4)
    status('REAL_SMOKE_RESTORE');infer('smoke_resume2',sm,2)
    assert len(records(sm))==6
    evaluate('smoke_metrics',sm,['C'],[41,57,58])
    replay=ROOT/'smoke_replay'
    if not replay.exists():
        replay.mkdir();shutil.copytree(sm/'assets',replay/'assets',copy_function=os.link)
        m=read(sm/'manifest.json');m['jobs']=[j for j in m['jobs'] if j['raw']==41 and j['layer']=='a20'];m['compose_after_prediction']=False;write(replay/'manifest.json',m)
    status('REAL_SMOKE_EXACT_REPLAY');infer('smoke_exact_replay',replay,1)
    e1=compare(sm/prediction('C','static',41),run/prediction('C','static',41));e2=compare(sm/prediction('C','a20',41),replay/prediction('C','a20',41))
    assert e1==0 and e2==0,(e1,e2)
    ledger();write(ROOT/'smoke_acceptance.json',dict(passed=True,calls=6,steps=240,fresh_replay_calls=1,old_static41_RGBA_error=e1,new_actor41_replay_RGBA_error=e2,process_restore=True,native_composition=True,evaluation=True))
    status('FORMAL_FIRST_CALL');infer('formal_first1',run,1)
    err=compare(sm/prediction('C','a20',41),run/prediction('C','a20',41));assert err==0
    write(ROOT/'formal_entry_replay.json',dict(raw=41,layer='a20',max_RGBA_error=err,passed=True,counts_as_formal_call=True))
    while True:
        rows=records(run);new=sum(x.get('generated_here',True) for x in rows);progress=complete_pairs(run,'C')
        status('FORMAL_GENERATION',new_calls=new,new_target=117,complete_frames=progress['frames']);ledger()
        if new==117:break
        infer(f'formal_after_{new:03d}',run,min(12,117-new))
    assert complete_pairs(run,'C')['frames']==108
    status('FULL_CPU_EVALUATION');evaluate('metrics',run,['C','N'])
    from motion_proj.worldsim_v9.reference_texture import diagnose
    if not (ROOT/'texture_metrics').exists():diagnose(run,run/'exports',SOURCE,ROOT/'texture_metrics',groups=('C','N'))
    current={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'code').rglob('*.py')};assert current==read(ROOT/'source_snapshot.json')
    ledger();write(ROOT/'source_validation.json',dict(passed=True,files=len(current)))
    status('GENERATION_AND_EVALUATION_COMPLETE',frames=108,new_formal_calls=117)

if __name__=='__main__':
    try:main()
    except Exception as e:
        ledger();status('STOPPED_MEMORY_INSUFFICIENT' if isinstance(e,MemoryError) else 'FAILED',error=repr(e),traceback=traceback.format_exc());raise
