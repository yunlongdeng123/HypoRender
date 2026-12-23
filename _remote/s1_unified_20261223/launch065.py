"""Explicit stages. No daemon or auto-launch. Run with drivingeditor Python."""
import argparse,fcntl,os,subprocess,math
from collections import Counter
from assemble import *

CPU=PY.parents[2]/'hyporender-cpu/bin/python'
LOCK=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
STEPS=(5000,10000,20000,25000,30000,35000,40000)
SOURCES=('assemble','test065','views065','prepare065','priors','capture','launch065',
         'replay065','compare065','optics_check','clock_check','bridge692')


def identity():
    assert __debug__ and CPU.is_file() and PY.is_file()
    assembly=read(D/'assembly.json')
    assert assembly['builder']==sha(A/'assemble.py')
    for name,digest in assembly['runtime'].items():
        assert sha(R/name)==digest,name
    for key in ('capture','views065'):
        assert sha(A/(key+'.py'))==sha(R/'base_code'/(key+'.py'))
    audit=read(D/'test065.json')
    assert audit['source']==sha(A/'test065.py') and audit['assembly']==sha(D/'assembly.json')
    assert audit['sampler_exact']==960 and audit['test']==audit['blocked_holdouts']==117
    args=read(R/'config_C.json')
    assert args['unified_sha']==sha(D/'obs/all.json') and args['unified_priors']==sha(D/'priors.json')
    obs=read(D/'obs/all.json')
    assert obs['train']==480 and obs['views']==597
    for key,digest in obs['files'].items():assert sha(A/key)==digest
    for row in obs['rows']:
        p=D/'obs/065'/f"{row['raw']:03d}_{row['camera']}.npz"
        assert sha(p)==row['sha256'],p
    frozen={f'{raw:03d}':sha(Path(args['editable_observations'])/f'observations/{raw:03d}.json') for raw in range(199)}
    assert hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()==audit['seed']['obs_binding']
    priors=read(D/'priors.json')
    assert len(priors['asset_sha256'])==720 and not priors['validation_RGB_used']
    for key,digest in priors['asset_sha256'].items():assert sha(R/key)==digest,key
    for key,digest in read(D/'optics_check.json')['sha256'].items():assert sha(key)==digest,key
    assert read(D/'control/summary.json')['source']==sha(A/'compare065.py')
    assert read(D/'bridge692.json')['files']['capture']==sha(A/'capture.py')
    assert read(D/'bridge692.json')['files']['adapter']==sha(A/'bridge692.py')
    assert sha(args['capture_box_mask'])==read(Path(args['capture_box_receipt']))['native_mask_sha256']
    assert args['position_lr_max_steps']==30000 and args['seed']==0
    old=A.parent/'scene065_consistency_20261221'
    paths=[A/(key+'.py') for key in SOURCES]+[D/(key+'.json') for key in
        ('assembly','test065','clock_check','optics_check','bridge692','control/summary','priors','obs/all')]
    paths+=[B/'ops/run_front3.py',Path(args['capture_box_receipt']),old/'omni/visual.py',old/'alignment.py',old/'control.py']
    check={str(p):sha(p) for p in paths}
    for key in SOURCES:compile((A/(key+'.py')).read_text(),key,'exec')
    return dict(hash=hashlib.sha256(json.dumps(check,sort_keys=True).encode()).hexdigest(),files=check)


def hardware():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Single real GPU required')
    result=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if processes.strip():raise RuntimeError('GPU already in use')
    return dict(gpu=result.strip(),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),torch=str(torch.__version__))


def checkpoint(path):
    info=read(path.with_suffix('.pt.json'))
    assert info['status']=='COMPLETE_STATE_SAVED' and info['bytes']==path.stat().st_size and info['sha256']==sha(path)
    return path


def call(folder,cmd):
    with folder.open('x') as log:
        subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,check=True,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2'))


def train(root,tag,method,phase,goal,anchor=None,shared=False,minimum=0):
    path=root/tag
    cfg=dict(method=method,phase=phase,goal=goal,anchor=str(anchor),shared=shared,minimum=minimum)
    if anchor:checkpoint(anchor)
    if path.exists():
        assert read(path/'request.json')==cfg
    else:
        if shutil.disk_usage(D).free<8*2**30:raise RuntimeError('Check spare SSD space before the next stage')
        path.mkdir()
        save(path/'request.json',cfg)
        cmd=[PY,'-Bu',R/'code/train.py','--method',method,'--phase',phase,'--until',goal,'--output',path,
             '--checkpoint-only','--shadow-geometry','R','--shadow-objective','domain' if method=='SH' else 'legacy']
        if anchor:cmd+=['--resume',anchor]
        if shared:cmd+=['--shared']
        if minimum:cmd+=['--min-seconds',minimum]
        call(path/'run.log',cmd)
    proof=read(path/'finished.json')
    assert proof['step']>=goal and (minimum or proof['step']==goal)
    assert proof['counters']['smoke']==(phase in ['smoke','replay'])
    assert proof['training_cuda_event_seconds']>=minimum and proof['counters']['optimizer_updates']==proof['step']
    trace=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    start=read(anchor.with_suffix('.pt.json'))['step'] if anchor else 0
    assert [r['step'] for r in trace]==list(range(start+1,proof['step']+1))
    assert all(math.isfinite(r['loss']) and r['raw']%5!=4 and r['memory_peak_mib']>0 for r in trace)
    if not anchor:
        assert read(path/'capture_box_initialization.json')['rows_after']==443079
    return checkpoint(Path(proof['checkpoint'])),trace,proof


def review(root,path,smoke):
    out=root/('eval_'+path.stem)
    if not (out/'eval.json').exists():
        call(root/(out.name+'.log'),[PY,'-Bu',A/'replay065.py',path,out,'smoke' if smoke else 'formal'])
    assert read(out/'eval.json')['source']==sha(path)
    if not (out/'score/visual.json').exists():
        call(root/(out.name+'.metrics.log'),[CPU,'-Bu',A/'compare065.py',out])
    n=18 if smoke else 597
    assert read(out/'score/visual.json')['count']==n and read(out/'score/summary.json')['views']==n
    return str(out)


def smoke(root,bind):
    sys.path.insert(0,str(B/'ops'))
    from run_front3 import equal_saved_state
    warm,tr,pr=train(root,'smoke_R','R','smoke',2000)
    cut=warm.parent/'complete_000600.pt'
    repeat,again,_=train(root,'restore_R','R','replay',611,cut)
    equal=equal_saved_state(cut,repeat.parent/'restore_probe_complete.pt')
    diffs=[]
    for a,b in zip(again,tr[600:611]):
        assert (a['observation_id'],a['time_shift'])==(b['observation_id'],b['time_shift'])
        diffs.append(abs(a['loss']-b['loss']))
    assert len(diffs)==11 and max(diffs)<=.002
    transition,extra,last=train(root,'transition_SH','SH','replay',2001,warm,True,max(0,600-pr['training_cuda_event_seconds']))
    seconds=pr['training_cuda_event_seconds']+last['training_cuda_event_seconds']
    assert seconds>=600 and last['origin']['shared_updates']==2000
    draws=Counter(x['camera_name'] for x in tr+extra)
    assert len(draws)==3 and extra[-1]['shadow_active'] and pr['counters']['deletion_forwards']>0
    result=review(root,transition,True)
    save(root/'smoke_passed.json',dict(binding=bind,cuda_seconds=seconds,full_restore=equal,draws=draws,
        replay_loss_diff=diffs,peak_mib=max(v['memory_peak_mib'] for v in tr+extra),
        engineering_updates=len(tr)+len(extra)+len(again),formal_updates=0,evaluation=result))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['check','smoke',*map(str,STEPS)])
    ap.add_argument('--attempt',default='r1')
    opt=ap.parse_args()
    assert opt.attempt.isidentifier() and __debug__
    spec=identity()
    if opt.stage=='check':
        save(D/'ready.json',dict(**spec,status='CPU_ONLY',training_updates=0,gpu_calls=0,auto_start=False,
            formal_candidates=[35000,40000],next_stage='smoke',expected_steps=STEPS))
        print('CPU verified',spec['hash'])
        return
    assert read(D/'ready.json')['hash']==spec['hash']
    with LOCK.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bind=dict(cpu=spec['hash'],**hardware())
        root=D/'runs'/spec['hash']/opt.attempt
        root.mkdir(exist_ok=True,parents=True)
        if (root/'bind.json').exists():assert read(root/'bind.json')==bind
        else:save(root/'bind.json',bind)
        if opt.stage=='smoke':
            smoke(root,bind)
            return
        gate=read(root/'smoke_passed.json')
        assert gate['binding']==bind and gate['cuda_seconds']>=600
        goal=int(opt.stage)
        if goal==5000:anchor,_,_=train(root,'formal_R','R','warmup',2000)
        else:
            prev=STEPS[STEPS.index(goal)-1]
            receipt=read(root/f'passed_{prev}.json')
            anchor=checkpoint(Path(receipt['path']))
            assert receipt['sha256']==sha(anchor)
        p,_,proof=train(root,'formal_'+opt.stage,'SH','formal',goal,anchor,goal==5000)
        assert not proof['counters']['smoke']
        report=review(root,p,False)
        save(root/f'passed_{goal}.json',dict(path=str(p),sha256=sha(p),evaluation=report,steps=goal))


if __name__=='__main__':main()

