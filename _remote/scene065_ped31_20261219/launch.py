"""Single-GPU supervisor. Never runs without --execute. No power commands."""
import sys,os,json,subprocess as sp,shutil,argparse,time,math,fcntl
from pathlib import Path
from core.spec import ROOT as P, BASE, RUNTIME as R, verify,sha

def read(p):return json.loads(Path(p).read_bytes())
def records(run):return [json.loads(row) for row in (run/'steps.jsonl').read_text().splitlines()]
def write(path,record):
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(record,indent=1,allow_nan=False));tmp.replace(path)

def checkpoint(run,step):
    path=run/f'complete_{step:06}.pt'
    return checked(path)

def checked(path):
    receipt=read(str(path)+'.json')
    assert path.stat().st_size==receipt['bytes'] and sha(path)==receipt['sha256']
    return path

def equal(before,after):
    # Separate process. Avoid carrying the training CUDA context into the reload.
    import importlib.util
    spec=importlib.util.spec_from_file_location('native_check',BASE/'ops/run_front3.py')
    job=importlib.util.module_from_spec(spec);spec.loader.exec_module(job)
    job.ROOT=R
    return job.equal_saved_state(before,after)

def train(folder,name,phase,until,resume=None,seconds=0,shared=False):
    out=folder/name
    if out.exists():raise FileExistsError(out)
    warm=name.startswith('r_')
    cmd=[sys.executable,'-B','-u',str(R/'code/train.py'),'--method','R' if warm else 'SH','--phase',phase,
         '--output',str(out),'--until',str(until),'--min-seconds',str(seconds),'--shadow-geometry','R',
         '--shadow-objective','legacy' if warm else 'domain','--checkpoint-only']
    if resume:cmd+=['--resume',str(resume)]
    if shared:cmd+=['--shared']
    write(folder/'status.json',dict(running=name,cmd=cmd,time=time.time()))
    with (folder/(name+'.log')).open('x') as log:
        sp.run(cmd,cwd=R,stdout=log,stderr=sp.STDOUT,check=True)
    proof=read(out/'finished.json')
    assert proof['step']==until or seconds and proof['step']>=until
    assert proof['counters']['optimizer_updates']==proof['step']
    if not resume:assert read(out/'person_initial.json')['optimizer_updates']==0
    checkpoint(out,proof['step'])
    return out,proof

def ledger(lst,stop):
    if [r['step'] for r in lst]!=list(range(1,stop+1)):raise RuntimeError('steps')
    if not all(r['raw']%5!=4 and math.isfinite(r['loss']) and r['memory_peak_mib']>0 for r in lst):
        raise RuntimeError('loss/split')
    rounds=[(x['raw'],x['camera_name']) for x in lst]
    for start in range(0,len(rounds)-479,480):
        if len(set(rounds[start:start+480]))!=480:raise RuntimeError('missing camera or frame')
    obs=[r['stats'] for r in lst if r['stats'].get('ped_pixels',0)]
    if not obs or not all(math.isfinite(v['ped_grad_norm']) for v in obs) or max(v['ped_grad_norm'] for v in obs)<=0:
        raise RuntimeError('person gradients')
    return dict(draws=len(lst),person_updates=len(obs),peak_reserved_mib=max(v['memory_reserved_mib'] for v in lst),
        peak_allocated_mib=max(v['memory_peak_mib'] for v in lst),
        seconds=sum(v['iteration_wall_seconds'] for v in lst),cuda_seconds=sum(v['iteration_cuda_event_seconds'] for v in lst))

def run(folder,key,device,smoke_only):
    r,_=train(folder,'r_smoke','smoke',2000)
    anchor=checkpoint(r,600)
    replay,_=train(folder,'r_replay','replay',611,resume=anchor)
    counts=equal(anchor,checked(replay/'restore_probe_complete.pt'))
    a=records(r)
    b=records(replay)
    assert len(b)==11
    diffs=[]
    for expected,actual in zip(a[600:611],b):
        assert all(expected[k]==actual[k] for k in ('step','raw','camera_name','time_shift'))
        diffs.append(abs(expected['loss']-actual['loss']))
    assert max(diffs)<=.002
    warm=ledger(a,2000)
    sh,p=train(folder,'sh_transition','replay',2001,resume=checkpoint(r,2000),
               seconds=max(0.,600.-warm['seconds']),shared=True)
    trial=ledger(a+records(sh),p['step'])
    assert trial['seconds']>=600 and trial['cuda_seconds']>0
    assert p['origin']['shared_updates']==2000 and p['counters']['smoke']
    check=read(sh/'review_four/metrics.json')
    assert check['engineering_ok'] and check['frames']==12
    assert read(sh/'review_holdout/metrics.json')['engineering_ok']
    assert key==verify()
    write(folder/'smoke_passed.json',dict(**trial,binding=key,gpu=device,restored=counts,loss_diffs=diffs,
          replay=ledger_replay(b),formal_updates=0,engineering_updates=p['step']+len(b),four=check['decision']))
    if smoke_only:return
    start,_=train(folder,'r_formal','warmup',2000)
    end,proof=train(folder,'sh_5k','formal',5000,resume=checkpoint(start,2000),shared=True)
    rows=records(start)+records(end)
    formal=ledger(rows,5000)
    assert not proof['counters']['smoke'] and proof['origin']['shared_updates']==2000
    assert proof['counters']['person_updates']==formal['person_updates']
    assert all(read(end/('review_'+s)/'metrics.json')['engineering_ok'] for s in ['four','holdout','a27','edge','edge_val'])
    write(folder/'formal.json',dict(**formal,binding=key,formal_updates=5000,next='review four before short clip',
          checkpoint=str(checkpoint(end,5000)),promoted=False))

def ledger_replay(b):
    return dict(count=len(b),seconds=sum(v['iteration_wall_seconds'] for v in b))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--smoke-only',action='store_true')
    opt=ap.parse_args()
    key=verify()
    check=read(P/'checks/cpu.json')
    if check['binding']!=key or check['status']!='CPU_CHECKS_PASSED':raise RuntimeError('recheck inputs')
    if not opt.execute:
        print('PLAN ONLY',key, 'R smoke, 600->611 replay, R2000->SH, fresh R->SH 5000, four, STOP')
        return
    if sys.flags.optimize:raise RuntimeError('assertions required')
    gpu=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
    if len(gpu)!=1 or int(gpu[0].split(',')[-1])<20000:raise RuntimeError('single device and 20 GiB available for smoke')
    if shutil.disk_usage(P).free<22_000_000_000:raise RuntimeError('need scratch space')
    cap=Path('/sys/fs/cgroup/memory.max')
    if cap.exists() and cap.read_text().strip()!='max' and int(cap.read_text())<16*2**30:raise RuntimeError('insufficient host memory')
    os.environ.update(PED31_RUN=key,PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TMPDIR=str(R/'tmp'))
    with (P/'exclusive.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder=P/'runs'/str(time.time_ns());folder.mkdir(parents=True)
        marker=folder/'active.lock';marker.write_text(str(os.getpid()))
        try:
            run(folder,key,gpu[0],opt.smoke_only)
            write(folder/'status.json',dict(finished=True,stop='smoke' if opt.smoke_only else 'review_5k'))
        except Exception as ex:
            write(folder/'failed.json',dict(error=str(ex),time=time.time()));raise
        finally:marker.unlink(missing_ok=True)

if __name__=='__main__':main()
