"""GPU-aware continuation of the sealed 5K run. Runs independently of the SSH client."""
from worker import *
import math, traceback
status=H/'queue.json'
gate=H/'extension_smoke_passed.json'
stages=('four','holdout','a27','edge','edge_val')
worker=E/'worker.py'
gpu_id='GPU-1d320ce0-77bd-4246-8959-f4a3dea44ec4'

def note(state,**detail):
    record=dict(state=state,ts=time.time(),pid=os.getpid(),**detail)
    write(status,record)
    print(json.dumps(record),flush=True)

def usable():
    gpu,free=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
    if gpu!=gpu_id:raise RuntimeError('GPU changed, need revalidation')
    return int(free)

def wait_gpu(start):
    good=0
    while good<3:
        free=usable()
        good=good+1 if free>=20000 else 0
        if good==1 or good==0:note('waiting_for_gpu',start=start,free_mib=free)
        if good<3:time.sleep(3 if good else 45)

def prefix():
    old=Q/'runs/1797697599953892924'
    rows=job.records(old/'r_formal')[:1000]+job.records(F/'r_formal')+job.records(F/'sh_5k')
    job.ledger(rows,5000)
    return rows

def validate(run):
    fin=read(run/'finished.json')
    last=fin['step']
    assert read(run/'exit_ok.json')['step']==last
    assert fin['counters']['optimizer_updates']==last
    assert all(read(run/('review_'+s)/'metrics.json')['engineering_ok'] for s in stages)
    assert read(run/'review_four/metrics.json')['frames']==12
    job.checkpoint(run,last)
    return fin

def next_dir(mode):
    n=1
    while (H/f'{mode}_{n:03}').exists() or (E/f'{mode}_{n:03}.log').exists():n+=1
    return H/f'{mode}_{n:03}'

def run_job(mode,ck):
    start=read(str(checked(ck))+'.json')['step']
    wait_gpu(start)
    target=next_dir(mode)
    log=E/(target.name+'.log')
    cmd=[sys.executable,'-B','-u',str(worker),mode,target.name,str(ck)]
    with log.open('x') as f:
        proc=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,cwd=E)
        note(mode,run=target.name,worker_pid=proc.pid,start=start,until=35000 if mode=='formal' else 5211)
        rc=proc.wait()
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-9000))
        tail=f.read().decode('utf8','replace')
    if rc and rc not in (73,-9,137) and 'out of memory' not in tail.lower() and 'CUBLAS_STATUS_ALLOC_FAILED' not in tail:
        raise RuntimeError((target.name,rc,tail[-850:]))
    if rc:
        note('retry_after_memory_pressure',run=target.name,exit_code=rc)
        time.sleep(40)
    return target,rc

def wait_worker():
    with (Q/'exclusive.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)

def short_check(rows):
    if gate.exists():
        assert read(gate)['worker']==sha(worker) and read(gate)['binding']==KEY
        return
    note('verifying_extension_smoke',formal_goal=35000)
    wait_worker()
    smoke=sorted(H.glob('smoke_*[0-9]'))[-1]
    while not (smoke/'exit_ok.json').exists():
        msg=(E/(smoke.name+'.log')).read_text(errors='replace')[-3000:]
        if not any(x in msg.lower() for x in ['out of memory','yield_after_valid_save','cublas_status_alloc_failed']):
            raise RuntimeError(msg[-650:])
        smoke,_=run_job('smoke',P)
    s=validate(smoke)
    a=job.records(smoke)
    job.ledger(rows+a,s['step'])
    wall=sum(r['iteration_wall_seconds'] for r in a)
    cuda=sum(r['iteration_cuda_event_seconds'] for r in a)
    assert wall>=600 and cuda>0 and s['step']>=5211
    anchor=job.checkpoint(smoke,5200)
    replay=next((p for p in H.glob('replay_*') if (p/'exit_ok.json').exists() and
        read(p/'continuation.json')['parent']==sha(anchor)),None)
    if not replay:
        while True:
            replay,rc=run_job('replay',anchor)
            if not rc:break
    assert validate(replay)['step']==5211
    restored=job.equal(anchor,checked(replay/'restore_probe_complete.pt'))
    b=job.records(replay)
    assert len(b)==11
    diff=[]
    for x,y in zip(a[200:211],b):
        assert all(x[k]==y[k] for k in ('step','camera_name','raw','time_shift'))
        diff.append(abs(x['loss']-y['loss']))
    assert max(diff)<=.002
    proof=dict(binding=KEY,worker=sha(worker),smoke=smoke.name,replay=replay.name,
        engineering_updates=len(a)+len(b),seconds=wall,cuda_seconds=cuda,restored=restored,
        loss_diffs=diff,peak_mib=max(x['memory_reserved_mib'] for x in a),
        anchor=sha(anchor),gpu=gpu_id,formal_source=BASE_SHA,reviews=list(stages))
    write(gate,proof)
    note('extension_verified',smoke_seconds=wall,loss_max=max(diff))

def valid_checkpoint(run):
    candidates=list(run.glob('complete_*.pt'))+list((run/'rolling').glob('step_*.pt'))
    for p in sorted(candidates,key=lambda x:x.name[-9:],reverse=True):
        try:
            meta=read(str(p)+'.json')
            assert meta['method']=='SH' and int(p.stem.split('_')[-1])==meta['step']
            checked(p)
        except (ValueError,FileNotFoundError,AssertionError,KeyError):continue
        if p.parent.name=='rolling':p=link(p,run/p.name)
        return p,meta['step']
    return None,0

def formal(rows):
    ck=P
    start=5000
    segs=[]
    while True:
        past=sorted(H.glob('formal_*[0-9]'))
        if len(segs)<len(past):
            run=past[len(segs)]
        else:
            run,rc=run_job('formal',ck)
        record=read(run/'continuation.json')
        assert record['parent']==sha(ck) and record['first']==start
        new,stop=valid_checkpoint(run)
        data=run/'steps.jsonl'
        newrows=[json.loads(v) for v in data.read_bytes().splitlines(keepends=True) if v.endswith(b'\n')] if data.exists() else []
        count=max(0,stop-start)
        if count:
            assert len(newrows)>=count
            rows+=newrows[:count]
            metrics=job.ledger(rows,stop)
            ck=new
        segs.append(dict(directory=run.name,start=start,until=start+count,completed=len(newrows),
            discarded=len(newrows)-count,sha256=sha(ck)))
        start+=count
        write(H/'segments.json',dict(effective=start,segments=segs))
        if start==35000:
            proof=validate(run)
            assert proof['step']==35000 and proof['counters']['person_updates']==metrics['person_updates']
            assert not proof['counters']['smoke']
            result=dict(**metrics,formal_updates=35000,new_updates=30000,checkpoint=str(ck),sha256=sha(ck),
                initial=BASE_SHA,segments=segs,engineering=read(gate),binding=KEY,visual_acceptance='pending')
            write(H/'formal.json',result)
            note('training_verified',step=start,sha256=result['sha256'])
            return

if __name__=='__main__':
    with (H/'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            rows=prefix()
            short_check(rows)
            wait_worker()
            formal(rows)
        except Exception as exc:
            note('needs_review',error=str(exc)[-900:])
            traceback.print_exc()
            raise
