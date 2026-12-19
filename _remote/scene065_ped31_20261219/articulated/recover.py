"""Resume the verified 1K R checkpoint in a new attempt. Keep the prior run intact."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

PREP=Path(__file__).resolve().parent
OLD=Path(sys.argv[1]).resolve(strict=True)
ROOT=OLD.parents[1]
sys.path.insert(0,str(ROOT))
import launch as job


def wait_device(path,device):
    ready=0
    while ready<3:
        line=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.free',
            '--format=csv,noheader,nounits'],text=True).strip()
        uuid,free=line.split(',')
        if uuid!=device:
            raise RuntimeError('Device changed')
        free=int(free)
        ready=ready+1 if free>=20000 else 0
        job.write(path/'status.json',dict(waiting='GPU',free_mib=free,consecutive=ready,time=time.time()))
        if ready<3:
            time.sleep(20)


def restart(out,source,proof,key):
    oldrows=job.records(OLD/'r_formal')
    assert len(oldrows)==1999
    step=1000
    prefix=oldrows[:step]
    head=job.ledger(prefix,step)
    assert head['person_updates']==job.read(PREP/'body1000.json')['person_updates']
    assert not job.read(PREP/'body1000.json')['smoke']
    dest=out/'resume_from'/source.name
    dest.parent.mkdir()
    for suffix in ('','.json'):
        # Keep source and destination distinct even if a rolling file is rotated later.
        shutil.copyfile(str(source)+suffix,str(dest)+suffix)
    assert job.checked(dest)==dest and job.sha(dest)==job.sha(source)
    meta=dict(previous=OLD.name,step=step,prefix=head,discarded=len(oldrows)-step,
              discarded_seconds=sum(r['iteration_wall_seconds'] for r in oldrows[step:]),
              failed_partial_step=2000,checkpoint=job.sha(dest),binding=key,
              old_log_sha=job.sha(OLD/'r_formal/steps.jsonl'),script=job.sha(__file__),
              smoke_sha=job.sha(OLD/'smoke_passed.json'),reason='CUDA out of memory during shared device use')
    job.write(out/'recovery.json',meta)
    shutil.copyfile(OLD/'smoke_passed.json',out/'smoke_passed.json')
    wait_device(out,proof['gpu'].split(',')[0])
    if shutil.disk_usage(out).free<10_000_000_000:raise RuntimeError('Not enough scratch space for remaining stages')
    assert job.verify()==key
    start,record=job.train(out,'r_formal','warmup',2000,resume=dest)
    assert not record['counters']['smoke'] and record['origin']['base_train_step']==0
    equal=job.equal(dest,job.checked(start/'restore_probe_complete.pt'))
    restored=job.records(start)
    assert len(restored)==1000
    replay=oldrows[step:]
    assert all(all(x[k]==y[k] for k in ('step','raw','camera_name','time_shift'))
               for x,y in zip(replay,restored))
    diffs=[abs(a['loss']-b['loss']) for a,b in zip(replay,restored)]
    meta.update(equal=equal,sampler_matches=len(diffs),first11_max_loss_delta=max(diffs[:11]),
                repeated_max_loss_delta=max(diffs),repeated_mean_loss_delta=sum(diffs)/len(diffs))
    job.write(out/'recovery.json',meta)
    assert max(diffs[:11])<=.002
    warm=prefix+restored
    assert job.ledger(warm,2000)['person_updates']==record['counters']['person_updates']
    wait_device(out,proof['gpu'].split(',')[0])
    end,final=job.train(out,'sh_5k','formal',5000,resume=job.checkpoint(start,2000),shared=True)
    formal=job.ledger(warm+job.records(end),5000)
    assert not final['counters']['smoke'] and final['origin']['shared_updates']==2000
    assert final['counters']['person_updates']==formal['person_updates']
    assert all(job.read(end/('review_'+s)/'metrics.json')['engineering_ok']
               for s in ['four','holdout','a27','edge','edge_val'])
    assert job.verify()==key
    job.write(out/'formal.json',dict(**formal,binding=key,formal_updates=5000,
        checkpoint=str(job.checkpoint(end,5000)),promoted=False,next='review four before short clip'))


def main():
    os.chdir(ROOT)
    assert __debug__ and ROOT==job.P and OLD.parent==ROOT/'runs' and (OLD/'failed.json').is_file()
    assert 'CUDA out of memory' in (OLD/'r_formal.log').read_text()
    assert not (OLD/'active.lock').exists() and not (OLD/'formal.json').exists()
    key=job.verify()
    proof=job.read(OLD/'smoke_passed.json')
    assert proof['binding']==key and proof['seconds']>=600 and proof['restored']['tensors']>0
    assert job.read(ROOT/'checks/cpu.json')['binding']==key
    source=job.checked(OLD/'r_formal/rolling/step_001000.pt')
    assert job.sha(source)==job.read(PREP/'body1000.json')['sha256']
    os.environ.update(PED31_RUN=key,PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TMPDIR=str(job.R/'tmp'))
    with (ROOT/'exclusive.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert OLD==max((ROOT/'runs').glob('[0-9]*'),key=lambda p:int(p.name))
        out=ROOT/'runs'/str(time.time_ns())
        out.mkdir()
        marker=out/'active.lock'
        marker.write_text(str(os.getpid()))
        print(out,flush=True)
        try:
            restart(out,source,proof,key)
            job.write(out/'status.json',dict(finished=True,stop='review_5k'))
        except Exception as ex:
            job.write(out/'failed.json',dict(error=str(ex),time=time.time()))
            raise
        finally:
            marker.unlink(missing_ok=True)
    os.execv(sys.executable,[sys.executable,'-B','-u',str(PREP/'after_train.py'),str(out)])


if __name__=='__main__':
    main()
