"""Resume a verified scene-065 attempt. Keep the sealed training code and method immutable.

The staged entry point records a separate digest. It changes only save cadence and
the option to release a shared GPU at an update boundary. No model state leaves this host.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

A=Path(__file__).resolve().parent
F=Path(sys.argv[1]).resolve(strict=True)
Q=F.parents[1]
sys.path.insert(0,str(Q))
import launch as job
read,write=job.read,job.write
KEY=job.verify()
PROOF=read(F/'smoke_passed.json')
GPU=PROOF['gpu'].split(',')[0]
REC=read(F/'recovery.json')
OLD=F.parent/REC['previous']
R=job.R
LOG=F/'segments.json'
status=F/'status.json'


def stage():
    path=R/'code/train.py'
    code=path.read_text()
    orig='''        elif step%1000==0 and not engineering:
            with phase(True,'rolling_checkpoint'):persist(b,scene,sgcm,counters,origin)'''
    caller='''        elif not engineering:
            # Only inspect device availability at completed update boundaries.
            low=False
            if step%20==0:
                free,_total=torch.cuda.mem_get_info()
                reusable=torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
                low=(free+reusable<2500*1024**2)
            if step%200==0 or low:
                with phase(True,'rolling_checkpoint'):
                    target=persist(b,scene,sgcm,counters,origin)
                    assert sha(target)==read(str(target)+'.json')['sha256']
                if low:
                    print('YIELD_AFTER_VALID_SAVE',step,flush=True)
                    raise SystemExit(73)'''
    assert code.count(orig)==1
    changed=code.replace(orig,caller)
    compile(changed,str(path),'exec')
    entry=F/'periodic_train.py'
    if entry.exists():
        assert entry.read_text()==changed
    else:
        entry.write_text(changed)
    return entry,dict(original=job.sha(path),entry=job.sha(entry),driver=job.sha(__file__),
                      cadence=200,check_interval=20,low_reusable_mib=2500)


def gpu():
    line=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.free',
        '--format=csv,noheader,nounits'],text=True).strip()
    uuid,free=line.split(',')
    assert uuid==GPU
    return int(free)


def wait_free(step):
    n=0
    while n<3:
        free=gpu()
        n=n+1 if free>=20000 else 0
        write(status,dict(waiting='GPU',at_step=step,free_mib=free,consecutive=n,time=time.time()))
        if n<3:
            time.sleep(20)


def collect(path):
    if not path.is_file():return []
    return [json.loads(s) for s in path.read_bytes().splitlines(keepends=True) if s.endswith(b'\n')]


def checkpoint(path):
    path=job.checked(path)
    if path.parent.name=='rolling':
        # A hard link in the same attempt satisfies verify_launch's strict parent check.
        dst=path.parent.parent/path.name
        for suffix in ('','.json'):
            f=Path(str(path)+suffix)
            target=Path(str(dst)+suffix)
            if not target.exists():os.link(f,target)
            assert target.samefile(f)
        return job.checked(dst)
    return path


def run():
    from shutil import disk_usage
    assert __debug__ and job.P==Q and F.parent==Q/'runs'
    assert PROOF['binding']==KEY==REC['binding'] and PROOF['seconds']>=600
    assert job.sha(OLD/'r_formal/steps.jsonl')==REC['old_log_sha']
    assert job.sha(F/'smoke_passed.json')==REC['smoke_sha']
    assert not (F/'formal.json').exists() and not (F/'failed.json').exists()
    entry,protocol=stage()
    print(protocol,flush=True)
    if '--check' in sys.argv:
        print('DRY',gpu(),F,flush=True)
        return
    prefix=job.records(OLD/'r_formal')
    rows=prefix[:REC['step']]
    ck=checkpoint(F/'resume_from/step_001000.pt')
    assert job.sha(ck)==REC['checkpoint']==read(A/'body1000.json')['sha256']
    assert len(rows)==1000 and len(prefix)==1999
    os.environ.update(PED31_RUN=KEY,PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TMPDIR=str(R/'tmp'),
        PYTHONPATH=str(R/'code')+os.pathsep+str(Q)+os.pathsep+os.environ.get('PYTHONPATH',''))
    log=dict(binding=KEY,source=protocol,segments=[],effective=1000,extra_completed=999)
    if LOG.exists():raise RuntimeError('Existing segment ledger, inspect first')
    write(LOG,log)
    while len(rows)<5000:
        first=len(rows)
        wait_free(first)
        assert job.verify()==KEY and job.sha(entry)==protocol['entry']
        if disk_usage(F).free<6_000_000_000:raise RuntimeError('Insufficient scratch')
        warm=first<2000
        end=2000 if warm else 5000
        name='r_formal' if warm else 'sh_5k'
        label=name if not (F/name).exists() else name+'_retry'+str(len(log['segments']))
        dest=F/label
        assert not dest.exists()
        method='R' if warm else 'SH'
        cmd=[sys.executable,'-B','-u',str(entry),'--method',method,
             '--phase','warmup' if warm else 'formal','--output',str(dest),'--until',str(end),
             '--min-seconds','0','--shadow-geometry','R','--shadow-objective','legacy' if warm else 'domain',
             '--checkpoint-only','--resume',str(ck)]
        if first==2000:cmd.append('--shared')
        seg=dict(directory=label,start=first,source_sha=job.sha(ck),until=end)
        log['segments'].append(seg)
        write(LOG,log)
        write(status,dict(running=name,directory=label,start=first,time=time.time(),cmd=cmd))
        logfile=F/(label+'.log')
        with logfile.open('x') as handle:
            code=sp.call(cmd,cwd=R,stdout=handle,stderr=sp.STDOUT)
        new=collect(dest/'steps.jsonl')
        assert all(r['step']==first+i+1 for i,r in enumerate(new))
        seg.update(exit_code=code,logged=len(new))
        restored=dest/'restore_probe_complete.pt'
        if first!=2000 and restored.is_file() and Path(str(restored)+'.json').exists():
            seg['restored']=job.equal(ck,job.checked(restored))
        if code:
            tail=logfile.read_bytes()[-6000:].decode(errors='replace')
            if code!=73 and 'CUDA out of memory' not in tail and 'OutOfMemoryError' not in tail:
                write(LOG,log)
                raise RuntimeError('Inspect '+str(logfile))
            valid=first
            for p in sorted((dest/'rolling').glob('step_*.pt'),reverse=True):
                if not Path(str(p)+'.json').is_file():continue
                try:
                    candidate=checkpoint(p)
                    meta=read(str(p)+'.json')
                    assert first<meta['step']<=first+len(new)
                    valid=meta['step']
                    ck=candidate
                    break
                except (OSError,ValueError,AssertionError):
                    continue
            if (dest/f'complete_{end:06}.pt.json').exists() and end==2000:
                ck=job.checkpoint(dest,2000)
                valid=2000
            count=valid-first
            seg.update(saved_step=valid,discarded=len(new)-count,reason='yield' if code==73 else 'oom')
            log['extra_completed']+=len(new)-count
            rows.extend(new[:count])
            log['effective']=valid
            write(LOG,log)
            if len([x for x in log['segments'] if x['start']==first])>=3 and valid==first:
                raise RuntimeError('No progress after three retries')
            continue
        assert len(new)==end-first and (first==2000 or seg.get('restored'))
        rows.extend(new)
        ck=job.checkpoint(dest,end)
        result=read(dest/'finished.json')
        assert not result['counters']['smoke'] and result['counters']['optimizer_updates']==end
        summarized=job.ledger(rows,end)
        assert result['counters']['person_updates']==summarized['person_updates']
        seg.update(saved_step=end,discarded=0)
        log['effective']=end
        write(LOG,log)
        if warm:
            pair=list(zip(prefix[1000:],rows[1000:]))
            assert len(pair)==999 and all(all(x[k]==y[k] for k in ('step','raw','camera_name','time_shift')) for x,y in pair)
            diffs=[abs(x['loss']-y['loss']) for x,y in pair]
            REC.update(equal=next(x['restored'] for x in log['segments'] if x['start']==1000 and x.get('restored')),
                sampler_matches=len(pair),first11_max_loss_delta=max(diffs[:11]),repeated_max_loss_delta=max(diffs),
                repeated_mean_loss_delta=sum(diffs)/len(diffs))
            write(F/'recovery.json',REC)
            assert REC['first11_max_loss_delta']<=.002
    assert result['origin']['shared_updates']==2000 and job.verify()==KEY
    assert all(read(dest/('review_'+s)/'metrics.json')['engineering_ok']
               for s in ('four','holdout','edge','edge_val','a27'))
    write(F/'formal.json',dict(**summarized,binding=KEY,formal_updates=5000,checkpoint=str(ck),
           promoted=False,extra_completed=log['extra_completed'],next='review four before short clip'))


if __name__=='__main__':
    os.chdir(Q)
    if '--check' in sys.argv:
        run()
        sys.exit()
    with (Q/'exclusive.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=F/'active.lock'
        with marker.open('x') as f:f.write(str(os.getpid()))
        try:
            run()
            write(status,dict(finished=True,stop='review_5k'))
        except Exception as exc:
            write(F/'failed.json',dict(error=str(exc),time=time.time()))
            raise
        finally:
            marker.unlink(missing_ok=True)
    os.execv(sys.executable,[sys.executable,'-B','-u',str(A/'after_train.py'),str(F)])
