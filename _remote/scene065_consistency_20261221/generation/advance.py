"""One-shot guarded handover. Enter only after a signed clip review."""
import fcntl,os,subprocess,sys,time
import dispatch as d
def main():
    d.identity()
    subprocess.run([d.Q,'-Bu','-c','from qwen_formal import reviews, audit; print(reviews()); audit()'],
                       cwd=d.A,env={**d.ENV,'CUDA_VISIBLE_DEVICES':''},check=True)
    print('waiting for previous controller',d.utc(),flush=True)
    with (d.J/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        d.out=d.J/'dispatch'/str(time.time_ns())
        d.out.mkdir()
        d.state('queue',gpu=d.identity(),stages=['qwen','qwen_recam'],hashes={p.name:d.sha(p) for p in d.A.glob('*.py')})
        cpu=subprocess.Popen([d.P,'-Bu','follow_outputs.py',d.out.name],cwd=d.A.parent,
                                env={**d.ENV,'CUDA_VISIBLE_DEVICES':''})
        stage='qwen'
        failures=[]
        try:
            with d.acquire(stage) as d.fd:
                d.execute('qwen',d.Q,['qwen_layout.py','all','--run-gpu-for-input-sha256',d.F],limit=43200)
            d.ensure(len(d.read(d.J/'qwen/manifest.json')['rows'])==597,'Qwen output')
            d.state('done',stage='qwen')
            stage='qwen_recam'
            d.run_task(stage)
        except Exception as exc:
            failures.append(stage)
            d.state('failed',stage=stage,error=str(exc))
        finally:
            d.state('finished',failures=failures)
    rc=cpu.wait()
    print('EXIT',d.utc(),'GPU failures',failures,'CPU',rc,flush=True)
    d.ensure(not failures and rc==0,'check stage logs')
if __name__=='__main__':
    main()

