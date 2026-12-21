"""Run CPU checks once per completed stage. Never launches an inference job."""
import fcntl
import json
import os
import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
A=Path(__file__).resolve().parent
J=Path('/root/autodl-tmp/_wsjob')/A.name/'generation'
D=J.parent
def read(p):
    return json.loads(p.read_bytes())
def hexsum(p):
    return sha256(Path(p).read_bytes()).hexdigest()
def run(stage,cmd):
    started=datetime.now(timezone.utc).isoformat()
    print(started,stage,' '.join(cmd),flush=True)
    f=out/(stage+'.log')
    with f.open('wb') as log:
        proc=subprocess.run([sys.executable,'-Bu',*cmd],cwd=A,env=env,stdout=log,stderr=subprocess.STDOUT)
    metadata=dict(start=started,stage=stage,code=proc.returncode,log=str(f),sha256=hexsum(f),
                  end=datetime.now(timezone.utc).isoformat(),script=hexsum(A/cmd[0]))
    (out/(stage+'.json')).write_text(json.dumps(metadata,indent=1))
    print(metadata,flush=True)
    return proc.returncode==0
def evaluate(stage):
    if stage=='clip':
        return run('clip',['pilot_control.py','clip'])
    routes=['recon_recam','qwen','qwen_recam']
    avail=[r for r in routes if (J/r/('manifest.json' if r=='qwen' else 'latest.json')).is_file()]
    if stage not in avail: raise RuntimeError('missing manifest '+stage)
    tag='joined_'+'_'.join(dict(recon_recam='r',qwen='q',qwen_recam='qr')[r] for r in avail)
    return run(stage,['finish_routes.py','--tag',tag,*avail])
def follow(path):
    events=path/'events.jsonl'
    log=read(path/'state.json')
    expected_pid=log['pid']
    seen={}
    while True:
        text=events.read_bytes().split(b'\n')
        for line in text[:-1]:
            item=json.loads(line)
            if item['pid']!=expected_pid:raise ValueError('dispatch pid mismatch')
            if item['phase']=='queue':tasks=item['stages']
            if item['phase'] in ('done','failed') and item['stage'] not in seen:
                task=item['stage']
                seen[task]=item['phase']=='done' and evaluate(task)
            if item['phase']=='finished' or len(seen)==len(tasks):
                print('finished',seen,flush=True)
                return all(seen.get(k) for k in tasks)
        if not Path('/proc',str(expected_pid)).is_dir():
            raise RuntimeError('controller exited without receipt')
        time.sleep(12)

if __name__=='__main__':
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',MKL_NUM_THREADS='1')
    q=sys.argv[1]
    if not q.isnumeric():raise ValueError('dispatch ID')
    log=J/'dispatch'/q
    with (log/'cpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=log/('cpu_'+str(time.time_ns()))
        out.mkdir()
        print('following',log,'into',out,flush=True)
        sys.exit(0 if follow(log) else 1)
