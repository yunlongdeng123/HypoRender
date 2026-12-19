"""Wait for this one attempt and evaluate its 5K checkpoint. No training or power commands."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

A=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def main(f):
    q=f.parents[1]
    assert f.parent.name=='runs' and q.parent==A.parent
    key=read(q/'checks/build.json')['binding']
    assert key==read(f/'smoke_passed.json')['binding']
    assert read(f/'smoke_passed.json')['seconds']>=600
    run=f/'sh_5k'
    os.chdir(q)
    while (f/'active.lock').exists():
        try:
            pid=int((f/'active.lock').read_text())
        except FileNotFoundError:
            break
        proc=Path('/proc')/str(pid)
        if not proc.exists() or (proc/'cwd').resolve()!=q or b'launch.py' not in (proc/'cmdline').read_bytes():
            raise RuntimeError('Supervisor changed')
        time.sleep(15)
    if (f/'failed.json').is_file() or not read(f/'status.json').get('finished'):
        raise RuntimeError('No successful exit')
    formal=read(f/'formal.json')
    assert formal['binding']==key and formal['formal_updates']==5000
    run=Path(formal['checkpoint']).parent
    assert run.parent==f and (run.name=='sh_5k' or run.name.startswith('sh_5k_retry'))
    assert formal['checkpoint']==str(run/'complete_005000.pt')
    assert all(read(run/('review_'+s)/'metrics.json')['engineering_ok'] for s in ('four','holdout','edge','edge_val','a27'))
    def execute(file,*args):
        sp.run([sys.executable,'-B','-u',str(A/file),*args],check=True)
    if not (A/'key5k/summary.json').exists():
        execute('review_pack.py','--run',run,'--job',q,'--output',A/'key5k')
    if not (A/'body5000.json').exists():
        execute('check_body.py',formal['checkpoint'],A/'body5000.json')
    if not (A/'layer_edit.json').exists():
        previous=set(run.glob('inspect_*'))
        execute('edit_review.py',run)
        fresh=list(set(run.glob('inspect_*'))-previous)
        assert len(fresh)==1
        src=fresh[0]/'layer_edit.json'
        assert read(src)['engineering_ok'] and read(src)['checkpoint']==read(run/'last_checkpoint.json')['sha256']
        temp=A/'layer_edit.pending'
        shutil.copyfile(src,temp)
        temp.replace(A/'layer_edit.json')
    print('POST_CHECKS_DONE',f.name,flush=True)


if __name__=='__main__':
    with (A/'after_train.lock').open('a') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(Path(sys.argv[1]).resolve(strict=True))
