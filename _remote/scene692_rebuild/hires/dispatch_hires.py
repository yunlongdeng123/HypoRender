"""Run a matched four-arm comparison when the shared 4090 is available."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'output'
PY = '/root/autodl-tmp/envs/drivingeditor/bin/python'
WORK = BASE.parents[1]
SLOT = WORK/'scene065_cut_20261219/fullq/.gpu_slot.lock'
OTHER = WORK/'scene065_cut_20261219/trackerlab/qstudy'


def stamp(phase, **kwargs):
    data = dict(timestamp=time.time(), pid=os.getpid(), phase=phase, **kwargs)
    tmp = OUTPUT/'running.tmp'
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(OUTPUT/'running.json')
    print(json.dumps(data),flush=True)


def read(path):
    return json.loads(path.read_bytes())


def active_controllers():
    result = []
    for path in Path('/proc').glob('[0-9]*/cwd'):
        try:
            if not os.readlink(path).startswith(str(OTHER)):
                continue
            cmd = (path.parent / 'cmdline').read_bytes().replace(b'\0', b' ')
            if any(token in cmd for token in [b'--gpu', b'distance_resume.sh', b'phase1.sh', b'phase2.sh']):
                result.append(int(path.parent.name))
        except (OSError, ValueError):
            pass
    return result


def gpu_state():
    def query(arg):
        return subprocess.check_output(['nvidia-smi',arg,'--format=csv,noheader,nounits'],
                                       text=True,timeout=15).strip()
    result = query('--query-gpu=uuid,memory.free').split(',')
    assert len(result)==2 and result[0].startswith('GPU-')
    return dict(uuid=result[0], free_mib=int(result[1]), apps=query('--query-compute-apps=pid').splitlines(),
                controllers=active_controllers())


def acquire(slot):
    limit = time.monotonic()+43200
    last = None
    while time.monotonic()<limit:
        state=gpu_state()
        if not state['controllers'] and not state['apps'] and state['free_mib']>6000:
            try:
                fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                state=gpu_state()
                if not state['controllers'] and not state['apps'] and state['free_mib']>6000:
                    stamp('acquired', **state)
                    return
                fcntl.flock(slot,fcntl.LOCK_UN)
            except BlockingIOError:
                state['busy']=True
        current=(state['apps'],state['controllers'],state.get('busy'))
        if last!=current:
            stamp('waiting',**state)
            last=current
        time.sleep(4)
    raise TimeoutError('Shared slot wait exceeded 12h')


def run(name, slot):
    dest = OUTPUT / name
    expected = OUTPUT / 'passed.json' if name=='smoke' else dest / 'ready.json'
    if expected.exists():
        assert read(expected)['binding']==read(OUTPUT/'plan.json')['binding']
        return
    assert shutil.disk_usage(BASE).free > 7*2**30
    stamp('execute',group=name)
    log = OUTPUT / f'{name}_{time.time_ns()}.log'
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='0')
    with log.open('x') as stream:
        subprocess.run([PY, '-Bu', 'experiment.py', name], env=env, stdout=stream, stderr=subprocess.STDOUT,
                       cwd=BASE, check=True, pass_fds=(slot.fileno(),),timeout=7200)
    assert read(expected)['binding']==read(OUTPUT/'plan.json')['binding']


def main():
    with (OUTPUT/'worker.lock').open('a') as own, SLOT.open('rb') as slot:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checks=read(BASE/'density_check.json')
        assert checks['verified'] and checks['script']==hashlib.sha256((BASE/'density.py').read_bytes()).hexdigest()
        acquire(slot)
        try:
            for phase in ['smoke','base','high','dense','low']:
                run(phase,slot)
            stamp('completed')
        except Exception as error:
            stamp('failed',error=str(error))
            raise


if __name__=='__main__':
    main()
