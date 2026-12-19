"""Youyun entry. No training or GPU requests by default. A refresh is CPU-only."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import sysconfig
import time
from paths import P, BINDING, check, sha

HERE=Path(__file__).resolve().parent
JOB=P.with_name(P.name+'_lean')
CPU=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
         OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
ENTRY=['paths.py','baseline_sweep.py','create_lean.py','seed_replay.py','loader_cpu.py','repeat.py','ready.py']


def read(path):
    return json.loads(path.read_bytes())


def run(path,*args,cwd=P,log=None):
    command=[sys.executable,'-B',str(path),*map(str,args)]
    if log is None:
        return sp.check_output(command,text=True,cwd=cwd,env=CPU)
    with log.open('x') as f:
        sp.run(command,env=CPU,cwd=cwd,stdout=f,stderr=sp.STDOUT,check=True)


def extensions():
    root=Path(sysconfig.get_paths()['purelib'])
    out={}
    for name in ('simple_knn/_C','diff_gaussian_rasterization/_C','_nvdiffrast_c'):
        binary,=root.glob(name+'.*.so')
        def list_code(opt):
            return sp.check_output(['/usr/local/cuda/bin/cuobjdump',opt,str(binary)],stderr=sp.STDOUT,text=True)
        elf=sorted(set(re.findall(r'sm_(\d+)\.cubin',list_code('-lelf'))))
        ptx='PTX file' in list_code('-lptx').replace('No PTX file','')
        assert elf
        out[name]=dict(sha256=sha(binary),cubin=elf,ptx=ptx)
    return out


def compatible(code, cap):
    major,minor=map(int,cap.split('.'))
    return all(any(int(k)//10==major and int(k)%10<=minor for k in v['cubin']) for v in code.values())


def host():
    p=Path('/sys/fs/cgroup/memory.max')
    mem=p.read_text().strip() if p.exists() else 'max'
    return dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                memory_max=None if mem=='max' else int(mem),free_bytes=shutil.disk_usage(JOB).free,
                gpu_nodes=sorted(x.name for x in Path('/dev').glob('nvidia[0-9]*')),
                utc=datetime.now(timezone.utc).isoformat())


def base():
    audit=json.loads(run(HERE/'create_lean.py','--verify'))
    linked=check()
    assert not linked['restored_observation_link'] and audit['source_binding']==BINDING
    assert linked['cache_sha256']=='0671ed6ec411a2ba23a13394542573d71a3667299d78ad5124683a0cd7a79faa'
    return dict(binding=audit['binding'],parent=BINDING,files=audit['files'],
                pinned=linked['files_verified'],cache=linked['validated_archives'],cache_sha256=linked['cache_sha256'],
                tools={k:sha(HERE/k) for k in ENTRY}, extensions=extensions(), python=sys.version.split()[0])


def refresh():
    provenance=base()
    folder=JOB/'checks'/('cpu_'+str(time.time_ns()))
    folder.mkdir()
    print('CPU inputs verified, tests in',folder,flush=True)
    for script,target in [('repeat','repeat'),('baseline_sweep','baseline'),('seed_replay','seeds'),('loader_cpu','loader')]:
        print(script,flush=True)
        args=[folder] if script=='repeat' else ['--output',folder/(target+'.json')]
        run(HERE/(script+'.py'),*args,log=folder/(target+'.log'))
    plan=run('launch.py',cwd=JOB).strip()
    key=provenance['binding']
    assert plan.startswith('PLAN ONLY '+key)
    results={name:read(folder/(name+'.json')) for name in ['repeat','baseline','seeds','loader']}
    for k,v in results.items():
        assert v['binding']==(BINDING if k=='baseline' else key)
    assert results['loader']['status']=='CPU_LOADER_PASSED'
    assert results['baseline']['reference_views']==597
    assert results['seeds']['max_xyz_error']<=1e-6
    assert results['repeat']['tests_passed']==7
    assert provenance==base()
    record=dict(status='YOUYUN_CPU_PASSED',host=host(),provenance=provenance,results=results,
                native_cpu_sha256=sha(JOB/'checks/cpu.json'),native_plan=plan,
                training_updates=0, gpu_smoke=False, diffusion=False)
    proof=folder/'ready.json'
    with proof.open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False)
    print(proof,sha(proof),flush=True)


def verify():
    record_path=max((JOB/'checks').glob('cpu_*/ready.json'))
    record=read(record_path)
    assert record['status']=='YOUYUN_CPU_PASSED' and record['provenance']==base()
    assert sha(JOB/'checks/cpu.json')==record['native_cpu_sha256']
    assert run('launch.py',cwd=JOB).strip()==record['native_plan']
    print('CPU evidence:',record_path,sha(record_path),flush=True)
    return record


def require_device(proof):
    if os.environ.get('CUDA_VISIBLE_DEVICES')=='':
        raise RuntimeError('CUDA hidden. Do not execute from a CPU-only shell.')
    state=host()
    if not state['gpu_nodes'] or not shutil.which('nvidia-smi'):
        raise RuntimeError('No physical GPU found')
    query='--query-gpu=name,uuid,compute_cap,memory.free'
    gpu=sp.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],text=True).splitlines()
    if len(gpu)!=1:
        raise RuntimeError('Expected one GPU')
    name,uid,cap,free=map(str.strip,gpu[0].split(','))
    if not compatible(proof['provenance']['extensions'],cap):
        raise RuntimeError('Native extensions need a compatible rebuild before this card: '+gpu[0])
    if int(free)<20000 or state['free_bytes']<22000000000 or (state['memory_max'] is not None and state['memory_max']<16*2**30):
        raise RuntimeError('Insufficient GPU, disk or host memory')
    print('Hardware:',name,uid,cap,free,flush=True)


if __name__=='__main__':
    if sys.flags.optimize or sys.version_info[:2]!=(3,9):
        raise RuntimeError('Use drivingeditor Python 3.9 without -O')
    ap=argparse.ArgumentParser()
    opt=ap.add_mutually_exclusive_group()
    opt.add_argument('--refresh',action='store_true')
    opt.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if args.refresh:
        refresh()
    else:
        proof=verify()
        print(proof['native_plan'],flush=True)
        if args.execute:
            require_device(proof)
            os.chdir(JOB)
            os.execv(sys.executable,[sys.executable,'-B','-u','launch.py','--execute'])
