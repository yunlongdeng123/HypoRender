"""Exclusive GPU controller. Never provisions, powers off, or stops any other job."""
import fcntl,hashlib,json,os,shutil,subprocess,sys,time,contextlib
from pathlib import Path
from datetime import datetime,timezone
W=Path('/root/autodl-tmp/_wsjob')
D=W/'scene065_consistency_20261221'
J=D/'generation'
A=Path(__file__).resolve().parent
ENV=os.environ.copy()
ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',
           HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
Q='/root/autodl-tmp/envs/qwen-image21/bin/python'
P='/root/autodl-tmp/envs/hyporender-cpu/bin/python'
R=str(W/'NovelView_video_priors_20261209/env/bin/python')
CLIP='b0e923ffdbff8098d735e99098809a1b90ce0c3b480e866d18bb33d55db76cd9'
F='b1d9e89717ef5ab9be607df1a374e1fca65c3c3a17f910b3b26190cca10650c1'
SHARED=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
TASK=Path('/root/.local/state/compshare/jobs/job-20261221T114400Z-scene692-rebuild')
def cmd(*args):
    return subprocess.check_output(args,text=True,timeout=20).strip()
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def ensure(x,why):
    if not x: raise RuntimeError(why)
def utc():
    return datetime.now(timezone.utc).isoformat()
def state(phase,**extra):
    rec=dict(utc=utc(),phase=phase,pid=os.getpid(),queue=str(A),**extra)
    tmp=out/'state.partial'
    tmp.write_text(json.dumps(rec,indent=2))
    tmp.replace(out/'state.json')
    with (out/'events.jsonl').open('a') as log:
        log.write(json.dumps(rec)+'\n')
    print(rec,flush=True)
def identity():
    pilot=read(J/'qwen_full/four/outputs.json')
    ensure(pilot['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'boot changed')
    gpu=cmd('nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader')
    ensure(gpu==pilot['gpu'],'GPU changed')
    ensure(cmd('findmnt','-no','FSTYPE','/cloud/cloud-s3fs')=='fuse.s3fs','cloud not mounted')
    return gpu
def ready():
    apps=cmd('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')
    free=int(cmd('nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'))
    others=[]
    if (TASK/'pid').exists() and not (TASK/'finished_at').exists():
        pid=(TASK/'pid').read_text().strip()
        if Path('/proc',pid).exists():others.append('scene692')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            a=path.read_bytes().replace(b'\0',b' ').decode('utf-8','ignore')
            cwd=str((path.parent/'cwd').resolve(strict=True))
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if ('/scene692_rebuild' in cwd and ('launch.py --execute' in a or 'train.py ' in a)
              or ('/scene065_cut_20261219/trackerlab/qstudy' in cwd and ('phase1.sh' in a or 'phase2.sh' in a or '--gpu ' in a))):
            others.append(path.parent.name)
    return (not apps and free>=22200 and not others),dict(apps=apps,free_mib=free,other=others)
@contextlib.contextmanager
def acquire(name):
    t=time.monotonic()
    last=None
    with SHARED.open('rb') as slot:
        while True:
            if time.monotonic()-t>43200:raise TimeoutError('GPU queue 12h')
            ok,d=ready()
            if ok:
                try:
                    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    time.sleep(3)
                    ok,d=ready()
                    if ok:break
                    fcntl.flock(slot,fcntl.LOCK_UN)
                except BlockingIOError:d['lock']='busy'
            key=(d['apps'],d['other'],d.get('lock'))
            if key!=last:
                state('waiting',stage=name,**d)
                last=key
            time.sleep(12)
        gpu=identity()
        ensure(shutil.disk_usage(J).free>10*(1<<30),'insufficient free SSD')
        state('acquired',stage=name,gpu=gpu,wait_s=round(time.monotonic()-t,1))
        yield slot.fileno()
def execute(label,python,argv,gpu=True,limit=43200,sub=A):
    log=out/(label+'.log')
    env=ENV.copy()
    if not gpu:env['CUDA_VISIBLE_DEVICES']=''
    else:env['CUDA_VISIBLE_DEVICES']='0'
    with log.open('ab') as f:
        c= subprocess.Popen([python,'-Bu',*argv],cwd=sub,stdout=f,stderr=subprocess.STDOUT,env=env,pass_fds=((fd,) if gpu else ()))
        state('running',stage=label,child=c.pid,log=str(log))
        try:rc=c.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            state('overtime',stage=label,child=c.pid)
            raise
        ensure(rc==0,label+' exit '+str(rc))
        state('verified_exit',stage=label,log_sha256=sha(log))
def run_task(name):
    global fd
    if name=='clip':
        with acquire(name) as fd:
            execute('clip',Q,['qwen_resident.py','clip','--run-gpu-for-input-sha256',CLIP],limit=7200)
        execute('inspect',P,['pilot_review.py','clip'],False,900,A.parent)
        ensure(read(D/'review/clip/inspect.json')['complete'],'incomplete clip')
    elif name=='qwen':
        with acquire(name) as fd:
            execute('qwen',Q,['qwen_resident.py','all','--run-gpu-for-input-sha256',F],limit=43200)
        ensure(len(read(J/'qwen/manifest.json')['rows'])==597,'Qwen output')
    else:
        if name=='qwen_recam':
            execute('prepare_combined',R,['prepare.py',name],False,2400)
        with acquire(name) as fd:
            for step in ('smoke','formal'):
                execute(name+'_'+step,R,['run_ssd.py',name,step],limit=28800)
        item=read(J/name/'latest.json')
        path=Path(item['path'])
        ensure(sha(path)==item['sha256'] and len(read(path)['rows'])==597,'ReCam result')
    state('done',stage=name)
if __name__=='__main__':
    tasks=sys.argv[1:]
    ensure(tasks and all(x in ('clip','recon_recam','qwen','qwen_recam') for x in tasks),'stage')
    out=J/'dispatch'/str(time.time_ns())
    out.mkdir(parents=True)
    with (J/'controller.lock').open('a') as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state('queue',gpu=identity(),stages=tasks,hashes={p.name:sha(p) for p in A.glob('*.py')})
        failures=[]
        for task in tasks:
            try:
                if task=='qwen_recam' and 'qwen' in failures:raise RuntimeError('Qwen missing')
                run_task(task)
            except Exception as error:
                state('failed',stage=task,error=str(error))
                failures.append(task)
                if isinstance(error,(TimeoutError,subprocess.TimeoutExpired)):break
        state('finished',failures=failures)
        sys.exit(1 if failures else 0)

