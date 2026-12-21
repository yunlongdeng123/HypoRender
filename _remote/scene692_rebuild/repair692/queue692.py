"""One durable queue for Waymo 692. Cooperative shared GPU, resumable units and automatic admission."""
import argparse,contextlib,fcntl,json,os,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from matched692 import HERE,sha,write

WORK=HERE.parents[1]
SLOT=WORK/'scene065_cut_20261219/fullq/.gpu_slot.lock'
PY=WORK.parent/'envs'
CPU=PY/'hyporender-cpu/bin/python'
ENV={'native':PY/'drivingeditor/bin/python','qwen':PY/'qwen-image21/bin/python',
     'recam':WORK/'NovelView_video_priors_20261209/env/bin/python','accept':CPU,'drive':CPU,'archive':CPU}
OUT=HERE/'dispatch'
GATES=['native_check.json','qwen_check.json','recam_check.json','accept_check.json','drive/check.json']
CHECKPOINT='77235fc9a48599c3686f8d3eb419332bf300a66df710a458d2080b4c21b3ca63'
PLAN=HERE/'plan692.json'
JOBS=[('native','formal',1800),('qwen','smoke',7200),('qwen','formal',43200),
      ('recam','smoke',7200),('recam','formal',21600),('accept','formal',3600),
      ('drive','smoke',3600),('drive','formal',5400)]


def read(path):
    return json.loads(path.read_bytes())


def stamp(phase,**detail):
    data=dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),phase=phase,**detail)
    write(OUT/'state.json',data)
    with (OUT/'events.jsonl').open('a') as f:
        f.write(json.dumps(data)+'\n')
    print(json.dumps(data),flush=True)


def query(*cmd):
    return subprocess.check_output(cmd,text=True,timeout=20).strip()


def machine():
    assert query('findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs')=='fuse.s3fs'
    return dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        gpu=query('nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader'))


def freeze():
    assert __debug__ and all(p.is_file() for p in ENV.values()) and SLOT.is_file()
    for k in GATES:
        assert read(HERE/k)['verified'],k
    native,qwen,recam,accept,drive=[read(HERE/k) for k in GATES]
    assert native['checkpoint']==qwen['contract']['checkpoint']==CHECKPOINT
    assert native['script']==sha(HERE/'native692.py')
    assert qwen['code']=={k:sha(HERE/k) for k in qwen['code']}
    assert recam['identity']['runner_sha256']==sha(HERE/'recam692.py')
    assert accept['script']==sha(HERE/'accept692.py')
    assert native['views']==594 and native['size']==[960,640]
    assert recam['recipe']['frame_count']==198 and recam['recipe']['steps']==50
    assert recam['recipe']['windows']==[[0,120],[77,197]] and recam['recipe']['cut_raw']==99
    assert read(HERE.parent/'hires/output/dense/ready.json')['sha']==CHECKPOINT
    checks=GATES+['qwen_assets692.json','geometry692.json']
    src=set(qwen['code'])|set(drive['contract']['code'])|{'native692.py','queue692.py','recam692.py',
            'accept692.py','matched692.py','archive692.py'}
    files={f:sha(HERE/f) for f in sorted(src)}
    assert drive['contract']['code']=={k:files[k] for k in drive['contract']['code']}
    assert drive['sensors']==sha(HERE/'drive/sensors.json')
    assert all(sha(HERE/f'drive/{k}_parser.json')==v for k,v in drive['parsers'].items())
    assert drive['samples']==39 and drive['matched_cameras']==594 and drive['history_input_agreement']
    for p in checks:
        files[p]=sha(HERE/p)
    return dict(contract='scene692.dense40k.all.v1',source=CHECKPOINT,
                commands=[dict(stage=k,mode=m,limit_s=t) for k,m,t in JOBS],files=files,
                counts=dict(cameras=3,times=198,views=594,qwen_forwards=4752,recam_windows=6),
                conditions=accept['thresholds'],drivers=['uniad','sparsedrive'],requires='acceptance.passed',
                protocol='2Hz causal open-loop replay, camera ego inputs, no online pose updates')


def active():
    gpu=query('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')
    free=int(query('nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'))
    busy=[]
    for p in Path('/proc').glob('[0-9]*/cwd'):
        try:
            if not os.readlink(p).startswith(str(WORK/'scene065_cut_20261219/trackerlab/qstudy')):
                continue
            b=(p.parent/'cmdline').read_bytes().replace(b'\0',b' ')
            if any(mark in b for mark in (b'--gpu',b'distance_resume.sh',b'phase1.sh',b'phase2.sh')):
                busy.append(p.parent.name)
        except OSError:
            pass
    return dict(apps=gpu.splitlines(),free_mib=free,controllers=busy)


def available(state):
    return not state['apps'] and not state['controllers'] and state['free_mib']>=22000


@contextlib.contextmanager
def lease(group):
    start=time.monotonic()
    last_stamp=0
    with SLOT.open('rb') as slot:
        while True:
            assert time.monotonic()-start<24*3600,'Shared GPU unavailable for 24h'
            info=active()
            free=shutil.disk_usage(HERE).free/2**30
            if available(info) and free>9:
                try:
                    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    time.sleep(2)
                    if available(active()):
                        break
                    fcntl.flock(slot,fcntl.LOCK_UN)
                except BlockingIOError:
                    info['shared_slot']=True
            if time.monotonic()-last_stamp>=60 or last_stamp==0:
                stamp('waiting',stage=group,ssd_free_gib=round(free,1),**info)
                last_stamp=time.monotonic()
            time.sleep(7)
        stamp('acquired',stage=group,machine=machine(),wait_s=time.monotonic()-start)
        yield slot.fileno()


def execute(module,mode,timeout,fd=None):
    env=dict(os.environ,HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
             CUDA_VISIBLE_DEVICES='0' if fd is not None else '',PYTHONPATH='')
    log=OUT/f'{module}_{mode}_{time.time_ns()}.log'
    with log.open('xb') as stream:
        p=subprocess.Popen([str(ENV[module]),'-Bu',module+'692.py',mode],cwd=HERE,env=env,
                           pass_fds=(fd,) if fd is not None else (),stdout=stream,stderr=subprocess.STDOUT)
        if module!='archive':
            stamp('running',stage=module,mode=mode,worker=p.pid,log=str(log))
        try:
            code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The live process retains its inherited lock. Do not launch a second one.
            raise RuntimeError('Time limit exceeded, inspect live worker '+str(p.pid))
        if code:
            raise subprocess.CalledProcessError(code,[module,mode,str(log)])
    return sha(log)


def valid_outputs(module):
    manifest=HERE/module/'manifest.json'
    if not manifest.is_file():return False
    doc=read(manifest)
    rows=doc['rows']
    assert len(rows)==len({(x['raw'],x['camera']) for x in rows})==594
    assert len({r['rgb_sha256'] for r in rows})==594
    for r in rows:
        assert sha(r['path'])==r['sha256']
    if module=='native':
        assert doc['script']==sha(HERE/'native692.py') and doc['checkpoint']==CHECKPOINT
    else:
        assert sha(HERE/'native/manifest.json')==doc['native_manifest_sha256']
    if module=='recam':
        assert sha(HERE/'qwen/manifest.json')==doc['qwen_manifest_sha256'] and doc['formal_steps']==300
    return True


def archive(group):
    for i in range(3):
        try:
            execute('archive',group,7200)
            meta=read(HERE/f'archive/{group}.json')
            assert meta['verified'] and sha(meta['index'])==meta['index_sha256']
            return meta
        except subprocess.CalledProcessError:
            if i==2:raise
            time.sleep(20)


def permit():
    accepted=read(HERE/'acceptance.json')
    assert accepted['script']==sha(HERE/'accept692.py') and accepted['metrics_sha256']==sha(HERE/'metrics.json')
    assert accepted['thresholds']==read(PLAN)['conditions']
    assert all(accepted[k+'_manifest_sha256']==sha(HERE/k/'manifest.json') for k in ['native','qwen','recam'])
    assert len(accepted['checks'])==10
    assert accepted['passed']==all(accepted['checks'].values())
    return accepted['passed']


def stage(group,plan):
    assert plan==freeze()
    for attempt in range(3):
        try:
            with lease(group) as fd:
                assert plan==freeze()
                for module,mode,timeout in JOBS:
                    if module!=group:continue
                    if module=='drive':
                        assert permit()
                    if not available(active()):
                        raise subprocess.CalledProcessError(1,['gpu_busy'])
                    digest=execute(module,mode,timeout,fd)
                    stamp('stage_complete',stage=module,mode=mode,log_sha256=digest)
                if group in ('native','qwen','recam'):
                    assert valid_outputs(group)
                else:
                    assert (HERE/'drive/summary.json').is_file()
                return
        except subprocess.CalledProcessError as e:
            stamp('retry' if attempt<2 else 'error',stage=group,attempt=attempt+1,detail=str(e))
            if attempt==2:raise
            time.sleep(20*(attempt+1))


def run():
    plan=read(PLAN)
    assert plan==freeze()
    stamp('started',machine=machine(),plan=sha(PLAN))
    with ThreadPoolExecutor(1) as pool:
        uploads=[]
        for name in ('native','qwen','recam'):
            if not valid_outputs(name):
                stage(name,plan)
            uploads.append(pool.submit(archive,name))
        execute('accept','formal',3600)
        passed=permit()
        stamp('assessed',passed=passed,failed=read(HERE/'acceptance.json')['failed'])
        if passed:
            stage('drive',plan)
        uploads.append(pool.submit(archive,'decision'))
        stamp('archiving',passed=passed)
        receipts=[job.result() for job in uploads]
    stamp('complete' if passed else 'quality_rejected',passed=passed,drive_executed=passed,
          failed=read(HERE/'acceptance.json')['failed'],archives=receipts)


def main():
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['freeze','run'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/'worker.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='freeze':
            item=freeze()
            if PLAN.exists():assert read(PLAN)==item
            else:write(PLAN,item)
            print('bound',sha(PLAN))
        else:
            try:run()
            except Exception as e:
                stamp('failed',error=str(e))
                raise


if __name__=='__main__':
    main()
