"""Read-only space and progress sampling, scoped to running scene-065 jobs."""
import fcntl,os,time,json,shutil,subprocess,sys,datetime,math
from pathlib import Path
ROOT=Path('/root/autodl-tmp/_wsjob')
U=ROOT/'s1_vehicle_b6_20261229'
V=ROOT/'s1_vehicle_guarded_20261230'
OUT=V/'monitor'
def read(p):
    return p.read_text().strip() if p.is_file() else ''
def cmd(*args):
    return subprocess.check_output(args,text=True,timeout=20).strip()
def activity(dir):
    paths=[p for pattern in ('*/job/*/steps.jsonl','scale_z/*/run/steps.jsonl','scale_z/engineering/*/*/run/steps.jsonl') for p in dir.glob(pattern)]
    result=dict(stage=read(dir/'current'),codes={p.stem:read(p) for p in dir.glob('*.exit')})
    if not paths:return result
    p=max(paths,key=lambda t:t.stat().st_mtime)
    result.update(log=str(p.relative_to(dir)),age=int(time.time()-p.stat().st_mtime))
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-1048576))
        for line in reversed(f.read().splitlines()):
            try:r=json.loads(line)
            except ValueError:continue
            result.update(step=r['step'],loss=r['loss'],n=r['dynamic_points'],peak=r['memory_peak_mib'],seconds=r['training_cuda_event_seconds'])
            break
    return result
def sample():
    disks={str(p):dict(available=shutil.disk_usage(p).free,fs=cmd('findmnt','-T',str(p),'-no','TARGET,FSTYPE')) for p in (Path('/'),U,V)}
    cloud=cmd('findmnt','-T','/cloud/cloud-s3fs','-no','TARGET,FSTYPE')
    low=min(v['available'] for v in disks.values())
    # Covers concurrent engineering checkpoints, a formal pass, overlapping
    # rolling files, cold export and temporary files on a common filesystem.
    projected=low-16_000_000_000
    return dict(ts=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),disk=disks,
                cloud=cloud,available=low,projected=projected,prepare=projected<10_000_000_000,
                gpu=cmd('nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used','--format=csv,noheader'),
                control=activity(U),guarded=activity(V))
def save(name,r):
    p=OUT/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,allow_nan=False)+'\n')
    tmp.replace(p)
def inspect(r):
    plan=OUT/'pressure.json'
    if plan.exists():return
    groups=[]
    for d in (U,V):
        for child in d.iterdir():
            if not child.is_dir() or child.is_symlink():continue
            total=int(cmd('du','-sx','-B1',str(child)).split()[0])
            groups.append(dict(path=str(child.relative_to(ROOT)),allocated=total,release_authorized=0,
                               class_hint='protect_until_verified' if child.name in ('U05','V05','scale_z','score') else 'check_for_approved_archive'))
    save('pressure.json',dict(first=r,inventory=sorted(groups,key=lambda i:-i['allocated'])))
def monitor(boot):
    OUT.mkdir(exist_ok=True)
    with (OUT/'owner.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (OUT/'monitor.pid').write_text(str(os.getpid()))
        while read(Path('/proc/sys/kernel/random/boot_id'))==boot:
            try:
                r=sample()
                save('latest.json',r)
                with (OUT/'history.jsonl').open('a') as h:h.write(json.dumps(r,allow_nan=False)+'\n')
                if r['prepare']:inspect(r)
            except Exception as e:
                print(datetime.datetime.now().isoformat(),repr(e),flush=True)
            if (OUT/'stop').exists() or (V/'scale_done.exit').is_file():break
            if (V/'follow.exit').is_file() and not (V/'scale_active.pid').is_file():break
            time.sleep(60)
    (OUT/'monitor.exit').write_text('0\n')
if __name__=='__main__':
    if len(sys.argv)==2:monitor(sys.argv[1])
    else:print(json.dumps(sample(),allow_nan=False))

