#!/usr/bin/python3 -IS
"""Scene 065 retirement inventory. Read-only access to runs, CPU only.

--inspect hashes every retained and candidate file and checks local references.
Use retire_remote.py to make an independent archive and verify it.
"""
import os,sys,stat,fcntl,hashlib,json,tempfile,time,shutil,argparse,re,subprocess
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict
if not __debug__:raise RuntimeError('Assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
os.umask(0o077)
sys.dont_write_bytecode=True
if os.nice(0)<19:os.nice(19-os.nice(0))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
SRC=Path(__file__).resolve()
HERE=SRC.parent
W=Path('/root/autodl-tmp/_wsjob')
F=W/'s1_vehicle_full_20261230'
CODE=HERE.parent/F.name
S=W/'s1_identity_20261230'
R=S/'retire'
C=Path('/cloud/cloud-s3fs')
Y=C/'HypoRender-065-20261219'
BASE=Y/'_wsjob'
VAULT=BASE/S.name/'retire'
D=VAULT/'rolling-v1'
REMOTE=D/'restore.json'
SCAN=HERE/'retire_scan.json'
UP=HERE/'retire_remote.json'
DONE=HERE/'retire_released.json'
STAGES=[('fit1/R',1000,2000),('fit1/5000',4000,5000),('fit1/10000',9000,10000),
        ('fit1/15000',14000,15000),('fit1/20000',19000,20000),('pilot1/test_R',2000,2000)]
SELECT={f'{folder}/rolling/step_{k:06d}.pt':f'{folder}/complete_{final:06d}.pt' for folder,k,final in STAGES}
KEEP={'fit1/10000/complete_010000.pt':'935e3dd18551bbda6dd540eda252a2fddaa43605ad483322797f2697bc246ff1',
      'fit1/20000/complete_020000.pt':'d00db8af42aeb72564431424e737aa293d070a4147cba8ef058edaf7c1a86541',
      'fit1/25000/rolling/step_022000.pt':'6a0d11fe0595759d6f476652a889cd6f37b4c16d6fd1e920b4c79e14964579a4'}
CACHES=('training_confidence.pt','frozen_training_witnesses.pt','input.ply')
def read(p):return json.loads(p.read_bytes())
def encode(obj):return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def current(p):
    assert p.is_absolute() and p==p.resolve(strict=True) and p.is_file() and not p.is_symlink()
    s=p.stat()
    return [s.st_dev,s.st_ino,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def drop(fp):
    try:os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    except OSError:pass
def sha(p):
    before=current(p)
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for b in iter(lambda:fp.read(4194304),b''):h.update(b)
        if before[3]>=10_000_000:drop(fp)
    assert before==current(p),p
    return h.hexdigest()
def footprint(p):
    s=p.stat()
    return dict(bytes=s.st_size,allocated=s.st_blocks*512,inode=s.st_ino,nlink=s.st_nlink,
        mode=oct(stat.S_IMODE(s.st_mode)),mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def save(p,item):
    assert p.resolve()==p and (p.parent==HERE and p.name.startswith('retire') or p.parent==R)
    data=encode(item)
    if p.exists():
        assert p.read_bytes()==data
    else:
        with tempfile.NamedTemporaryFile(dir=p.parent) as f:
            f.write(data);f.flush();os.fsync(f.fileno())
            os.link(f.name,p)
    assert p.read_bytes()==data
    print('RECORD',p,len(data),digest(data),flush=True)
def mnt(p):
    return subprocess.check_output(['findmnt','-n','-o','TARGET,FSTYPE','-T',p],text=True).split()
def free():
    return min(shutil.disk_usage(p).free for p in (HERE,F,S,Path('/')))
def private(p):
    assert p.resolve()==p and p.is_dir() and p.stat().st_uid==0 and stat.S_IMODE(p.stat().st_mode)==0o700,p
def mount():
    assert mnt(F)==mnt(S)==mnt(HERE)==['/','overlay']
    assert mnt(C)==mnt(BASE)==[str(C),'fuse.s3fs'] and C.stat().st_dev!=F.stat().st_dev
    for p in (Y,BASE,S,HERE):private(p)
    assert HERE==Path('/root/HypoRender/_remote')/S.name and F.resolve()==F and F.is_dir()
    # Recognise this private mount by a known earlier experiment, not the name alone.
    archive=W/'s1_vehicle_b6_20261229/scale_z/10000/archive.json'
    old=read(archive)['files']['scale_z/10000/run/complete_010000.pt']['meta']
    m=Path(old['path'])
    assert m.is_relative_to(BASE/'s1_vehicle_b6_20261229') and old['bytes']==495
    assert sha(m)==old['sha256']=='97a009cd6f4bfb6db258a67c3adc9dc48a5632afe414ecda6a34dbc0c2c925f5'
    assert free()>12_000_000_000
def no_users(paths):
    watch=[str(v) for v in paths]
    conflicts=[]
    count=0
    for parent in Path('/proc').iterdir():
        if not parent.name.isdigit() or int(parent.name)==os.getpid():continue
        try:
            name=(parent/'comm').read_text().strip()
            count+=1
            args=(parent/'cmdline').read_bytes()
            if name.startswith('python') and any(t in args for t in
                (b'child597.py',b'sequence.py',b'offline_queue.py',b'render_new.py',b'check_steps.py',b'verify_restore.py')):
                conflicts.append((parent.name,name,'active controller'))
            for item in (parent/'fd').iterdir():
                try:path=os.readlink(item)
                except FileNotFoundError:continue
                if path in watch or any(path.startswith(str(F/d)+'/') for d in ('fit1','pilot1')):
                    conflicts.append((parent.name,name,path))
            for line in (parent/'maps').read_bytes().splitlines():
                if any(t.encode() in line for t in watch):
                    conflicts.append((parent.name,name,'mapped file'));break
        except (FileNotFoundError,ProcessLookupError):continue
    assert not conflicts,conflicts
    return count
@contextmanager
def closed():
    assert (F/'PAUSE_AFTER_STAGE').is_file()
    with (F/'sequence.lock').open('rb') as seq,(F/'cpu-scoring.lock').open('rb') as cpu:
        for fp in (seq,cpu):fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield no_users([F/p for p in SELECT])
def permanent(rel):
    p=F/rel
    d=p.parent
    final=read(d/'finished.json')
    meta=read(p.with_suffix('.pt.json'))
    end=read(d/'last_checkpoint.json')
    assert final['status']=='TRAIN_CHECKPOINT_COMPLETE' and final['checkpoint']==str(p)==end['path']
    assert final['counters']['optimizer_updates']==final['step']==meta['step']==end['step']
    assert final['phase']==('formal' if rel.startswith('fit1/') else 'smoke')
    assert meta['status']=='COMPLETE_STATE_SAVED' and meta['sha256']==end['sha256']
    assert meta['bytes']==p.stat().st_size and p.resolve()==p and p.stat().st_nlink==1
    return meta
def dependencies(files):
    for old,rel in SELECT.items():
        m=permanent(rel)
        src=F/old
        prev=read(src.with_suffix('.pt.json'))
        assert m['sha256']==files[rel]['sha256'] and m['method']==prev['method']
        assert prev['status']=='COMPLETE_STATE_SAVED' and prev['bytes']==files[old]['bytes']
        assert prev['sha256']==files[old]['sha256'] and prev['step']<=m['step']
        assert prev['step']<m['step'] or old.startswith('pilot1/test_R/')
        assert prev['origin']==m['origin']
        assert files[old]['nlink']==1 and src.resolve()==src
    parent=permanent('pilot1/test_R/complete_002000.pt')
    child=permanent('pilot1/test_SH/complete_002001.pt')
    assert child['origin']['sha256']==parent['sha256']==read(F/'pilot1/test_SH/restore.json')['parent']
    assert child['sha256']==files['pilot1/test_SH/complete_002001.pt']['sha256']
    for rel,h in KEEP.items():assert files[rel]['sha256']==h
    newest=read(F/'fit1/25000/last_checkpoint.json')
    assert newest['step']==22000 and newest['path']==str(F/list(KEEP)[-1]) and newest['sha256']==list(KEEP.values())[-1]
def refs():
    links=[]
    found=defaultdict(list)
    logs=defaultdict(list)
    text_files=0
    for top in (W,HERE.parent):
        for root,dirs,filenames in os.walk(top,followlinks=False):
            d=Path(root)
            for nm in dirs+filenames:
                p=d/nm
                if not p.is_symlink():continue
                link=os.path.normpath(os.path.join(d,os.readlink(p)))
                if any(link.startswith(str(F/d0)+'/') or link==str(F/d0) for d0 in ('fit1','pilot1')):
                    links.append([str(p),link])
            if d.is_relative_to(W) and not (d.is_relative_to(F) or d.is_relative_to(S)):continue
            if d.is_relative_to(HERE):continue
            for name in filenames:
                p=d/name
                if p.is_symlink() or not p.is_file() or p.suffix not in ('.py','.sh','.json','.jsonl','.log','.md','.txt','.yaml','.toml'):continue
                if p.stat().st_size>12_000_000:continue
                text_files+=1
                data=p.read_bytes()
                for rel in SELECT:
                    if rel.encode() in data or Path(rel).name.encode() in data and p.is_relative_to(F):
                        (logs if p.suffix=='.log' else found)[rel].append(str(p))
    assert not found and not links,(found,links)
    return dict(operational_references=dict(found),symlinks=links,historical_logs=dict(logs),text_files=text_files,
        scope='Symlinks under _wsjob and _remote, regular manifests, source and log files up to 12 MB under the full-view job, new identity job and remote code except this tool.')
def inventory():
    items={}
    for folder in ('fit1','pilot1'):
        for p in sorted((F/folder).rglob('*')):
            assert not p.is_symlink() and p.resolve()==p
            if p.is_dir():continue
            assert p.is_file() and p.stat().st_nlink==1
            r=footprint(p)
            r['sha256']=sha(p)
            assert footprint(p)=={k:v for k,v in r.items() if k!='sha256'}
            if p.suffix=='.pt' and p.with_suffix('.pt.json').exists():
                cert=read(p.with_suffix('.pt.json'))
                assert r['sha256']==cert['sha256'] and r['bytes']==cert['bytes'],p
            if p.name=='training_confidence.pt':
                assert r['sha256']==read(p.parent/'confidence_receipt.json')['map_sha256']
            items[str(p.relative_to(F))]=r
            if r['bytes']>100_000_000:print('HASH',p.relative_to(F),r['bytes'],r['sha256'][:14],free(),flush=True)
    return items
def scan(n):
    assert not SCAN.exists()
    before=free()
    files=inventory()
    dependencies(files)
    duplicates=defaultdict(list)
    for path,entry in files.items():
        if Path(path).name in CACHES:duplicates[entry['sha256']].append(path)
    mounts=[v.split() for v in Path('/proc/self/mountinfo').read_text().splitlines() if v.split()[4]=='/'][0]
    options=dict(k.split('=',1) for k in mounts[-1].split(',') if '=' in k)
    note=dict(xino=options.get('xino'),layers_visible=all(os.access(options[k],os.R_OK) for k in ('upperdir','lowerdir')),
          known_lower=footprint(W/'s1_h35_20261227/coord/scene/views.json'),
          run_marker=footprint(F/'q1.log'),
          method='Paths in stopped stages were created after migration. Layer directories cannot be addressed directly here. Allocation estimates use st_blocks. Observed release is measured separately.')
    result=dict(status='PREFLIGHT_PASS',source=sha(SRC),storage=str(F),disk_free=before,storage_type=mnt(F),
          cloud_root=str(BASE),cloud_mnt=mnt(BASE),processes_checked=n,checked_at=stamp(),overlay=note,
          files=files,cache_groups=dict(duplicates),rolling=SELECT,protected=KEEP,
          total_logical=sum(r['bytes'] for r in files.values()),allocated=sum(r['allocated'] for r in files.values()),
          references=refs())
    save(SCAN,result)

if __name__=='__main__':
    assert sys.argv[1:]==['--inspect']
    mount()
    with closed() as nr:
        scan(nr)

