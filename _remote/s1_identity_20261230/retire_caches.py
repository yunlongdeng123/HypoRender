#!/usr/bin/python3 -ISB
"""Deduplicate 15 redundant regular files in stopped stages with verified
independent replicas. Never rewrites a checkpoint, log, hardlink or symlink.
"""
import sys,os,stat
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import retire_remote as b
t=b.t
SELF=Path(__file__).resolve()
RECEIPT=t.HERE/'retire_caches.json'
PLAN=t.R/'cache-plan.json'
RETIRE=('fit1/5000','fit1/15000','pilot1/replay','pilot1/test_R','pilot1/test_SH')
RETAIN=('fit1/R','fit1/10000','fit1/20000','fit1/25000')
DIGEST={
    'training_confidence.pt':'7af6f1b0280989c846c612f80147e8bc570810359e8ca164094812a1a0e731f2',
    'frozen_training_witnesses.pt':'80d7d652bedfee1bad4232cfe86d3940ee3bc9738906c31b93139862b0ffdc8e',
    'input.ply':'8c6ea9816006ec167d116acbcfe36aad418cd67d17051bbefe475b4d2526d65d'}
DROP=tuple(d+'/'+n for d in RETIRE for n in DIGEST)
REPLICAS=tuple(d+'/'+n for d in RETAIN for n in DIGEST)
assert __debug__ and set(t.CACHES)==set(DIGEST)
def pre(f):
    assert len(DROP)==15 and set(DROP).isdisjoint(REPLICAS)
    assert len(set(f[p]['inode'] for p in DROP+REPLICAS))==27
    assert sum(f[p]['bytes'] for p in DROP)==5052048100
    assert t.read(t.DONE)['receipt']==t.sha(t.UP) and set(t.read(t.DONE)['released'])==set(b.WEIGHTS)
    b.verify_receipt(f)
    groups=t.read(t.SCAN)['cache_groups']
    assert set(groups)==set(DIGEST.values())
    for n,h in DIGEST.items():
        assert set(groups[h])=={d+'/'+n for d in RETIRE+RETAIN}
        assert {f[d+'/'+n]['sha256'] for d in RETIRE+RETAIN}=={h}
        assert all(f[d+'/'+n]['nlink']==1 for d in RETIRE+RETAIN)
    for d in RETIRE+RETAIN:
        p=t.F/d/'confidence_receipt.json'
        assert t.read(p)['map_sha256']==DIGEST['training_confidence.pt']
def check(f,removed):
    assert list(removed)==list(DROP[:len(removed)])
    paths={str(p.relative_to(t.F)) for d in ('fit1','pilot1') for p in (t.F/d).rglob('*') if not p.is_dir() or p.is_symlink()}
    expected=set(f)-set(removed)-set(b.WEIGHTS)
    assert paths==expected,sorted(paths^expected)[:10]
    for r in paths:b.unchanged(r,f)
    for r in (*b.WEIGHTS,*removed):assert not os.path.lexists(b.original(r))
    t.dependencies(f)
    return len(paths)
def refs():
    count=0
    mentions=[]
    links=[]
    for top in (t.W,t.HERE.parent):
        for root,dirs,names in os.walk(top,followlinks=False):
            d=Path(root)
            for name in dirs+names:
                p=d/name
                if not p.is_symlink():continue
                link=os.path.normpath(os.path.join(d,os.readlink(p)))
                if any(link==str(t.F/d0) or link.startswith(str(t.F/d0)+'/') for d0 in RETIRE):
                    links.append([str(p),link])
            if d.is_relative_to(t.HERE) or d.is_relative_to(t.R):continue
            if d.is_relative_to(t.W) and not (d.is_relative_to(t.F) or d.is_relative_to(t.S)):continue
            for name in names:
                p=d/name
                if p.is_symlink() or not p.is_file() or p.suffix not in ('.py','.sh','.json','.jsonl','.md','.txt','.yaml','.toml'):continue
                if p.stat().st_size>12_000_000:continue
                count+=1
                data=p.read_bytes()
                for key in DROP:
                    if key.encode() in data:mentions.append([str(p),key])
    assert not links and not mentions,(links,mentions)
    return dict(text_files=count,explicit_file_mentions=mentions,symlinks=links,
       scope='Stage links under _wsjob and _remote. Exact file paths in sources/metadata <=12 MB under full-view job, current job and _remote, excluding these retirement tools.',
       runtime_evidence=['s1_mask_roster_20261230/train_labels.py:115,124,146 reads fit1/R/training_confidence.pt. Preserve that location.',
       's1_vehicle_full_20261230/check_steps.py:130,163 checks separate confidence receipts and restore probes. All retained.',
       'runtime/code/train.py:49 writes witnesses. runtime/base_code/confidence.py:111 saves and hashes confidence. runtime/engine/scene/__init__.py:61 copies input.ply.',
       'runtime/code/evaluate.py:51 and research_evaluate.py:52 load old witnesses under OLD/formal_*, outside these stages.'])
def validate(f):
    pre(f)
    report=t.read(RECEIPT)
    assert report['release_sha256']==t.sha(t.DONE) and report['source']==t.sha(t.SCAN)
    assert set(report['removed'])==set(DROP)
    assert check(f,DROP)==report['unchanged_file_count']==248
    for r in REPLICAS:
        assert f[r]['sha256']==DIGEST[Path(r).name]
    print('CACHE_VERIFIED',report['logical'],report['allocated'],report['observed_change'],report['unchanged_file_count'],t.free(),flush=True)
def ensure_idle(paths):
    for attempt in range(10):
        try:return t.no_users(paths)
        except PermissionError:
            # SSH can briefly drop access to /proc fd entries during login.
            # Retry the entire check, never ignore an inaccessible process.
            if attempt==9:raise
            t.time.sleep(.4)
def release(f):
    assert not RECEIPT.exists()
    pre(f)
    removed=[r for r in DROP if not os.path.lexists(b.original(r))]
    check(f,removed)
    if removed:assert PLAN.exists()
    checks=refs()
    for n,h in DIGEST.items():
        r='fit1/R/'+n
        p=b.original(r)
        assert t.sha(p)==h
        print('REPLICA_REHASH',r,h,flush=True)
    n=ensure_idle([t.F/r for r in DROP+REPLICAS])
    check(f,removed)
    if not PLAN.exists():
        t.save(PLAN,dict(sha256=t.digest(t.encode(DROP)),source=t.sha(t.SCAN),release=t.sha(t.DONE),time=t.stamp()))
    a=t.read(PLAN)
    assert a['sha256']==t.digest(t.encode(DROP)) and a['source']==t.sha(t.SCAN) and a['release']==t.sha(t.DONE)
    already=len(removed)
    before=t.free()
    for r in DROP[already:]:
        p=b.original(r)
        assert p.parent in [t.F/d for d in RETIRE] and p.name in DIGEST
        assert p.resolve(strict=True)==p
        b.unchanged(r,f)
        for d in RETAIN:b.unchanged(d+'/'+p.name,f)
        assert f[r]['sha256']==DIGEST[p.name]==f['fit1/R/'+p.name]['sha256']
        ensure_idle([p])
        fd=os.open(p.parent,os.O_DIRECTORY|os.O_NOFOLLOW|os.O_RDONLY)
        try:
            s=os.stat(p.name,dir_fd=fd,follow_symlinks=False)
            assert stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_ino==f[r]['inode']
            assert s.st_ctime_ns==f[r]['ctime_ns'] and s.st_size==f[r]['bytes']
            os.unlink(p.name,dir_fd=fd)
            os.fsync(fd)
        finally:os.close(fd)
        assert not os.path.lexists(p)
        removed.append(r)
        print('DUPLICATE_REMOVED',r,t.free(),flush=True)
    after=t.free()
    count=check(f,removed)
    assert count==248 and removed==list(DROP)
    t.save(RECEIPT,dict(status='EXACTLY_MATCHING_REDUNDANT_CACHE_FILES_REMOVED',
      tool=t.sha(SELF),source=t.sha(t.SCAN),release_sha256=t.sha(t.DONE),
      started_at=a['time'],finished_at=t.stamp(),checked_processes=n,references=checks,
      logical=sum(f[r]['bytes'] for r in removed),allocated=sum(f[r]['allocated'] for r in removed),
      already_removed_before_this_invocation=already,free_before=before,free_after=after,observed_change=after-before,
      unchanged_file_count=count,protected=t.KEEP,
      retained={r:f[r] for r in REPLICAS},removed={r:f[r] for r in DROP},rehashed_source='fit1/R',
      recovery='Copy same-name retained fit1/R file only when needed. Check space, job locks and missing destination, verify length and SHA-256 before and after. Use independent regular copies. All original JSON receipts, probes and logs remain.',
      original_root=str(t.F),restore_from={r:'fit1/R/'+Path(r).name for r in DROP}))
    validate(f)
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--release-duplicates','--verify')
    t.mount()
    with t.closed():
        (release if sys.argv[1]=='--release-duplicates' else validate)(b.records())
