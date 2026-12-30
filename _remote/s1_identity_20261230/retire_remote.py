#!/usr/bin/python3 -ISB
"""Archive and explicitly retire only six pre-selected rolling checkpoints.

An immutable manifest is written to the private s3fs mount after stream readback.
Recovery uses the original path and digest in restore.json. No other weight,
sidecar, log, symlink, cache or stage is modified. Use python3 -ISB.
"""
import sys,os,stat,hashlib,fcntl,json,time
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import retire_scan as t
assert __debug__
SELF=Path(__file__).resolve()
LIMIT=8_000_000_000
WEIGHTS=tuple(t.SELECT)
ASSETS=tuple(x for rel in WEIGHTS for x in (rel,rel+'.json'))
def mkdir(p):
    if p!=t.BASE and p!=t.R:
        assert p.is_relative_to(t.BASE) and '..' not in p.parts
        mkdir(p.parent)
    if p!=t.BASE:p.mkdir(mode=0o700,exist_ok=True)
    t.private(p)
def original(rel):
    p=t.F/rel
    assert p.is_relative_to(t.F) and '..' not in p.parts and p.resolve()==p,rel
    return p
def records():
    s=t.read(t.SCAN)
    assert s['source']==t.sha(t.SRC) and s['status']=='PREFLIGHT_PASS'
    assert s['rolling']==t.SELECT and s['protected']==t.KEEP
    assert not s['references']['symlinks'] and not s['references']['operational_references']
    f=s['files']
    assert len(WEIGHTS)==6 and len(set(ASSETS))==12
    assert sum(f[r]['bytes'] for r in WEIGHTS)==3_797_705_618
    assert sum(f[r]['bytes'] for r in ASSETS)<LIMIT-1_000_000
    return f
def unchanged(r,f):
    p=original(r)
    assert p.resolve(strict=True)==p and not p.is_symlink() and p.is_file()
    assert t.footprint(p)=={k:v for k,v in f[r].items() if k!='sha256'},r
    assert f[r]['nlink']==1
def consistent(f,removed):
    assert set(removed)<=set(WEIGHTS)
    paths={str(p.relative_to(t.F)) for d in ('fit1','pilot1') for p in (t.F/d).rglob('*') if not p.is_dir() or p.is_symlink()}
    assert paths==set(f)-set(removed),list(paths^(set(f)-set(removed)))[:10]
    for r in paths:unchanged(r,f)
    for r in removed:assert not os.path.lexists(original(r))
    t.dependencies(f)
def check_cloud(q,size):
    assert q.is_relative_to(t.D) and q.resolve(strict=True)==q and q.is_file()
    st=q.stat()
    assert st.st_size==size and st.st_uid==0 and st.st_nlink==1 and not (st.st_mode&0o077),(q,st)
def writeone(q,source,size,sha):
    mkdir(q.parent)
    assert not q.is_symlink() and q.resolve()==q
    assert t.free()>12_000_000_000 and t.mnt(q.parent)==[str(t.C),'fuse.s3fs']
    if not q.exists():
        h=hashlib.sha256()
        with q.open('xb') as w:
            if isinstance(source,bytes):
                assert len(source)==size and w.write(source)==size
                h.update(source)
            else:
                with source.open('rb') as fp:
                    for b in iter(lambda:fp.read(4<<20),b''):
                        h.update(b)
                        assert w.write(b)==len(b)
                    t.drop(fp)
            assert w.tell()==size and h.hexdigest()==sha
            w.flush()
            os.fsync(w.fileno())
    check_cloud(q,size)
    got=t.sha(q)
    assert got==sha,(q,got,sha)
    print('READBACK',q.relative_to(t.D),size,got,t.free(),flush=True)
def index(f):
    return dict(version=1,created_from=t.sha(t.SCAN),scope='Only superseded rolling checkpoints and matching sidecars. Original sidecars are retained.',
        source_root=str(t.F),cloud_dir=str(t.D),
        restore=['Look up the original absolute destination and matching cloud file in entries. Keep newer permanent states and last_checkpoint.json unchanged.',
        'Check the private mount, run locks, no active writers, and enough space. Verify source length and SHA-256.',
        'Copy to a private, exclusively created temporary file in the original destination directory. Verify length, SHA-256 and match the preserved .pt.json.',
        'Publish at the original path only if absent, never overwrite. Check SHA-256 once more.'],
        entries={r:dict(source=str(t.F/r),cloud=str(t.D/r),bytes=f[r]['bytes'],sha256=f[r]['sha256'],mode=f[r]['mode'],
            action='retained sidecar' if r.endswith('.json') else 'cold rolling checkpoint',
            permanent=str(t.F/t.SELECT[r.removesuffix('.json')])) for r in ASSETS},
        permanent={r:f[r]['sha256'] for r in dict.fromkeys([*t.SELECT.values(),*t.KEEP])})
def prove(f):
    m=t.encode(index(f))
    check_cloud(t.REMOTE,len(m))
    assert t.REMOTE.read_bytes()==m
    for r in ASSETS:check_cloud(t.D/r,f[r]['bytes'])
    return t.digest(m)
def archive(f):
    assert not t.DONE.exists() and not t.UP.exists()
    consistent(f,[])
    start=t.stamp()
    before=t.free()
    for r in ASSETS:
        unchanged(r,f)
        writeone(t.D/r,original(r),f[r]['bytes'],f[r]['sha256'])
        unchanged(r,f)
    m=t.encode(index(f))
    assert sum(f[r]['bytes'] for r in ASSETS)+len(m)<=LIMIT
    writeone(t.REMOTE,m,len(m),t.digest(m))
    h=prove(f)
    consistent(f,[])
    t.save(t.UP,dict(status='S3FS_SIZE_AND_SHA256_READBACK_VERIFIED',source=t.sha(t.SCAN),
           tool=t.sha(SELF),began_at=start,finished_at=t.stamp(),disk_start=before,disk_finish=t.free(),
           restore=str(t.REMOTE),restore_sha256=h,cloud_bytes=sum(f[r]['bytes'] for r in ASSETS)+len(m),
           readback=[dict(**e,verified=True) for e in index(f)['entries'].values()]))
def verify_receipt(f):
    info=t.read(t.UP)
    assert info['source']==t.sha(t.SCAN) and info['status']=='S3FS_SIZE_AND_SHA256_READBACK_VERIFIED'
    assert info['restore']==str(t.REMOTE) and info['restore_sha256']==prove(f)
    assert info['readback']==[dict(**e,verified=True) for e in index(f)['entries'].values()]
    return info
def release(f):
    assert not t.DONE.exists()
    info=verify_receipt(f)
    mkdir(t.R)
    # A durable intent must predate every authorized unlink. Interrupted release
    # may resume only from the same verified archive and the same allowlist.
    plan=t.R/'rolling-release-plan.json'
    if not plan.exists():
        consistent(f,[])
        t.save(plan,dict(free=t.free(),time=t.stamp(),receipt=t.sha(t.UP),paths_sha256=t.digest(t.encode(WEIGHTS))))
    a=t.read(plan)
    assert a['receipt']==t.sha(t.UP) and a['paths_sha256']==t.digest(t.encode(WEIGHTS))
    removed=[r for r in WEIGHTS if not os.path.lexists(original(r))]
    assert removed==list(WEIGHTS[:len(removed)])
    consistent(f,removed)
    for r in dict.fromkeys([*t.SELECT.values(),*t.KEEP,'pilot1/test_SH/complete_002001.pt']):
        assert t.sha(original(r))==f[r]['sha256']
        print('PROTECTED',r,f[r]['sha256'],flush=True)
    refs=t.refs()
    n=t.no_users([original(r) for r in WEIGHTS])
    consistent(f,removed)
    t.mount()
    verify_receipt(f)
    for i,r in enumerate(WEIGHTS):
        if r in removed:continue
        assert r in t.SELECT and r not in t.KEEP and r.endswith('.pt') and '/rolling/' in r
        p=original(r)
        assert p.parent.name=='rolling' and p.parent.parent.name!='25000'
        t.dependencies(f)
        unchanged(r,f)
        unchanged(t.SELECT[r],f)
        check_cloud(t.D/r,f[r]['bytes'])
        t.no_users([p])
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
        print('RELEASED',r,f[r]['bytes'],t.free(),flush=True)
    consistent(f,removed)
    assert removed==list(WEIGHTS)
    after=t.free()
    t.save(t.DONE,dict(status='SIX_SUPERSEDED_ROLLING_CHECKPOINTS_RELEASED',tool=t.sha(SELF),
        receipt=t.sha(t.UP),restore=info['restore'],restore_sha256=info['restore_sha256'],
        checked_processes=n,references=refs,started_at=a['time'],finished_at=t.stamp(),
        free_before=a['free'],free_after=after,observed_change=after-a['free'],initial_inventory_free=t.read(t.SCAN)['disk_free'],
        logical=sum(f[r]['bytes'] for r in removed),allocated=sum(f[r]['allocated'] for r in removed),
        released={r:f[r] for r in removed},protected=t.KEEP,
        permanent_sha_rechecked=index(f)['permanent'],untouched_files=len(f)-len(removed),
        surviving_metadata_all_match=True,unchanged_sidecars=[r+'.json' for r in removed]))
def main():
    assert len(sys.argv)==2 and sys.argv[1] in ('--archive','--release-rolling','--verify')
    t.mount()
    with t.closed():
        f=records()
        if sys.argv[1]=='--archive':return archive(f)
        if sys.argv[1]=='--release-rolling':return release(f)
        verify_receipt(f)
        done=t.read(t.DONE)
        assert done['receipt']==t.sha(t.UP) and set(done['released'])==set(WEIGHTS)
        if (t.HERE/'retire_caches.json').exists():
            from retire_caches import validate
            validate(f)
        else:consistent(f,WEIGHTS)
        print('VERIFIED',done['logical'],done['allocated'],done['observed_change'],done['untouched_files'],t.free(),flush=True)
if __name__=='__main__':main()
