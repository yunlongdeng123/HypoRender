"""Offload closed, multiply linked files once per inode, retaining read-through paths."""
from pathlib import Path
import os, sys, tempfile, fcntl, shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cold import W, D, B, C, guard, read, dump, sha, sig, safe, free

F=C/'linked'
INDEX='linked-index.json'
OLD={'s1_scan_20261230','s1_identity_20261230','s1_vehicle_full_20261230',
     's1_vehicle_b6_20261229','s1_vehicle_guarded_20261230','s1_vehicle_lr_20261228'}
PARENT={'s1_geometry_20261231/fit1/25000/rolling/step_021000.pt',
        's1_geometry_20261231/finish25/parent/complete_021000.pt'}

def allowed(k):
    p=Path(k)
    return k in PARENT or (p.parts[0] in OLD and p.name in {'training_confidence.pt','frozen_training_witnesses.pt'})

def compare(p,size,h):
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==size and sha(p)==h,p

def copy():
    F.mkdir(exist_ok=True)
    rows=[]
    for n,l,names in read(D/'remaining.json'):
        if l<2 or not all(map(allowed,names)):continue
        assert l==len(set(names))==len(names)
        src=safe(names[0]);s=sig(src)
        assert n==s[2] and l==s[5] and all(sig(safe(k))==s for k in names)
        h=sha(src);dst=F/(h+'.pt')
        if not dst.exists():
            with dst.open('xb') as output,src.open('rb') as inp:
                shutil.copyfileobj(inp,output,4<<20);output.flush();os.fsync(output.fileno())
        compare(dst,n,h)
        assert all(sig(safe(k))==s for k in names)
        rows.append(dict(names=names,stat=s,sha256=h,size=n))
        print('checked',n,l,h)
    assert len(rows)==7
    report=dict(rows=rows,bytes=sum(r['size'] for r in rows))
    dump(C/INDEX,report);dump(B/INDEX,report)
    print('copied',report['bytes'])

def target(row):
    h=row['sha256'];assert len(h)==64 and int(h,16)>0
    return F/(h+'.pt')

def release():
    assert not read(D/'refs.json')
    assert read(C/INDEX)==read(B/INDEX)
    doc=read(B/INDEX)
    opened=set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            for fd in (proc/'fd').iterdir():
                try:opened.add(os.readlink(fd))
                except FileNotFoundError:pass
            opened.update(line.split()[-1] for line in (proc/'maps').read_text().splitlines())
        except (FileNotFoundError,ProcessLookupError):pass
    for r in doc['rows']:
        compare(target(r),r['size'],r['sha256'])
        assert all(allowed(k) and sig(safe(k))==r['stat'] and str(safe(k)) not in opened for k in r['names'])
    before=free()
    for r in doc['rows']:
        for i,k in enumerate(r['names']):
            p=safe(k);s=sig(p)
            assert s[:4]==r['stat'][:4] and s[5]==len(r['names'])-i
            with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
                link=Path(tmp)/'read-through'
                link.symlink_to(target(r))
                assert link.stat().st_size==r['size'] and sig(p)==s
                os.replace(link,p)
                assert p.resolve(strict=True)==target(r)
        assert sha(W/r['names'][0])==r['sha256']
    os.sync()
    stamp=dict(before=before,after=free(),bytes=doc['bytes'],index=sha(B/INDEX))
    dump(B/'linked-done.json',stamp)
    print(stamp)

def restore(h):
    doc=read(C/INDEX)
    assert sha(C/INDEX)==read(Path(__file__).with_name('storage.json'))['linked']['index']
    r,=[v for v in doc['rows'] if v['sha256']==h]
    assert free()>r['size']+12_000_000_000
    remote=target(r);compare(remote,r['size'],h)
    paths=[]
    for k in r['names']:
        p=W/k
        assert allowed(k) and p.parent.resolve()==p.parent and p.is_relative_to(W) and '..' not in p.parts
        assert p.is_symlink() and p.resolve()==remote
        paths.append(p)
    with tempfile.TemporaryDirectory(dir=B) as tmp:
        base=Path(tmp)/'local'
        shutil.copyfile(remote,base);compare(base,r['size'],h)
        os.chmod(base,r['stat'][6]&0o777)
        os.utime(base,ns=(r['stat'][3],)*2)
        for p in paths:
            link=Path(tmp)/'next'
            os.link(base,link)
            assert p.is_symlink() and p.resolve()==remote
            os.replace(link,p)
    assert all(os.path.samefile(paths[0],p) for p in paths)
    compare(paths[0],r['size'],h)

if __name__=='__main__':
    guard()
    lock=(B/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if sys.argv[1]=='copy':copy()
    elif sys.argv[1]=='release':release()
    elif sys.argv[1]=='restore':restore(sys.argv[2])
    else:raise ValueError(sys.argv[1])
