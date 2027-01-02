"""Verified remote-only migration of closed experiments. Copy and release are separate commands."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,io,json,os,sys,stat,subprocess,shutil,tarfile,tempfile,time,fcntl
W=Path('/root/autodl-tmp/_wsjob')
N=W/'s1_geometry_20261231'
D=W/'s2_zero_20270102'
A=Path('/cloud/cloud-s3fs/HypoRender-065-20261219')
C=A/'ssd-tier/20270102-pre-vace'
HOME=Path(__file__).resolve().parent
B=D/'cold';B.mkdir(exist_ok=True)
def free():return shutil.disk_usage(W).free
def guard():
    assert __debug__ and not Path('/dev/nvidia0').exists()
    assert A.parent.is_mount() and C.resolve()==C and (A/'location-91b82.txt').read_text().startswith('HypoRender 065')
    assert free()>12_500_000_000
    for p in [N/'finish25',N/'vis10']:
        assert all((p/(k+'.exit')).read_text().strip()=='0' for k in ('queue','edits','cpu'))
    assert json.loads((N/'vis10/STOP_AT_10000.json').read_bytes())['hold']
def dump(p,x):
    data=(json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True)+'\n').encode()
    if p.exists():assert p.read_bytes()==data,p
    else:
        with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        assert p.read_bytes()==data,p
def read(p):return json.loads(p.read_bytes())
def sig(p):
    s=p.lstat();assert stat.S_ISREG(s.st_mode)
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink,s.st_mode]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def plan():
    guard()
    assert not (B/'plan.json').exists()
    roots={
        'diagnostic20': ['s1_geometry_20261231/review20/health20'],
        'controls':['s1_geometry_20261231/'+a for a in ['joint01','editgeo/G10','editgeo/S10','editgeo/blend','F20','pilot1','probe_v1','vis10/pilot','finish25/next']],
        'previous':['s1_vehicle_full_20261230/'+a for a in ['fit1','U10','V10','U15','K10','P10','L10','Q10']],
        'ablation':['s1_vehicle_b6_20261229','s1_vehicle_guarded_20261230','s1_blackcar_20261230','s1_scan_20261230/fit1','s1_scan_20261230/edits','s1_identity_20261230/fit1'],
        'states':['s1_geometry_20261231/'+a for a in ['fit1','finish25/parent','finish25/formal','vis10/fit']]
    }
    selected={};skipped=0;dev=(D/'wan.log').stat().st_dev
    for tag,details in roots.items():
        rows=[]
        for name in details:
            folder=W/name
            assert folder.is_dir() and folder.resolve()==folder
            for root,dirs,files in os.walk(folder):
                dirs.sort()
                for f in sorted(files):
                    p=Path(root)/f
                    st=p.lstat()
                    if not stat.S_ISREG(st.st_mode) or st.st_dev!=dev:continue
                    if st.st_nlink>1:
                        skipped+=1;continue
                    if p.suffix not in ('.pt','.npz','.npy','.bin','.png','.jpg','.mp4','.ply','.pth','.webm','.safetensors','.exr','.ptz','.ckpt','.jpeg','.u8'):continue
                    if tag=='states':
                        if p.suffix!='.pt' or st.st_size<120_000_000:continue
                        if p in [N/'finish25/formal/complete_025000.pt',N/'vis10/fit/10000/complete_010000.pt',N/'fit1/20000/complete_020000.pt']:continue
                        if p.is_relative_to(N/'vis10/fit') and 'rolling' not in p.parts and not f.startswith('restore_probe'):continue
                    elif st.st_size<10000:continue
                    assert p.resolve()==p and p.is_relative_to(W)
                    rows.append([str(p.relative_to(W)),sig(p)])
        groups=[];size=0
        for item in rows:
            if size+item[1][2]>780_000_000:size=0
            if size==0:groups.append([])
            size+=item[1][2];groups[-1].append(item)
        for j,g in enumerate(groups):selected[f'{tag}-{j:03}']=g
        print(tag,len(rows),sum(v[2] for k,v in rows),len(groups))
    keys=[k for v in selected.values() for k,_ in v]
    assert len(set(keys))==len(keys)>0
    print('kept hard links',skipped)
    dump(B/'plan.json',dict(free=free(),groups=selected))
class HashReader:
    def __init__(self,f):self.f=f;self.hasher=hashlib.sha256()
    def read(self,n):b=self.f.read(n);self.hasher.update(b);return b
def checktar(p,expected):
    assert p.stat().st_size==expected['bytes']
    with p.open('rb') as src:
        try:os.posix_fadvise(src.fileno(),0,0,4)
        except OSError:pass
        r=HashReader(src)
        with tarfile.open(fileobj=r,mode='r|',bufsize=1024*1024) as t:
            for member,row in zip(t,expected['rows'],strict=True):
                name,s,h=row;assert member.isfile() and member.name==name and member.size==s[2]
                assert safe(name).is_relative_to(W)
                b=hashlib.sha256()
                with t.extractfile(member) as g:
                    for data in iter(lambda:g.read(1<<20),b''):b.update(data)
                assert b.hexdigest()==h
        while r.read(1<<20):pass
        assert r.hasher.hexdigest()==expected['sha256']
def safe(k):
    p=W/k
    assert not Path(k).is_absolute() and p.resolve()==p and p.is_relative_to(W) and '..' not in Path(k).parts
    return p
def copy(name):
    guard()
    target=C/(name+'.tar');receipt=B/(name+'.json')
    if receipt.exists():
        doc=read(receipt);assert read(C/receipt.name)==doc and target.stat().st_size==doc['bytes'];return
    print('copy',name,free())
    tmp=B/(name+'.writing');items=[]
    with tarfile.open(tmp,mode='w',format=tarfile.PAX_FORMAT,copybufsize=1<<20) as t:
        for k,s in plan_data['groups'][name]:
            p=safe(k);assert sig(p)==s and s[5]==1
            with p.open('rb') as f:
                info=t.gettarinfo(arcname=k,fileobj=f);assert info.isreg() and info.name==k
                r=HashReader(f);t.addfile(info,r);dig=r.hasher.hexdigest()
            assert sig(p)==s
            if p.suffix=='.pt' and Path(str(p)+'.json').exists():
                m=read(Path(str(p)+'.json'))
                if 'sha256' in m:assert dig==m['sha256']
            items.append([k,s,dig])
    doc=dict(archive=target.name,bytes=tmp.stat().st_size,sha256=sha(tmp),rows=items)
    if not target.exists():
        with tmp.open('rb') as src,target.open('xb') as dst:
            shutil.copyfileobj(src,dst,4<<20);dst.flush();os.fsync(dst.fileno())
    checktar(target,doc)
    dump(C/receipt.name,doc);dump(receipt,doc)
    tmp.unlink()
    print('verified',name,doc['bytes'],free())
def restore(name):
    assert name and Path(name).name==name and name not in ('.','..')
    summary=read(HOME/'storage.json')['objects'][name]
    assert sha(C/(name+'.json'))==summary['manifest']
    doc=read(C/(name+'.json'));assert doc['archive']==name+'.tar' and doc['sha256']==summary['sha256']
    assert sha(C/doc['archive'])==doc['sha256']
    assert free()>doc['bytes']+11000000000
    with tarfile.open(C/doc['archive'],mode='r|',bufsize=1024*1024) as tf:
        for m,(k,s,h) in zip(tf,doc['rows'],strict=True):
            assert m.name==k and m.isreg() and m.size==s[2]
            p=safe(k)
            if not p.exists():
                p.parent.mkdir(exist_ok=True,parents=True)
                with tempfile.NamedTemporaryFile(dir=p.parent) as f:
                    shutil.copyfileobj(tf.extractfile(m),f,4<<20);f.flush();os.fsync(f.fileno())
                    assert sha(Path(f.name))==h
                    os.chmod(f.name,s[6]&0o777);os.utime(f.name,ns=(s[3],s[3]));os.link(f.name,p)
            assert sha(p)==h
def release():
    guard()
    assert read(C/'verified.json')==read(B/'verified.json')
    ready=read(B/'verified.json')
    assert set(ready['objects'])==set(plan_data['groups'])
    locked=set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            for fd in (proc/'fd').iterdir():
                try:locked.add(os.readlink(fd))
                except FileNotFoundError:pass
            locked.update(line.split()[-1] for line in (proc/'maps').read_text().splitlines())
        except (FileNotFoundError,ProcessLookupError):pass
    for n,h in ready['objects'].items():
        doc=read(B/(n+'.json'));p=C/(n+'.tar')
        assert read(C/(n+'.json'))==doc and h==doc['sha256'] and p.stat().st_size==doc['bytes']
        assert [[k,s] for k,s,d in doc['rows']]==plan_data['groups'][n]
        for k,s,d in doc['rows']:
            loc=safe(k);assert sig(loc)==s and str(loc) not in locked and s[5]==1
    before=free()
    with (B/'released.jsonl').open('x') as log:
        for n,rows in plan_data['groups'].items():
            guard()
            for k,s in rows:
                loc=safe(k);assert sig(loc)==s
                loc.unlink()
            print(json.dumps([n,free()]),file=log,flush=True)
    os.sync()
    dump(B/'done.json',dict(before=before,after=free(),bytes=ready['source_bytes'],verified=sha(B/'verified.json')))
    print(read(B/'done.json'))
if __name__=='__main__':
    guard()
    lock=(B/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cmd=sys.argv[1]
    if cmd=='plan':plan();sys.exit()
    if cmd=='restore':restore(sys.argv[2]);sys.exit()
    plan_data=read(B/'plan.json')
    if cmd=='copy':
        C.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(copy,plan_data['groups']))
        objects={n:read(B/(n+'.json'))['sha256'] for n in plan_data['groups']}
        doc=dict(objects=objects,source_bytes=sum(s[2] for rows in plan_data['groups'].values() for k,s in rows))
        dump(C/'verified.json',doc);dump(B/'verified.json',doc)
        print('COPY_COMPLETE',len(objects),doc['source_bytes'])
    elif cmd=='release':release()
    else:raise ValueError(cmd)
