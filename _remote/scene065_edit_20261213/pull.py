"""Local Windows receiver, restricted to individual preview files and small reports."""
from pathlib import Path
import hashlib,json,os,re,subprocess,sys,tempfile,shutil
HOST='wm-vgpu-1011'
BASE='/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric'
D=Path('D:/worldsim_artifacts/scene065_edit_20261213/metric')
ROOT=Path(__file__).resolve().parent
PAGE=ROOT.parents[1]/'deliverables/research/scene065_edit_20261213'

def grab(names):
    assert len(names)<=500
    # Length-framed individual files, each checked before read. No directory recursion.
    source=r"""
from pathlib import Path
import sys,hashlib,re
root=Path(%r).resolve()
for n in %r:
 p=(root/n).resolve()
 if root not in p.parents or p.suffix not in ['.json','.png','.mp4']:raise ValueError(n)
 limit={'.json':2000000,'.png':600000,'.mp4':7000000}[p.suffix]
 if not 0<p.stat().st_size<=limit:raise ValueError(n)
 b=p.read_bytes()
 sys.stdout.buffer.write((str(len(b))+' '+hashlib.sha256(b).hexdigest()+'\n').encode()+b)
"""%(BASE,names)
    p=subprocess.Popen(['ssh','-T','-oBatchMode=yes','-oServerAliveInterval=20',HOST,'/usr/bin/python3 -Bu -'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        p.stdin.write(source.encode());p.stdin.close()
        for n in names:
            header=p.stdout.readline().split()
            if len(header)!=2:raise RuntimeError(n)
            amount,h=header
            assert 0<int(amount)<=7000000
            data=p.stdout.read(int(amount))
            assert len(data)==int(amount) and hashlib.sha256(data).hexdigest()==h.decode()
            yield n,data
        assert p.wait(timeout=60)==0
    finally:
        if p.poll() is None:p.kill();p.wait()

def write(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_bytes()==b:return
    tmp=p.with_suffix('.new')
    tmp.write_bytes(b)
    tmp.replace(p)

def pull(kind,version):
    assert version.isalnum() and kind in ('motion','snapshots')
    name=version+'/'+kind+'.json'
    data=next(iter(list(grab([name]))))[1]
    meta=json.loads(data)
    files=meta['files']; assert len(files)==(372 if kind=='snapshots' else 3)
    bucket=D/version
    checks={}
    for n,r in files.items():
        assert re.fullmatch(r'media/(?:[a-zA-Z0-9_]+/front(?:_left|_right)?_(?:native|control|candidate|mask)\.png|(?:queue|queue_rig|ego_rig)\.mp4)',n)
        checks.setdefault(r['sha'],[]).append(n)
    missing={}
    for h,items in checks.items():
        dest=bucket/items[0]
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest()==h:continue
        prior=D.parent/'selected3'/items[0]
        if not dest.exists() and prior.is_file() and hashlib.sha256(prior.read_bytes()).hexdigest()==h:
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.link(prior,dest)
            continue
        missing[version+'/'+items[0]]=h
    if missing:
        for n,blob in grab(list(missing)):
            assert hashlib.sha256(blob).hexdigest()==missing[n]
            write(D/n,blob)
    for h,items in checks.items():
        src=bucket/items[0]
        for item in items:
            target=bucket/item
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                os.link(src,target)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==h
    write(bucket/(kind+'.json'),data)
    print(kind,len(files),len(checks),sum((bucket/items[0]).stat().st_size for items in checks.values()))
if __name__=='__main__':
    if sys.argv[1]=='checks':
        names=sys.argv[2:]
        assert all(re.fullmatch(r'(?:cpu/(?:front|front_right|front_left)/done|geometry|inputs|gpu_check|appearance_test|preflight|live_check|preparation|bridge_check|release|registry_check|bundle|road_receipt)\.json',name) for name in names)
        for name,b in grab(names):
            write(D/'checks'/name,b);print(name,len(b))
    else:pull(*sys.argv[1:])
