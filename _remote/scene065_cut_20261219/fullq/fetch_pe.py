"""Run on the remote GPU host only. Stage official files in tmpfs and verify against the earlier 15-file receipt."""
import concurrent.futures as cf
from pathlib import Path
import json,hashlib,os,subprocess,shutil,time
D=Path(__file__).resolve().parent
repo='Qwen/Qwen-Image-2.1-PE-I2I'
base=Path('/cloud/cloud-s3fs/HypoRender-065-20261219/models')/repo
stage=Path('/dev/shm/scene065_pe_i2i')
stage.mkdir(exist_ok=True)
base.mkdir(parents=True,exist_ok=True)
manifest=json.loads((D/'model_source.json').read_bytes())['files']
assert len(manifest)==15 and all(t['repo']==repo and Path(t['file']).name==t['file'] for t in manifest)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def fetch(t):
    name=t['file']
    size=t['bytes']
    target=base/name
    staging=stage/name
    want=t['verified_sha256']
    if target.exists():
        assert target.stat().st_size==size and digest(target)==want
        return name,want
    downloaded=staging.stat().st_size if staging.exists() else 0
    def chunk(i):
        end=min(i+32*1024**2,size)
        for root in ('https://modelscope.cn/models/'+repo+'/resolve/master/',
                    'https://hf-mirror.com/'+repo+'/resolve/'+t['revision']+'/'):
            proc=subprocess.run(['curl','--retry','2','--range',f'{i}-{end-1}','-sfL','--connect-timeout','10','--max-time','120',root+name],stdout=subprocess.PIPE)
            exact_metadata=(size>32*1024**2 or hashlib.sha256(proc.stdout).hexdigest()==want)
            if proc.returncode==0 and len(proc.stdout)==end-i and exact_metadata:
                with staging.open('r+b') as fp:
                    fp.seek(i); fp.write(proc.stdout)
                return
        raise IOError((name,i))
    if downloaded and downloaded<=size and digest(staging)!=want:
        # A failed multi-range transfer may have gaps despite a full logical size.
        # Restart our own tmpfs transfer. Never truncate any existing project asset.
        assert staging.parent==stage and not staging.is_symlink()
        staging.unlink()
        downloaded=0
    if downloaded<size:
        assert (size-downloaded)<shutil.disk_usage(stage).free
        staging.touch(exist_ok=True)
        with cf.ThreadPoolExecutor(12) as pool:
            for n,_ in enumerate(pool.map(chunk,range(downloaded,size,32*1024**2))):
                if n%20==0: print(name,n,flush=True)
    assert staging.stat().st_size==size and digest(staging)==want,name
    print('staged',name,flush=True)
    with staging.open('rb') as src,target.open('xb') as dst:
        shutil.copyfileobj(src,dst,4<<20)
    assert target.stat().st_size==size and digest(target)==want,name
    if staging.parent==stage and not staging.is_symlink():
        staging.unlink()
    print('verified',name,flush=True)
    return name,want
verified=dict(fetch(t) for t in sorted(manifest,key=lambda x:x['bytes']))
(D/'verified.json').write_text(json.dumps(verified,indent=2))

