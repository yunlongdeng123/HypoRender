"""Verify Turbo on the mounted Youyun volume. Sequential reads and fixed memory."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import resource

MODEL=Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo')
CLOUD=Path('/cloud/cloud-s3fs')
RECEIPT='f0727fac460c2297e061a35f8d54c329f5d12f484fafb18c587e124d74fe4263'
REPORT=Path('/root/autodl-tmp/_wsjob/scene065_consistency_20261221/generation/qwen/assets.json')

def require(ok,what):
    if not ok:
        raise RuntimeError(str(what))

def sha(path):
    digest=hashlib.sha256()
    buf=bytearray(4<<20)
    view=memoryview(buf)
    with path.open('rb',buffering=0) as f:
        while True:
            n=f.readinto(buf)
            if not n:
                break
            digest.update(view[:n])
    return digest.hexdigest()

def main():
    start=time.monotonic()
    require(subprocess.check_output(['findmnt','-no','FSTYPE',str(CLOUD)],text=True).strip()=='fuse.s3fs','Cloud mount missing')
    origin=MODEL/'download_receipt_20261215.json'
    require(sha(origin)==RECEIPT,'Turbo receipt')
    meta=json.loads(origin.read_bytes())
    require(meta['complete'] and meta['repo']=='Qwen/Qwen-Image-2.1-Turbo','Model identity')
    checks={}
    for item in sorted(meta['files'],key=lambda r:r['bytes']):
        name=item['file']
        p=MODEL/name
        size=item['bytes']
        require(p.stat().st_size==size and name not in checks,name)
        if name.endswith('.safetensors'):
            require(CLOUD in p.resolve(strict=True).parents and item['hf_lfs_sha256']==item['verified_sha256'],name)
        actual=sha(p)
        require(actual==item['verified_sha256'],name)
        checks[name]=dict(bytes=size,sha256=actual)
        print('Verified',name,size,round(time.monotonic()-start,1),flush=True)
    weights=[c for k,c in checks.items() if k.endswith('.safetensors')]
    require(len(checks)==17 and len(weights)==4,'Incomplete model')
    summary=dict(repo=meta['repo'],revision=meta['revision'],download_receipt_sha256=RECEIPT,
                 verified_files=len(checks),verified_weight_files=len(weights),
                 weight_bytes=sum(r['bytes'] for r in weights),hashes=checks,model_calls=0,code_sha256=sha(Path(__file__)))
    if REPORT.exists():
        require(json.loads(REPORT.read_bytes())==summary,'Existing receipt mismatch')
    else:
        REPORT.parent.mkdir(exist_ok=True,parents=True)
        with REPORT.open('x') as f:
            json.dump(summary,f,indent=2)
            f.write('\n')
    print('All hashes verified',sha(REPORT),'peak RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    main()
