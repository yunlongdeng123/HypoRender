"""Read only ReCam checkpoint and VAE into a validated Youyun SSD working set."""
from pathlib import Path
import hashlib, os, json, shutil, subprocess, time
D=Path('/root/autodl-tmp/_wsjob/scene065_consistency_20261221/generation')
def verify_cache():
    data=json.loads((D/'recon_recam/cpu.json').read_bytes())['dependencies']
    folder=D/'ssd'
    folder.mkdir(exist_ok=True)
    assert subprocess.check_output(['findmnt','-no','FSTYPE','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs'
    assert shutil.disk_usage(folder).free > 12*1024**3
    paths={}
    for k in ('model','vae'):
        src=Path(data[k]); dest=folder/src.name
        partial=dest.with_suffix('.partial.'+str(os.getpid()))
        h=hashlib.sha256()
        if not dest.exists():
            with src.open('rb') as source,partial.open('xb') as out:
                for x in iter(lambda:source.read(4<<20),b''):
                    out.write(x);h.update(x)
                out.flush();os.fsync(out.fileno())
            assert h.hexdigest()==data[k+'_sha256']
            partial.replace(dest)
        h=hashlib.sha256()
        with dest.open('rb') as f:
            for x in iter(lambda:f.read(4<<20),b''): h.update(x)
        assert h.hexdigest()==data[k+'_sha256']
        paths[k]=dict(path=str(dest),source=str(src),sha256=h.hexdigest(),size=dest.stat().st_size)
        print(k,paths[k],flush=True)
    return paths
if __name__=='__main__':
    p=verify_cache()
    (D/'ssd/receipt.json').write_text(json.dumps(p,indent=2))

