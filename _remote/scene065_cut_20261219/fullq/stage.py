"""Ephemeral staging on the remote compute host only; do not mmap the large FUSE files."""
from pathlib import Path
import hashlib,json,shutil,sys,time
D=Path(__file__).resolve().parent
root=Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo')
dest=Path('/dev/shm/scene065_turbo')
if sys.argv[1]=='pe':
    root=Path('/cloud/cloud-s3fs/HypoRender-065-20261219/models/Qwen/Qwen-Image-2.1-PE-I2I')
    dest=Path('/dev/shm/scene065_pe')
    files=json.loads((D/'model_source.json').read_bytes())['files']
    assert json.loads((D/'verified.json').read_bytes())=={k['file']:k['verified_sha256'] for k in files}
else:
    assert sys.argv[1]=='fixed'
    files=json.loads((root/'download_receipt_20261215.json').read_bytes())['files']
dest.mkdir(exist_ok=True)
for rec in sorted(files,key=lambda t:-t['bytes']):
    src=root/rec['file']
    path=dest/rec['file']
    assert dest in path.resolve().parents and not path.is_symlink()
    if len(sys.argv)>2 and sys.argv[2]=='release':
        if path.is_file() and src.is_file() and src.stat().st_size==path.stat().st_size==rec['bytes']:
            path.unlink()
        continue
    n=rec['bytes']
    assert src.stat().st_size==n
    path.parent.mkdir(exist_ok=True)
    if len(sys.argv)>2 and sys.argv[2]=='shared' and n<(6<<30):
        continue
    if not path.exists():
        assert shutil.disk_usage(dest).free>n
        start=time.time()
        with path.open('xb') as dst:
            while dst.tell()<n:
                # Closing each read frees the FUSE scratch file on a small root disk.
                with src.open('rb') as handle:
                    handle.seek(dst.tell())
                    end=min(n,dst.tell()+(768<<20))
                    while dst.tell()<end:
                        buf=handle.read(min(8<<20,end-dst.tell()))
                        assert buf
                        dst.write(buf)
                print('stage',rec['file'],dst.tell(),n,round(time.time()-start,2),flush=True)
    assert path.stat().st_size==n
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for b in iter(lambda:fp.read(8<<20),b''): h.update(b)
    assert h.hexdigest()==rec['verified_sha256'],rec['file']
    print('verified',rec['file'],flush=True)
if len(sys.argv)>2 and sys.argv[2]=='shared':
    scratch=D/'model'
    scratch.mkdir(exist_ok=True)
    for rec in files:
        f=rec['file']
        path=scratch/f
        path.parent.mkdir(exist_ok=True)
        link=(dest/f if rec['bytes']>=6<<30 else root/f)
        if not path.is_symlink():
            path.symlink_to(link)
        assert path.resolve()==link.resolve() and path.stat().st_size==rec['bytes']

