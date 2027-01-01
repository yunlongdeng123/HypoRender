"""One-time deduplication of identical regenerable training confidence caches."""
from pathlib import Path
import os,shutil,hashlib,fcntl,json
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
D=N/'finish25'
digest='9e6584c98294d65000f89d8a456326cb77b2d0764d6a85620dc3cc5d1dfd17ad'
def signature(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(4<<20),b''):h.update(c)
    return h.hexdigest()
def free():return shutil.disk_usage(N).free
with (N/'sequence.lock').open('rb') as seq,(N.parent/'scene065_cut_20261219/fullq/.gpu_slot.lock').open('rb') as slot:
    assert __debug__ and (N/'scale25/PAUSE_AFTER_STAGE').is_file() and not Path('/dev/nvidia0').exists()
    for f in (seq,slot):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    free0=free();out=D/'dedup.json'
    ref=N/'fit1/10000/training_confidence.pt'
    assert not out.exists() and ref.resolve()==ref and signature(ref)==digest
    rows=[]
    for group in ('fit1','joint01','pilot1','scale25/pilot'):
        for p in sorted((N/group).rglob('training_confidence.pt')):
            assert p.resolve()==p and p.is_relative_to(N/group)
            if p.samefile(ref):continue
            st=p.stat();r=ref.stat()
            attrs=lambda t:(t.st_size,t.st_mode,t.st_uid,t.st_gid,t.st_dev)
            if attrs(st)!=attrs(r) or st.st_nlink!=1 or not (p.parent/'confidence_receipt.json').is_file():continue
            if signature(p)!=digest: continue
            tmp=p.with_suffix('.linked')
            assert p.stat()==st
            os.link(ref,tmp)
            assert tmp.samefile(ref)
            os.replace(tmp,p)
            assert p.samefile(ref)
            rows.append(str(p.relative_to(N)))
            print('OK',rows[-1],free(),flush=True)
    data=dict(sha256=digest,anchor=str(ref.relative_to(N)),files=rows,before=free0,after=free(),bytes_each=ref.stat().st_size)
    out.write_text(json.dumps(data,sort_keys=True)+'\n')
    print(data,flush=True)
