"""Verify reused SparseDrive-S assets, isolated loader and observation conversion. No inference."""
from importlib.metadata import version
from pathlib import Path
import hashlib, json, os, sys, subprocess, tarfile
import numpy as np
from adapter import (ROOT, SHARED, MODEL_SRC, CHECKPOINT, CHECKPOINT_SHA, PINS,
                     check_sources, convert_info, ORIGIN_XY)


def need(condition,message):
    if not condition:
        raise RuntimeError(message)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):h.update(chunk)
    return h.hexdigest()


def verify():
    fs=subprocess.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],text=True)
    need(fs.strip()=='fuse.s3fs','check cloud mount')
    need((ROOT/'python.txt').read_text().strip()==sys.executable,'use the interpreter in python.txt')
    check_sources()
    src=SHARED/'src.tar.gz'
    digest=sha(src)
    need(digest=='388a579ccfd4b227a49cd4a88cb169aecad9b3e4e707db1fac88fb0c85864050','archive')
    matched=0
    with tarfile.open(src,'r:gz') as archive:
        for item in archive:
            rel=Path(*Path(item.name).parts[1:])
            if not item.isfile() or not rel.match('*.py') or rel.parts[0]!='projects':
                continue
            p=MODEL_SRC/rel
            need(p.read_bytes()==archive.extractfile(item).read(),'source '+str(rel))
            matched+=1
    need(matched>10,'missing project sources')
    need(sha(CHECKPOINT)==CHECKPOINT_SHA,'cloud digest')
    link=ROOT/'stage2.pth'
    if not link.is_symlink() and not link.exists():
        link.symlink_to(CHECKPOINT)
    need(link.resolve()==CHECKPOINT,'unexpected checkpoint path')
    version_info={name:version(name) for name in
                  ('torch','torchvision','numpy','Pillow','mmdet','mmcv-full','scipy','einops')}
    times=[]
    unix=[]
    for raw in range(60,105):
        packet=json.loads((ROOT.parent/'full'/f'raw{raw:03d}.json').read_text())
        need(packet['projection']=='full-height-v2' and packet['raw']==raw,'observation version')
        orig=packet['state']
        info=convert_info(orig)
        need(info['accelerate']==orig['linear_acceleration'],'acceleration mismatch')
        times.append(info['current_timestamp'])
        unix.append(orig['current_timestamp'])
    dt=np.float32(times)[5:]-np.float32(times)[:-5]
    need(np.max(abs(dt-.5))<.001,'temporal interval')
    return dict(architecture='SparseDrive-S',stage=2,source='https://github.com/swc-17/SparseDrive/tree/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1',
        checkpoint=dict(path=str(CHECKPOINT),sha256=CHECKPOINT_SHA,bytes=CHECKPOINT.stat().st_size,
            url='https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth'),
        matched_upstream_python_files=matched,archive_sha256=digest,
        launcher_commit='fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95',
        pin_checks={p.name:d for p,d in PINS.items()},adapter_sha256=sha(ROOT/'adapter.py'),
        python=sys.executable,versions=version_info,
        timing=dict(first=60,last=104,total=len(times),clock='relative_timestamp',
            unique_float32_relative=len(set(np.float32(times))),unique_float32_unix=len(set(np.float32(unix))),
            min_dt5_s=float(dt.min()),max_dt5_s=float(dt.max())),
        offset_xy_m=ORIGIN_XY,cpu_operators=['Torch grid_sample aggregation','Torch SDPA','sequential camera backbone'],
        cuda_entry=['Torch grid_sample aggregation','Torch SDPA fp16 input','simultaneous cameras'],
        cuda_validated=False)


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))
