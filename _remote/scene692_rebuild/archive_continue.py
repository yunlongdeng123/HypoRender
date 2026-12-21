"""Archive completed continuation milestones to mounted object storage."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from archive_run import CLOUD, ROOT, digest


def copy_stage(stage, ready):
    base = CLOUD / 'continuation-1797853824313258072' / f'{stage.name}-{ready["sha"][:12]}'
    base.mkdir(exist_ok=True, parents=True)
    expected = dict(ready['files'], **{'final.pt': ready['sha']})
    expected['ready.json'] = digest(stage / 'ready.json')

    def copy_one(item):
        filename, signature = item
        src, dst = stage / filename, base / filename
        assert src.is_file() and digest(src) == signature
        if not dst.exists():
            with src.open('rb') as i, dst.open('xb') as o:
                shutil.copyfileobj(i, o, 4 * 1024 * 1024)
        assert dst.stat().st_size == src.stat().st_size and digest(dst) == signature
        return dict(name=filename, sha256=signature, bytes=src.stat().st_size)

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(copy_one, sorted(expected.items())))
    result = dict(step=ready['step'], from_sha=ready['from_sha'], sha=ready['sha'],
                  binding=ready['binding'], destination=str(base), verified=True, files=rows)
    payload = (json.dumps(result,indent=2)+'\n').encode()
    cloud_receipt = base / 'archive.json'
    if not cloud_receipt.exists():
        with cloud_receipt.open('xb') as stream:
            stream.write(payload)
    assert cloud_receipt.read_bytes() == payload
    tmp = stage / 'archive.tmp'
    tmp.write_bytes(payload)
    tmp.replace(stage / 'archive.json')
    print('ARCHIVED',ready['step'],len(rows),sum(r['bytes'] for r in rows),flush=True)


def main():
    mounted = subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()
    assert mounted == 'fuse.s3fs'
    deadline = time.monotonic() + 7200
    for step in (10000,20000,35000):
        stage = ROOT / 'continuation' / str(step)
        while not (stage / 'ready.json').is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Waiting for {step}')
            time.sleep(6)
        ready = json.loads((stage / 'ready.json').read_bytes())
        assert step == ready['step']
        if (stage / 'archive.json').exists():
            prior = json.loads((stage / 'archive.json').read_bytes())
            assert prior['verified'] and prior['sha'] == ready['sha']
        else:
            copy_stage(stage,ready)


if __name__ == '__main__':
    main()
