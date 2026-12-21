"""Publish immutable full trajectories and assessment on remote Youyun storage."""
from concurrent.futures import ThreadPoolExecutor
import json,sys,time,subprocess,shutil
from pathlib import Path
from matched692 import HERE, sha, write

CLOUD=Path('/cloud/cloud-s3fs/HypoRender-065-20261219/_wsjob/scene692_rebuild/repair692')


def mount():
    assert subprocess.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs'


def copy_one(pair):
    local,dest=pair
    size=local.stat().st_size
    expected=sha(local)
    for i in range(3):
        try:
            mount()
            target=dest
            if dest.exists() and (dest.stat().st_size!=size or sha(dest)!=expected):
                target=dest.with_name(f'{dest.stem}-{time.time_ns()}{dest.suffix}')
            if not target.exists():
                with local.open('rb') as src,target.open('xb') as dst:
                    shutil.copyfileobj(src,dst,4<<20)
            assert target.stat().st_size==size and sha(target)==expected
            return dict(name=str(local.relative_to(HERE)),path=str(target),bytes=size,sha256=expected)
        except (OSError,AssertionError):
            if i==2:raise
            time.sleep(3)


def archive(arm):
    mount()
    accepted=HERE/'acceptance.json'
    if arm in ['native','qwen','recam']:
        manifest=HERE/arm/'manifest.json'
        files=[manifest]
        rows=json.loads(manifest.read_bytes())['rows']
        assert len(rows)==594 and {(r['camera'],r['raw']) for r in rows}=={(i,n) for n in range(198) for i in range(3)}
        for r in rows:
            path=HERE/arm/str(r['camera'])/f"{r['raw']:03d}.png"
            assert str(path)==r['path'] and sha(path)==r['sha256']
            files.append(path)
        if arm=='recam':files.extend([HERE/'recam/overlap.json',HERE/'recam_state/smoke.json'])
        if arm=='qwen':files.append(HERE/'qwen_smoke.json')
    elif arm=='decision':
        manifest=accepted
        files=[manifest,HERE/'plan692.json',HERE/'metrics.json',HERE/'geometry692.json']
        for group in ('native','qwen','recam'):
            assert json.loads(manifest.read_bytes())[group+'_manifest_sha256']==sha(HERE/group/'manifest.json')
        if json.loads(manifest.read_bytes())['passed']:
            result=HERE/'drive/summary.json'
            checks=json.loads(result.read_bytes())
            assert checks['verified'] and checks['formal_inputs']==234
            logs=[r for k,r in checks['files'].items() if k.startswith('formal_')]
            assert len(logs)==6
            files.extend([result,HERE/'drive/passed.json'])
            for record in logs:
                path=Path(record['path'])
                assert path.resolve().is_relative_to((HERE/'drive/runs').resolve()) and path.suffix=='.json'
                assert sha(path)==record['sha']
                files.append(path)
    else:
        raise ValueError(arm)
    root=CLOUD/arm/sha(manifest)
    pairs=[(f,root/f.relative_to(HERE)) for f in files]
    for d in {x.parent for _,x in pairs}:
        d.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(5) as pool:
        checked=list(pool.map(copy_one,pairs))
    out=HERE/'archive'
    report=dict(verified=True,arm=arm,manifest_sha256=sha(manifest),files=checked)
    write(out/(arm+'_index.json'),report)
    record=copy_one((out/(arm+'_index.json'),root/'index.json'))
    summary=dict(arm=arm,verified=True,index=record['path'],index_sha256=record['sha256'],
                 files=len(checked),bytes=sum(r['bytes'] for r in checked),manifest_sha256=sha(manifest))
    write(out/(arm+'.json'),summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    archive(sys.argv[1])
