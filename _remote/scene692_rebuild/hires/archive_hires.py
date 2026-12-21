"""Write immutable 692 experiment results and recoverable checkpoints to Youyun storage."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
CLOUD = Path('/cloud/cloud-s3fs/HypoRender-065-20261219/_wsjob/scene692_rebuild/hires')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4194304),b''):
            result.update(part)
    return result.hexdigest()


def archive(group):
    source = OUT/group
    ready=read(source/'ready.json')
    key=read(OUT/'plan.json')['binding']
    assert ready['binding']==key and ready['group']==group
    dest=CLOUD/key[:16]/(group+'-'+ready['sha'][:12])
    if subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()!='fuse.s3fs':
        raise RuntimeError('Missing cloud volume')
    dest.mkdir(exist_ok=True,parents=True)

    def publish(path, sha):
        assert digest(path)==sha
        target=dest/path.name
        if not target.exists():
            with path.open('rb') as src,target.open('xb') as dst:
                shutil.copyfileobj(src,dst,4194304)
        assert target.stat().st_size==path.stat().st_size and digest(target)==sha
        return dict(name=path.name,bytes=path.stat().st_size,sha256=sha)

    expected={source/k:sha for k,sha in ready['files'].items()}
    for p in (source/'ready.json',OUT/'plan.json',OUT/'passed.json'):
        expected[p]=digest(p)
    with ThreadPoolExecutor(max_workers=3) as pool:
        files=list(pool.map(lambda pair:publish(*pair),sorted(expected.items())))
    report=dict(group=group,binding=key,sha=ready['sha'],cloud=str(dest),verified=True,
                count=len(files),bytes=sum(f['bytes'] for f in files),files=files)
    tmp=source/'upload.json'
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    publish(tmp,digest(tmp))
    tmp.replace(source/'archive.json')
    print(group,len(files),report['bytes'],flush=True)


def main():
    groups=['base','high','dense','low']
    for group in groups:
        while not (OUT/group/'ready.json').exists():
            state=read(OUT/'running.json')
            if state['phase']=='failed':
                raise RuntimeError(state)
            if state['phase']=='waiting' and time.time()-state['timestamp']>43200:
                raise TimeoutError('GPU slot timeout')
            time.sleep(12)
        archive(group)


if __name__=='__main__':
    main()
