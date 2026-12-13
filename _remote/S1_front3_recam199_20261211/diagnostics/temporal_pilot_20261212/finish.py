"""Wait for the two probes, recompose the saved soft calls and prepare selected previews."""
from pathlib import Path
from datetime import datetime, timezone
import json
import time
import sys
import tarfile
import hashlib
import subprocess
from PIL import Image

OUT=Path(__file__).resolve().parent
DEST=OUT/'review'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait_workers():
    deadline=time.monotonic()+2000
    while time.monotonic()<deadline:
        gpu=read(OUT/'gpu_state.json')
        if gpu['status']=='failed':
            raise ValueError(gpu)
        count=len(list((OUT/'soft/groups/C/03_object').glob('raw*.png')))
        if gpu['status']=='complete' and (OUT/'extension.json').is_file():
            return
        for label,done in [('temporal',gpu['status']=='complete'),('extend',(OUT/'extension.json').is_file())]:
            pid=read(OUT/(label+'_launch.json'))['pid']
            if not done and not (Path('/proc')/str(pid)).exists():
                raise RuntimeError(f'{label} exited without receipt')
        time.sleep(6)
    raise TimeoutError('waiting for pilots')


def package():
    DEST.mkdir(exist_ok=True)
    project=OUT.parents[1]
    hard=read(OUT/'hard.json')
    extra=read(OUT/'extension.json')
    soft=read(OUT/'soft.json')
    screen=read(OUT/'screen.json')
    assert len(screen)==199
    assert len(soft['outputs'])==len(soft['gpu']['calls'])==11
    assert len(hard['before'])==len(hard['after'])==len(extra['after'])==141
    manifest=[]
    for label,entries in [('hard', hard['outputs']),('extended',extra['added']),('soft_evaluation',soft['outputs'])]:
        for row in entries:
            if 'rejected' in row:
                continue
            raw=row['raw']
            assert row['outside_union']==0 and row['baseline_exact']
            full=OUT/label/f'{raw:03}'/'delete_a9.png'
            assert sha(full)==row['composite_sha256']
            name=f'{label}_{raw:03}.png'
            target=DEST/name
            with Image.open(full) as frame:
                assert frame.size==(480,320)
                frame.crop((175,158,300,256)).save(target)
            manifest.append(dict(name=name,sha256=sha(target),bytes=target.stat().st_size))
    model=read(project/'qwen/run/manifest.json')
    proof=dict(checkpoint=model['checkpoint_sha256'], at=datetime.now(timezone.utc).isoformat(),screen=screen,
               hard=hard,extension=extra,soft=soft,holdout=read(OUT/'holdout.json'),files=manifest,
               sampling=dict(seed=model['seed'],steps=model['num_inference_steps'],future_context=True,
                             fixed_appearance_sha256=sha(project/'qwen/run'/model['references']['a20'])),
               sources={p.name:sha(p) for p in OUT.glob('*.py')},training_updates=0,new_recam_calls=0)
    temp=DEST/'evidence.pending'
    temp.write_text(json.dumps(proof,ensure_ascii=False,allow_nan=False,indent=2))
    temp.replace(DEST/'evidence.json')
    print('READY',len(manifest),sha(DEST/'evidence.json'),flush=True)


def send():
    proof=read(DEST/'evidence.json')
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as result:
        result.add(DEST/'evidence.json',arcname='evidence.json')
        for item in proof['files']:
            path=DEST/item['name']
            assert sha(path)==item['sha256']
            result.add(path,arcname=path.name)


if __name__=='__main__':
    if sys.argv[1:]==['--export']:
        send()
    else:
        wait_workers()
        subprocess.run([sys.executable,'-Bu',str(OUT/'evaluate.py'),'--soft'],check=True,cwd=OUT,timeout=300)
        package()
