"""Run on the experiment instance. Stage a named public Perception segment, never download runs to desktop."""
import json,sys,subprocess as sp,shutil
from pathlib import Path
from read_scene import parse,digest
from concurrent.futures import ThreadPoolExecutor
BASE="https://huggingface.co/datasets/AnnaZhang/waymo_open_dataset_v_1_4_3/resolve/8a6fccd2b022077308c167a4d3c6f646d6e5e65b/individual_files/training/"
CLOUD=Path('/cloud/cloud-s3fs/HypoRender-065-20261219/datasets/waymo_v1_4_3/individual_files/training')
def stage(num):
    candidates=json.loads(Path("qa/candidates.json").read_text())['candidates']
    ctx=next(c['context'] for c in candidates if c['scene']==f'waymo-train-{num:03d}')
    name='segment-'+ctx+'_with_camera_labels.tfrecord'
    target=CLOUD/name
    url=BASE+name
    raw=sp.check_output(['curl','-fsSI','--retry','4','--retry-all-errors','--max-time','20',url],text=True)
    headers={x.split(':',1)[0].lower():x.split(':',1)[1].strip() for x in raw.splitlines() if ':' in x}
    sha=headers['x-linked-etag'].strip('"')
    size=int(headers['x-linked-size'])
    assert 0<size<2500000000 and len(sha)==64
    tmp=Path(ctx+'.partial')
    folder=Path(f't{num:03d}')
    folder.mkdir(exist_ok=True)
    mount=sp.check_output(['findmnt','-rn','-T','/cloud/cloud-s3fs','-o','TARGET,FSTYPE'],text=True).strip()
    assert mount=='/cloud/cloud-s3fs fuse.s3fs'
    if not target.exists() and not (tmp.exists() and tmp.stat().st_size==size):
        assert shutil.disk_usage('.').free>12e9
        sp.run(['curl','--fail','--retry','3','--retry-all-errors','--connect-timeout','15','--max-time','540','-sSL','-C','-','-o',str(tmp),url],check=True)
    src=tmp if tmp.exists() else target
    assert src.stat().st_size==size and digest(src)==sha
    parse(src,folder)
    assert json.loads((folder/'tracks.json').read_text())['context']==ctx
    (folder/'source.json').write_text(json.dumps(dict(url=url,bytes=size,sha256=sha,context=ctx,training_index=num),indent=2))
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(stage,map(int,sys.argv[1:])))
