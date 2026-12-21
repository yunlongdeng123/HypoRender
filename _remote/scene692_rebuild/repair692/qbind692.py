"""Immutable model identity and RGB inputs for scene 692."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k]='1'
os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
ROOT=Path(__file__).resolve().parent
NATIVE=ROOT/'native'
OUT=ROOT/'qwen'
STATE=ROOT/'qwen_state'
M=Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo')
W=Path('/root/autodl-tmp/_wsjob')
RT=W/'S1_qwen_probe_20261201'
REC=W/'NovelView_video_priors_20261209'
PIP=RT/'runtime/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py'
sys.path[:0]=[str(RT/'compat'),str(RT/'runtime')]
SIZE=(960,640)
RES=784
SEED=42
ASSETS=ROOT/'qwen_assets692.json'
ASSETS_SHA='933f4df9fbc17fc1a1cef1bdacbd43f7087e52bd9740c1cc3b51c0f6146c3bab'
PIPE_SHA='e75e4ce38d38e194edaac818bba99b2115b4bb2bfdbd15ce03a2813b0fe8856c'
CHECKPOINT='77235fc9a48599c3686f8d3eb419332bf300a66df710a458d2080b4c21b3ca63'
SIGMAS=[1.,.978453,.95418,.926626,.89508,.845148,.704534,.414568]
VERSIONS=['2.9.1+cu128','0.43.0','5.17.0','1.13.0']
PAIRS=[(c,n) for n in range(198) for c in range(3)]
PROMPT=('Restore photographic clarity in this driving image. Reduce reconstruction blur, speckle, '
        'ghosting and broken textures. Keep the exact camera, perspective, framing, illumination, '
        'road, lane and crosswalk markings, signals, signs, shadows and occlusions. Preserve every '
        'person and vehicle exactly, including pose, clothing, shoes, carried items, color, silhouette, '
        'visibility, position and size. Do not add, remove, relocate, duplicate or complete cropped '
        'objects. Return a fully opaque photograph.')


def require(cond, msg):
    if not cond:
        raise ValueError(str(msg))


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def key(x):
    return digest(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path,x,*,mutable=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not mutable and path.exists():
        require(read(path)==x,'Changed record: '+str(path))
        return
    tmp=path.with_suffix('.partial.'+str(time.time_ns()))
    with tmp.open('xb') as f:
        f.write((json.dumps(x,indent=2,allow_nan=False)+'\n').encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def artifacts(full=False):
    require(subprocess.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs',
            'Missing cloud mount')
    require(sha(ASSETS)==ASSETS_SHA and sha(PIP)==PIPE_SHA,'Model or runtime manifest')
    catalog=read(ASSETS)
    require(sha(M/'download_receipt_20261215.json')==catalog['download_receipt_sha256'],'Model revision')
    require(len(catalog['hashes'])==17 and read(M/'model_index.json')['sample_sigmas']==SIGMAS,'Schedule')
    record=STATE/'asset_check.json'
    old=read(record) if record.exists() else {}
    previous=old.get('files',{}) if old.get('manifest')==ASSETS_SHA else {}
    verified={}
    for name,ref in catalog['hashes'].items():
        path=M/name
        st=path.stat()
        require(st.st_size==ref['bytes'],name)
        meta=dict(path=str(path.resolve()),mtime_ns=st.st_mtime_ns,**ref)
        if full or ref['bytes']<20_000_000 or previous.get(name)!=meta:
            require(sha(path)==ref['sha256'],'Model digest: '+name)
            require(st.st_mtime_ns==path.stat().st_mtime_ns,'Asset changed: '+name)
            print('QWEN_ASSET_OK',name,flush=True)
        verified[name]=meta
    result=dict(manifest=ASSETS_SHA,revision=catalog['revision'],files=verified)
    if result!=old:
        save(record,result,mutable=True)
    return result


def rgb(row):
    from PIL import Image
    path=Path(row['path'])
    require(path==NATIVE/str(row['camera'])/('%03d.png'%row['raw']) and sha(path)==row['sha256'],path)
    with Image.open(path) as im:
        require(im.mode=='RGB' and im.size==SIZE and digest(im.tobytes())==row['rgb_sha256'],path)
        return im.copy()


def inputs():
    manifest=NATIVE/'manifest.json'
    rows=read(manifest)['rows']
    book={(r['camera'],r['raw']):{k:r[k] for k in ('camera','raw','path','sha256','rgb_sha256')} for r in rows}
    require(len(rows)==len(PAIRS) and set(book)==set(PAIRS),'Missing or duplicate cameras')
    return sha(manifest),[book[k] for k in PAIRS]


if __name__=='__main__':
    artifacts(full=True)
