"""Reproduce the isolated ST-P3 installation on Youyun. No model forward or GPU use."""
from pathlib import Path, PurePosixPath
from importlib import metadata
import argparse
import hashlib
import json
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import zipfile

from adapter import ROOT, VENDOR, CKPT, SHA, sha

URL = 'https://drive.usercontent.google.com/download?id=1fPAzrgohTVeFfyXSUh5wUHB_US8v9HFa&export=download&confirm=t'
ARCHIVES = [
    ('OpenDriveLab/ST-P3', '69aabefd2610951d9e34238142776ed2228673be',
     'upstream', '4f61cb7b1cd3b5db91273750e3cb44c6ec8e440382cc1a987ae208580dc0c9f0', 'ST-P3'),
    ('lllcccfff/policy-launcher', 'fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95',
     'launcher', '9e5f35c76b9d825fd93626e25f29845b776de2930dc327ed4118287f85f62fbc', 'policy_launcher'),
]
RUNTIME = Path('/root/autodl-tmp/_wsjob/simagent_20261218/runtime')
LIBS = [Path('/root/autodl-tmp/envs/hyporender-cpu/lib/python3.10/site-packages'),
        RUNTIME / 'venv/lib/python3.10/site-packages', RUNTIME / 'shared']
ENV = ROOT / 'venv'
PY = ENV / 'bin/python'


def need(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def mounted():
    fs = sp.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'], text=True)
    need(fs.strip() == 'fuse.s3fs', 'check cloud mount before accessing the checkpoint')


def fetch(dest, url, expected, install):
    if not dest.exists():
        need(install, 'missing ' + str(dest))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p = Path(tmp)/'download'
            sp.run(['curl','-fLsS','--retry','3','--max-time','480','-o',str(p),url], check=True)
            need(sha(p)==expected, 'upstream digest changed for ' + dest.name)
            if dest == CKPT:
                mounted()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with p.open('rb') as src, dest.open('xb') as out:
                shutil.copyfileobj(src,out,1024*1024)
    need(sha(dest)==expected, 'digest mismatch for ' + str(dest))


def sources(install):
    records = []
    for repo, rev, filename, digest, folder in ARCHIVES:
        path = ROOT / (filename+'.tar.gz')
        url = 'https://codeload.github.com/'+repo+'/tar.gz/'+rev
        fetch(path,url,digest,install)
        dest = VENDOR / folder
        count = 0
        with tarfile.open(path,'r:gz') as f:
            for m in f:
                if m.isdir():
                    continue
                name = PurePosixPath(m.name)
                need(m.isfile() and '..' not in name.parts and not name.is_absolute(), m.name)
                file = dest.joinpath(*name.parts[1:])
                need(dest.resolve() in file.resolve().parents and not file.is_symlink(), m.name)
                raw = f.extractfile(m).read()
                if install and not file.exists():
                    file.parent.mkdir(exist_ok=True, parents=True)
                    with file.open('xb') as out:
                        out.write(raw)
                need(file.read_bytes()==raw, 'changed source ' + m.name)
                count += 1
        records.append(dict(repo=repo,rev=rev,url=url,archive_sha256=digest,matched_files=count))
    return records


def dependencies(install):
    for p in LIBS:
        need(p.is_dir(), 'missing shared runtime dependency: '+str(p))
    pth = ENV / 'lib/python3.10/site-packages/shared_torch.pth'
    shared = ''.join(str(p)+'\n' for p in LIBS)
    if install:
        if not PY.exists():
            sp.run(['/root/miniconda3/bin/python','-m','venv', str(ENV)], check=True)
        if not pth.exists():
            pth.write_text(shared)
        sp.run([str(PY),'-m','pip','install','-i','https://pypi.tuna.tsinghua.edu.cn/simple',
                '--no-cache-dir','--no-deps','--no-build-isolation','--disable-pip-version-check',
                '-r',str(ROOT/'extra.txt')], check=True)
    need(pth.read_text()==shared,'shared dependency path changed')
    expected = dict(line.split('==') for line in (ROOT/'extra.txt').read_text().splitlines())
    expected.update(torch='2.7.1',torchvision='0.22.1',numpy='1.26.4',scipy='1.15.3',
                    pillow='11.3.0', **{'opencv-python-headless':'4.10.0.84'})
    script = ('from importlib.metadata import version;import sys,json;'
              'print(json.dumps({p:version(p) for p in sys.argv[1:]}))')
    versions = json.loads(sp.check_output([str(PY),'-c',script,*expected]))
    for p,v in expected.items():
        need(versions[p].split('+')[0]==v, f'{p} {versions[p]} != {v}')
    return versions


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--install', action='store_true')
    args=parser.parse_args()
    mounted()
    repos=sources(args.install)
    fetch(CKPT,URL,SHA,args.install)
    with zipfile.ZipFile(CKPT) as z:
        need(z.testzip() is None,'checkpoint archive damaged')
    link=VENDOR/'ST-P3/ckpts/stp3_nuscenes.ckpt'
    if args.install and not link.exists():
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(CKPT)
    need(link.resolve()==CKPT, 'check cloud link')
    versions=dependencies(args.install)
    need((ROOT/'python.txt').read_text().strip()==str(PY), 'unexpected interpreter path')
    print(json.dumps(dict(sources=repos, python=str(PY), versions=versions,
        checkpoint=dict(source=URL,path=str(CKPT),bytes=CKPT.stat().st_size,sha256=SHA,crc=True),
        adapter_sha256=sha(ROOT/'adapter.py')), indent=2))
