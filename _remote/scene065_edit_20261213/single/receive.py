"""Receive only selected review clips, single small proofs and the local dashboard."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpu_eval'))
from pull_review import read,ART,PAGE,export,store,sha,fetch
import subprocess

def attach(page, target):
    target = target.resolve(strict=True)
    assert target.is_relative_to((ART.parent/'single').resolve()) and target.drive.lower() == 'd:'
    if not page.exists():
        page.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                        '$ErrorActionPreference="Stop";New-Item -ItemType Junction -Path $env:SCENE_LINK '
                        '-Target $env:SCENE_MEDIA | Out-Null'], check=True, capture_output=True,
                       env={**__import__('os').environ, 'SCENE_LINK':str(page), 'SCENE_MEDIA':str(target)})
    assert page.resolve(strict=True) == target

def main():
    root=ART.parent/'single'
    page=PAGE/'single'
    doc=export('single/r2/review',root/'media')
    assert doc['checkpoint']==read(PAGE/'checks/manifest.json')['checkpoint']
    attach(page/'media',root/'media')
    for v in doc['files']:
        p=page/'media'/v['path']
        assert p.resolve().is_relative_to((root/'media').resolve()) and p.stat().st_size==v['bytes'] and sha(p)==v['sha256']
    store(page/'checks/manifest.json',(root/'media/manifest.json').read_bytes())
    store(page/'data.js',('window.sceneSingle='+json.dumps(doc,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n').encode())
    print({name:{k:list(s) for k,s in row['videos'].items()} for name,row in doc['cases'].items()})

if __name__=='__main__':main()
