"""新报告与主页面补丁双端发布；复用远端相同内容，仅上传缺失文件。"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from common import WS,LOCAL,PAGE,REMOTE,ssh,write

WORK=WS/'_remote/S1_fixed_reference_108_complete_20261205/publication'
EXCLUDED={'transfers','video_frames','pilot_runs','__pycache__'}
SIDE_CARS={'delivery_complete.json','WORKING_STATE.json','local_execution.json','observer_state.json','observer.stdout.log','observer.stderr.log','observer.pid','finalize.stdout.log','finalize.stderr.log','finalize.pid','git_launch_receipt.json'}


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def archive(manifest,root,target):
    with zipfile.ZipFile(target,'w',zipfile.ZIP_STORED) as z:
        for row in manifest['files']:
            p=root/row['path'];info=zipfile.ZipInfo(row['path'],(2026,12,5,0,0,0))
            info.create_system=3;info.external_attr=0o100644<<16;info.file_size=row['bytes']
            with p.open('rb') as src,z.open(info,'w') as dst:shutil.copyfileobj(src,dst,8*1024*1024)


def prepare():
    import re
    paths=[]
    for base in [LOCAL,WS/'deliverables/research/S1_fixed_reference_baseline_20261205']:
        for p in base.rglob('*'):
            if p.is_file() and not EXCLUDED.intersection(p.relative_to(base).parts) and p.suffix not in ('.zip','.tmp','.lock','.pyc','.pid') and p.name not in SIDE_CARS and not p.name.endswith('.log') and p.name not in {'prefetch_state.json','live_progress.json'}:paths.append(p)
    paths.append(PAGE/'index.html')
    html=(PAGE/'index.html').read_text(encoding='utf-8')
    for name in re.findall(r'<script src="([^"]+)"',html):
        p=PAGE/name
        assert p.is_file() and p.resolve().is_relative_to(PAGE.resolve())
        paths.append(p)
    rows=[{'path':p.relative_to(WS).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(set(paths))]
    identity=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    manifest={'id':identity,'files':rows,'scope':'complete target108 report assets and all131 fixed-C pool frames; main evaluation patch uses existing historical workspace assets',
        'separate_raw_replay_archive':'evidence/fixed108_evidence.zip','self_receipt_sidecar':'delivery_complete.json',
        'human_verdict':None,'power_policy':'OFF_AFTER_VERIFIED_DELIVERY'}
    WORK.mkdir(parents=True,exist_ok=True);write(WORK/'manifest.json',manifest)
    print('prepared',len(rows),sum(x['bytes'] for x in rows),identity)


def publish():
    manifest=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    subprocess.run(['scp',str(WORK/'manifest.json'),'wm-vgpu-1011:'+REMOTE+'/review_manifest.json'],check=True)
    script=f'''
from pathlib import Path
import json,hashlib,time
r=Path({REMOTE!r});m=json.loads((r/'review_manifest.json').read_text());sizes={{x['bytes'] for x in m['files']}};wanted={{x['sha256'] for x in m['files']}}
roots=[r/'run',r/'smoke',r/'smoke_replay',r/'code',r/'metrics',r/'texture_metrics',r/'smoke_metrics']
for name in ['S1_history_dual57_20261205','S1_fixed_reference_108_20261204']:
 for folder in ['run','publication_verified_783071d5b980']:
  roots.append(r.parent/name/folder)
cache={{}};matches={{}}
for root in roots:
 for p in root.rglob('*'):
  if not p.is_file():continue
  st=p.stat()
  if st.st_size not in sizes:continue
  key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
  if key not in cache:cache[key]=hashlib.sha256(p.read_bytes()).hexdigest()
  h=cache[key]
  if h in wanted and h not in matches:matches[h]=str(p)
missing=[x['path'] for x in m['files'] if x['sha256'] not in matches]
state={{'matches':matches,'missing':missing,'id':m['id']}};(r/'review_source_map.json').write_text(json.dumps(state))
print(json.dumps({{'missing':missing,'matched_files':len(m['files'])-len(missing),'total_files':len(m['files'])}}))
'''
    found=json.loads(ssh(script));missing=set(found['missing']);delta=WORK/'delta.zip'
    with zipfile.ZipFile(delta,'w',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(missing):z.write(WS/name,name)
    subprocess.run(['scp',str(delta),'wm-vgpu-1011:'+REMOTE+'/review_delta.zip'],check=True)
    code=f'''
from pathlib import Path
import hashlib,json,os,shutil,zipfile
r=Path({REMOTE!r});m=json.loads((r/'review_manifest.json').read_text());source=json.loads((r/'review_source_map.json').read_text())
dest=r/('publication_verified_'+m['id'][:12]);dest.mkdir(exist_ok=True)
with zipfile.ZipFile(r/'review_delta.zip') as z:
 assert set(z.namelist())==set(source['missing'])
 for row in m['files']:
  p=dest/row['path'];assert p.resolve().is_relative_to(dest.resolve());p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():
   if row['path'] in source['missing']:p.write_bytes(z.read(row['path']))
   else:os.link(source['matches'][row['sha256']],p)
  assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
target=dest/'publication_payload.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_STORED) as z:
 for row in m['files']:
  p=dest/row['path'];info=zipfile.ZipInfo(row['path'],(2026,12,5,0,0,0));info.create_system=3;info.external_attr=0o100644<<16;info.file_size=row['bytes']
  with p.open('rb') as src,z.open(info,'w') as out:shutil.copyfileobj(src,out,8*1024*1024)
h=hashlib.sha256()
with target.open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
result={{'verified_files':len(m['files']),'remote_root':str(dest),'archive':str(target),'archive_bytes':target.stat().st_size,'archive_sha256':h.hexdigest(),'manifest_id':m['id'],'uploaded_delta_bytes':(r/'review_delta.zip').stat().st_size}}
(dest/'publication_receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''
    result=json.loads(ssh(code));local_archive=WORK/'publication_payload.zip';archive(manifest,WS,local_archive)
    assert digest(local_archive)==result['archive_sha256']
    assert local_archive.stat().st_size==result['archive_bytes']
    write(WORK/'receipt.json',dict(**result,local_archive=str(local_archive),local_verified_files=len(manifest['files']),both_archives_identical=True))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='publish':publish()
