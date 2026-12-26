"""Preserve the two compact plans on cloud storage after SSD writes, plus provenance. Never archive local raw media in git."""
import subprocess,hashlib,json,shutil
from pathlib import Path
K=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
F=W/K.name
mount=Path('/cloud/cloud-s3fs')
assert mount.is_mount() and subprocess.check_output(['findmnt','-n','-o','FSTYPE',mount],text=True).strip()=='fuse.s3fs'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def r(name):return json.loads((K/'records'/(name+'.json')).read_bytes())
assert all(sha(K/p)==h for p,h in r('frozen')['code'].items())
assert sha(F/'plan.npz')==r('fit')['plan']==r('gpu')['adapter']['plan_sha256']
assert sha(F/'stable/plan.npz')==r('preserve')['plan']==r('subset_check')['plan']
assert all(sha(F/'probe'/(k+'.npz'))==v['sha'] for k,v in r('probe')['views'].items())
assert r('gpu')['gate']['pass']==False and (F/'gpu.exit').read_text().strip()=='0'
assert not (F/'clip_split').exists()
assert r('adapter')['targets']==sha(K/'records/targets.json')
assert all(sha(F/'median_targets'/k)==v['sha'] for k,v in r('targets')['rows'].items())
assert sha(K/'records/frozen.json')==r('gpu')['seal']
assert all(sha(F/'figures'/v['file'])==v['sha256'] for v in r('figures'))
assert r('triage')['car']['joint']==954 and r('triage')['car']['n']==969
oom=F/'oom01'
assert (oom/'attempt.exit').read_text().strip()=='137'
files=[]
for src in (F/'plan.npz',F/'stable/plan.npz'):
    dst=mount/'HypoRender-065-20261219/_wsjob'/K.name/sha(src)/src.name
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():shutil.copyfile(src,dst)
    assert dst.stat().st_size==src.stat().st_size and sha(dst)==sha(src)
    files.append(dict(ssd=str(src),cloud=str(dst),bytes=src.stat().st_size,sha256=sha(src)))
result=dict(files=files,source=sha(Path(__file__)),control=r('frozen')['base'],
    target_files=160,probe_views=17,clip_views=0,training_updates=0,
    failed_load=dict(exit=137,events=(oom/'memory.events').read_text(),limit=int((oom/'memory.max').read_text()),log=sha(oom/'attempt.log')))
(K/'records/archive.json').write_text(json.dumps(result,indent=1)+'\n')
print(result)
