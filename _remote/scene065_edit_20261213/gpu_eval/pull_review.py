"""Receiver for selected PNG/MP4 assets, inspection receipts and local browser data."""
from pathlib import Path
import json,hashlib,sys,subprocess,re,os
RUN='scene065_02'
ROOT=Path(__file__).resolve().parent
ART=Path('D:/worldsim_artifacts/scene065_edit_20261213/gpu_02')
PAGE=ROOT.parents[2]/'deliverables/research/scene065_edit_20261213/gpu'
REMOTE='/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric'
MEDIA=f'gpu_eval/results/{RUN}/media'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):
    return json.loads(f.read_bytes())
def store(p,raw):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file() and p.read_bytes()==raw:return
    t=p.with_suffix(p.suffix+'.part')
    t.write_bytes(raw)
    t.replace(p)
def write(f,obj):
    store(f,(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n').encode())
def fetch(relatives):
    assert 0<len(relatives)<=550
    source="""
from pathlib import Path
import re,hashlib,sys
root=Path(%r).resolve()
for f in %r:
    p=(root/f).resolve(strict=True)
    assert root in p.parents and re.fullmatch('[a-zA-Z0-9_./-]+', f)
    limit={'.json':2200000,'.png':1800000,'.jpg':1100000,'.mp4':40000000}[p.suffix]
    assert 0<p.stat().st_size<=limit
    b=p.read_bytes()
    sys.stdout.buffer.write((str(len(b))+' '+hashlib.sha256(b).hexdigest()+'\\n').encode()+b)
"""%(REMOTE,relatives)
    with subprocess.Popen(['ssh','-T','-oBatchMode=yes','-oConnectTimeout=15','-oServerAliveInterval=15',
                           'wm-vgpu-1011','/usr/bin/python3 -Bu -'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as pr:
        pr.stdin.write(source.encode());pr.stdin.close()
        for name in relatives:
            header=pr.stdout.readline().split()
            if len(header)!=2:raise ValueError('No remote digest '+name)
            n,h=header
            assert 0<int(n)<=40000000
            raw=pr.stdout.read(int(n))
            assert len(raw)==int(n) and hashlib.sha256(raw).hexdigest()==h.decode(),name
            yield name,raw
        assert pr.wait(timeout=60)==0
def export(remote,folder,manifest='manifest.json'):
    payload=dict(fetch([remote+'/'+manifest]))[remote+'/'+manifest]
    doc=json.loads(payload)
    missing={}
    seen={}
    for item in doc['files']:
        f=item['path']
        assert re.fullmatch('[a-zA-Z0-9_/-]+\\.(png|jpg|mp4)',f) and not Path(f).is_absolute()
        assert item['bytes']<=40000000 and f not in seen
        seen[f]=item['sha256']
        target=folder/f
        if target.exists() and sha(target)==seen[f]:continue
        missing[remote+'/'+f]=f
    for origin,blob in fetch(list(missing)) if missing else []:
        name=missing[origin]
        assert hashlib.sha256(blob).hexdigest()==seen[name]
        store(folder/name,blob)
    assert all(sha(folder/n)==h for n,h in seen.items())
    store(folder/manifest,payload)
    print(remote,len(seen),'verified',len(missing),'new',flush=True)
    return doc

def main():
    doc=export(MEDIA,ART/'media')
    info='gpu_eval/results/'+RUN
    run='gpu_runs/'+RUN
    proof=['release.json',info+'/summary.json',info+'/picks.json',info+'/probe/summary.json',
           run+'/binding.json',run+'/stages/probe/accepted.json',run+'/stages/probe_replay/accepted.json']
    if doc.get('smoke_gate_sha256'):proof.append(run+'/smoke_gate.json')
    if doc['recam_windows']==6:proof.append(run+'/complete.json')
    for k,b in fetch(proof):store(ART/'checks'/k,b)
    checks=ART/'checks'
    audit=read(checks/info/'summary.json')
    assert audit['checkpoint']==doc['checkpoint'] and audit['run']==RUN
    assert doc['binding_sha256']==sha(checks/run/'binding.json')
    for k in audit['stages']:
        if k=='probe':continue
        f=info+'/'+k+'/summary.json'
        for p,b in fetch([f]):store(checks/p,b)
        assert sha(checks/f)==audit['stages'][k]['summary_sha256']
    if doc.get('smoke_gate_sha256'):assert sha(checks/run/'smoke_gate.json')==doc['smoke_gate_sha256']
    for path in [checks/'release.json',checks/info/'summary.json',checks/info/'probe/summary.json',checks/run/'smoke_gate.json',checks/run/'complete.json']:
        if path.is_file():
            name='probe_summary.json' if path.parent.name=='probe' else path.name
            store(PAGE/'checks'/name,path.read_bytes())
    store(PAGE/'checks'/ 'manifest.json', (ART/'media/manifest.json').read_bytes())
    print('accepted windows',doc['recam_windows'],flush=True)
if __name__=='__main__':main()
