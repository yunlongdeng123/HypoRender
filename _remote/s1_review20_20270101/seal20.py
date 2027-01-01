"""Read-only attestation for 20K. No controller is invoked."""
from pathlib import Path
import sys,os,hashlib,json,shutil
H=Path(__file__).resolve().parent
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
S=N/'scale25'
R=N/'review20'
G=H.parent/'s1_geometry_20261231'
PIN='084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
def read(f):return json.loads(f.read_bytes())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as b:
        for x in iter(lambda:b.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def save(f,x):
    b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if f.exists():assert f.read_bytes()==b
    else:
        with f.open('xb') as t:t.write(b)
def main():
    assert __debug__ and (S/'PAUSE_AFTER_STAGE').is_file()
    assert min(shutil.disk_usage(p).free for p in ['/',N,R])>10_000_000_000
    formal=read(R/'audit.json')
    assert formal['updates']==20000 and formal['through']=='20000' and formal['views']==597
    assert formal['status']=='PASS' and formal['checkpoint_check']=='sha256'
    for k in ['15000','20000']:
        a=read(S/(k+'.json'));row=formal['stages'][k]
        assert a['checkpoint_sha256']==row['checkpoint_sha256'] and a['restore']==row['restore']=='exact'
        assert a['log']==sha(N/'fit1'/k/'steps.jsonl') and a['parent']==formal['stages'][str(int(k)-5000)]['checkpoint_sha256']
    assert a['checkpoint_sha256']==PIN
    proof=read(R/'F20.json');man=read(N/'F20/manifest.json')
    dense=read(N/'F20_contributions.json')
    assert read(R/'render.exit')==0 and proof['code']==sha(G/'render_new.py')
    assert proof['manifest']==sha(N/'F20/manifest.json') and proof['dense']==sha(N/'F20_contributions.json')
    assert proof['checkpoint']==man['checkpoint']==dense['checkpoint']==PIN
    assert proof['step']==man['step']==20000 and proof['tag']==man['tag']=='F20'
    assert proof['views']==dense['views']==man['views']==len(dense['rows'])==len(man['files'])==597
    assert proof['status']==man['status']=='PASS' and not proof['smoke'] and len(proof['actors'])==16
    assert proof['updates']==dense['updates']==man['optimizer_updates']==0
    assert man['training_split']=='all_597' and man['physical'] and not man['legacy_front']
    assert set(man['files'])==set(read(N/'F10/manifest.json')['files'])
    for k,v in man['files'].items():
        assert Path(k).name==k and sha(N/'F20'/k)==v['native']
    hw=read(S/'plan.json')['hardware']
    assert hw['decision']==sha(N/'probe_v3/decision.json')
    assert hw['parent']==formal['stages']['10000']['checkpoint_sha256']
    pilot=read(S/'pilot_pass.json')
    assert pilot['hardware']==hw and pilot['status']=='PASS' and pilot['cuda_seconds']>=600
    post=N/'fit1/25000'
    log=[json.loads(l) for l in (post/'steps.jsonl').read_bytes().splitlines()]
    assert [r['step'] for r in log]==list(range(20001,20001+len(log)))
    rolling=read(post/'last_checkpoint.json')
    assert rolling['step']==21000 and Path(rolling['path']).is_file()
    assert rolling['sha256']==read(Path(rolling['path']+'.json'))['sha256']=='9874b6e151e841806525e018fac0e23c7a62c1affc26c33edd5119fe9a8574ff'
    pause=dict(action='hold_for_20k_review',used_for_scoring=20000,last_logged=log[-1]['step'],
              excluded_updates=len(log),excluded_cuda_seconds=log[-1]['training_cuda_event_seconds'],
              log_sha=sha(post/'steps.jsonl'),rolling=rolling,pause_sha=sha(S/'PAUSE_AFTER_STAGE'))
    result=dict(status='GPU_COMPLETE',step=20000,checkpoint=PIN,manifest=proof['manifest'],proof=sha(R/'F20.json'),
        hardware=hw,render_boot=(R/'render_boot').read_text().strip(),formal=formal,pilot=pilot,
        extension_cuda_seconds=sum(formal['stages'][k]['cuda_seconds'] for k in ['15000','20000']),
        extension_steps=10000,updates_during_render=0,pause=pause)
    save(R/'done.json',result)
    print('Verified F20',sha(R/'done.json'),pause)
if __name__=='__main__':main()
