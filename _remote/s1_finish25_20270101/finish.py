"""Independent, single-run continuation. Original 20K review and its pause stay frozen."""
from pathlib import Path
import os,sys,json,hashlib,math,time,fcntl,shutil,tempfile,subprocess
H=Path(__file__).resolve().parent
M=H.parent/'s1_scale_20261231'
sys.path.insert(0,str(M))
import scale as c
from scale import G,N,sha,read,ck,store,require
import check_steps as audit
import worker
assert __debug__ and c.H==M and worker.control is c
D=N/'finish25'
S=N/'scale25'
R=N/'review20'
F=N/'fit1'
O=F/'25000'
PARENT=O/'rolling/step_021000.pt'
H21='9874b6e151e841806525e018fac0e23c7a62c1affc26c33edd5119fe9a8574ff'
H20='084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
AUTH={S/'PAUSE_AFTER_STAGE':'6c89e6481b3c28f51fe9d4ee220ed84c0ccbbbaae53f5e607c95e8747a7f7c2e',
      R/'done.json':'678b609261515d1ef3fb0be45df74029b64cda80c6bc7846b0aa35cd7b037b80',
      M/'worker.py':'db5d765521f70731e158391ac7526d68b67f45200fd856f4d10122a0e7378dc8',
      M/'scale.py':'3896772eba70b293ec5ccae5a56707f652e2462a903e424a2300c3dfef748bf3'}
def plan(key):
    stop={'next':21460,'formal':25000}[key]
    return 21000,stop,D/key,ck(D/'parent',21000)
# The old queue never runs. Its original holds and the 20K decision are additional
# input pins. The new queue has its own opt-out and two strictly bounded requests.
c.S=worker.S=D
c.plan=worker.plan=plan
c.PINS.update(AUTH)
def space():
    print('SPACE',c.dump(c.space()),flush=True)
    return min(shutil.disk_usage(x).free for x in ('/',D,H))
def prefix():
    assert space()>20400000000 and D.resolve()==D
    c.frozen()
    q=read(R/'done.json')
    prior=audit.check(F,'20000',kind='fit',verify_sha=False)
    for field in ('updates','stages','sample_sha256','views','cuda_seconds'):
        assert prior[field]==q['formal'][field],field
    assert prior['updates']==20000 and prior['views']==597 and q['checkpoint']==H20
    assert audit.checkpoint(ck(F/'20000',20000),20000,'SH',True,True)['sha256']==H20
    pause=q['pause'];b=read(O/'bound.json');rest=read(O/'restore.json')
    assert b['pins']==c.BOUND and b['first']==20000 and not b['shared'] and b['stop']==25000
    assert b['argv'][-2:]==['--resume',str(ck(F/'20000',20000))]
    assert rest['parent']==H20 and rest['exact'] and not rest['exclusions']
    assert audit.checkpoint(O/'restore_probe_complete.pt',20000,'SH',True,True)['sha256']==rest['probe']
    assert pause['rolling']==read(O/'last_checkpoint.json')==dict(path=str(PARENT),step=21000,sha256=H21)
    rolling=audit.checkpoint(PARENT,21000,'SH',True,True)
    assert rolling['sha256']==H21 and rolling['origin']==read(ck(F/'20000',20000).with_suffix('.pt.json'))['origin']
    assert sha(O/'steps.jsonl')==pause['log_sha']
    rows=(O/'steps.jsonl').read_bytes().splitlines(keepends=True)
    assert len(rows)==1710 and json.loads(rows[-1])['step']==21710
    with tempfile.TemporaryDirectory(dir=D) as t:
        root=Path(t)
        (root/'steps.jsonl').write_bytes(b''.join(rows[:1000]))
        tail=audit.scan(root,20000,21000,False,audit.schedule(25000),json.loads(rows[999]),{},hashlib.sha256())
    tail.update(parent=H20,checkpoint_sha256=H21,restore='exact',log=sha(O/'steps.jsonl'))
    src=plan('next')[-1];src.parent.mkdir(exist_ok=True)
    for a,b in [(PARENT,src),(PARENT.with_suffix('.pt.json'),src.with_suffix('.pt.json'))]:
        if not b.exists():os.link(a,b)
        assert a.samefile(b) and not b.is_symlink()
    # Match the original parent binding without altering the rolling directory.
    store(src.parent/'bound.json',read(O/'bound.json'))
    result=dict(through=21000,checked20=sha(R/'done.json'),segment=tail,
                excluded_updates=len(rows)-1000,excluded_cuda_seconds=pause['excluded_cuda_seconds']-tail['cuda_seconds'],
                decision=c.checked_decision(),bindings=c.BOUND)
    store(D/'prefix.json',result)
    print('PREFIX_PASS',c.dump(result),flush=True)
def check():
    with (N/'sequence.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prefix()
        for script in ('child597.py','render_new.py'):
            subprocess.run([c.T,'-IBu',str(G/script),'--check'],check=True)
        assert not (N/'F25').exists()
        print('PASS_CHECK',space(),flush=True)

def hw():
    return dict(c.hardware(),launcher=sha(Path(__file__)),prefix=sha(D/'prefix.json'),parent21=H21)
def admission(key):
    c.no_hold()
    assert key in ('next','formal','preview')
    assert read(D/'device.json')==hw() and read(D/'controller.json')['pid']==os.getppid()
    assert sha(S/'PAUSE_AFTER_STAGE')==AUTH[S/'PAUSE_AFTER_STAGE']
    if key=='preview':return read(D/'next.json')['checkpoint_sha256']
    if key=='formal':
        assert read(D/'smoke.json')==gate()
    assert plan(key)[3].samefile(PARENT)
    return H21
c.admission=admission
def compare(left,right,n):
    errors=[]
    for j,(x,y) in enumerate(zip(left[:n],right[:n])):
        assert x['step']==y['step']==21001+j
        assert all(x[k]==y[k] for k in ('raw','camera_name','time_shift','pose_timestamp'))
        errors.append(abs(x['loss']-y['loss']))
    assert len(errors)==n and all(math.isfinite(e) for e in errors)
    return dict(identical_draws=n,first_abs=errors[0],max_first11=max(errors[:11]),max_abs=max(errors),mean_abs=sum(errors)/n)
def logs(p):return [json.loads(t) for t in (p/'steps.jsonl').read_bytes().splitlines()]
def gate():
    r=read(D/'next.json');v=read(D/'preview.json')
    assert r['restore']=='exact' and r['parent']==H21 and r['updates']==460
    assert r['cuda_seconds']>0 and r['log']==sha(D/'next/steps.jsonl') and r['peak_mib']<24564
    assert v['checkpoint']==r['checkpoint_sha256'] and v['status']=='PASS' and v['updates']==0
    assert v['step']==21460 and v['views']==len({q['digest'] for q in v['preview']})==18
    replay=compare(logs(O)[1000:],logs(D/'next'),460)
    assert replay['max_first11']<1e-4,replay
    return dict(status='PASS',device=read(D/'device.json'),counted_updates=0,trial=r,replay=replay,
                preview=sha(D/'preview.json'),views=18,restore=read(D/'next/restore.json'))
def launch(key,command):
    assert space()>(20000000000 if key in ('next','formal') else 12500000000)
    assert hw()==read(D/'device.json')
    c.no_hold();c.idle()
    stamp=int(time.time())
    print('START',key,stamp,flush=True)
    with (D/(key+'.log')).open('a') as f:
        proc=subprocess.Popen([c.T,'-IBu',*command],stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                              env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        while True:
            try:
                code=proc.wait(timeout=45)
                break
            except subprocess.TimeoutExpired:
                remaining=c.monitor(key,proc.pid)
                if remaining<10**10:print('SPACE WARNING',remaining,flush=True)
    store(D/(key+'.exit'),code,replace=True)
    print('END',key,code,round(time.time()-stamp,1),space(),flush=True)
    assert code==0,key
def train(key):
    folder=plan(key)[2]
    if not (folder/'finished.json').exists():
        assert not folder.exists()
        launch(key,[H/'finish.py',key])
    rec=c.audit_stage(key)
    store(D/(key+'.json'),rec)
    print('VERIFIED',key,c.dump(rec),flush=True)
def finish():
    current=read(D/'formal.json');q=read(D/'prefix.json')
    assert current['updates']==4000 and current['parent']==H21 and current['restore']=='exact'
    assert q['segment']['updates']==1000 and q['segment']['parent']==H20
    formal=logs(D/'formal')
    replay=compare(logs(D/'next'),formal,460)
    assert replay['max_first11']<1e-4
    history=compare(logs(O)[1000:],formal,710)
    d=hashlib.sha256()
    draws=audit.schedule(25000)
    i=0
    for folder,n in [(F/'R',2000),(F/'5000',3000),(F/'10000',5000),(F/'15000',5000),(F/'20000',5000),(O,1000),(D/'formal',4000)]:
        rows=logs(folder)
        assert len(rows)==(1710 if folder==O else n)
        for r in rows[:n]:
            i+=1
            raw,name,ts,shift=draws[i]
            assert r['step']==i and (r['raw'],r['camera_name'],r['pose_timestamp'],r['time_shift'])==draws[i]
            assert math.isfinite(r['loss'])
            d.update(f'{i},{raw},{name},{shift}\n'.encode())
        if i==20000:assert d.hexdigest()==read(R/'done.json')['formal']['sample_sha256']
    assert i==25000 and sha(O/'steps.jsonl')==q['segment']['log']
    receipt=dict(status='PASS',sample_sha256=d.hexdigest(),updates=i,views=597,
        parent20=H20,parent21=H21,prior=q,formal=current,restore=read(D/'formal/restore.json'),
        replay_460=replay,repeated_710=history,smoke=gate(),prior_charge_excluded=710,
        added_after_20k_cuda_seconds=q['segment']['cuda_seconds']+current['cuda_seconds'])
    store(D/'audit.json',receipt)
    print('AUDIT PASS',sha(D/'audit.json'),flush=True)
    if not (D/'F25.json').exists():
        launch('F25',[G/'render_new.py','--checkpoint',ck(D/'formal',25000),'--tag','F25','--proof',D/'F25.json'])
    result=read(D/'F25.json')
    dense=read(N/'F25_contributions.json');manifest=read(N/'F25/manifest.json')
    assert result['status']=='PASS' and result['step']==manifest['step']==25000
    assert result['views']==manifest['views']==dense['views']==len(dense['rows'])==597
    assert result['updates']==dense['updates']==manifest['optimizer_updates']==0
    assert not result['smoke'] and manifest['training_split']=='all_597' and manifest['physical']
    assert result['checkpoint']==manifest['checkpoint']==dense['checkpoint']==current['checkpoint_sha256']
    assert result['manifest']==sha(N/'F25/manifest.json') and result['dense']==sha(N/'F25_contributions.json')
    assert set(manifest['files'])==set(read(N/'F20/manifest.json')['files']) and len(result['actors'])==16
    for name,item in manifest['files'].items():
        assert Path(name).name==name and sha(N/'F25'/name)==item['native']
    c.idle();c.no_hold()
    store(D/'done.json',dict(status='GPU_COMPLETE',step=25000,checkpoint=current['checkpoint_sha256'],
        manifest=result['manifest'],proof=sha(D/'F25.json'),audit=sha(D/'audit.json'),hardware=hw()))
    print('F25 PASS',sha(D/'done.json'),flush=True)
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (D/'done.json').exists()
    with (N/'sequence.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c.frozen()
        assert read(D/'prefix.json')['segment']['checkpoint_sha256']==H21
        store(D/'device.json',hw())
        store(D/'controller.json',dict(pid=os.getpid(),utc=time.time()),replace=True)
        train('next')
        if not (D/'preview.json').exists():launch('preview',[H/'finish.py','preview'])
        store(D/'smoke.json',gate())
        print('SMOKE PASS',sha(D/'smoke.json'),flush=True)
        train('formal')
        finish()
if __name__=='__main__':
    assert len(sys.argv)==2
    task=sys.argv[1]
    if task=='check':check()
    elif task=='run':run()
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and task in ('next','preview','formal')
        c.frozen()
        if task=='preview':worker.preview()
        else:worker.bind(task)
