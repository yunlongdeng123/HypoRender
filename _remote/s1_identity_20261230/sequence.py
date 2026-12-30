"""First tranche only. No route to 10,001 in this queue."""
import sys,os,time,datetime,subprocess,json,fcntl,traceback,re,argparse,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import child597 as ch
from child597 import read,write,sha,J
P='/root/autodl-tmp/envs/hyporender-cpu/bin/python'
T='/root/autodl-tmp/envs/drivingeditor/bin/python'
U=J.parent/'s1_vehicle_b6_20261229'
V=J.parent/'s1_vehicle_guarded_20261230'
ORDER=['R','5000','10000']
TRAIN={'test_R':2000,'replay':611,'test_SH':2001,'R':2000,**{k:int(k) for k in ORDER[1:]}}
def cmd(*argv):
    return subprocess.check_output(argv,text=True,timeout=20).strip()
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def getspace():
    return {str(p):dict(available=shutil.disk_usage(p).free,device=os.stat(p).st_dev,
                mount=cmd('findmnt','-T',str(p),'-no','TARGET,FSTYPE')) for p in (Path('/'),J,HERE)}
def monitor(q,event,stepdir=None,pid=None,strict=False):
    space=getspace()
    remain=min(v['available'] for v in space.values())
    data=dict(time=stamp(),event=event,pid=pid,space=space)
    if stepdir and (stepdir/'status.json').is_file():
        v=read(stepdir/'status.json')
        data.update({s:v[s] for s in ('step','loss','memory_peak_mib','training_cuda_event_seconds','camera_name','raw')})
    try:data['gpu']=cmd('nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits')
    except Exception as e:
        data['gpu_error']=str(e)
        if strict:raise
    line=json.dumps(data,allow_nan=False)
    with (q/'monitor.jsonl').open('a') as f:f.write(line+'\n')
    t=q/'status.new'
    t.write_text(line);t.replace(q/'status.json')
    if remain<20_000_000_000 and not (q/'warning.json').exists():
        write(q/'warning.json',data)
        with (q/'inventory.txt').open('x') as log:
            subprocess.run(['nice','-n','19','du','-x','-B1','-d','2',str(J)],stdout=log,stderr=log)
    if strict:
        assert remain>=20_000_000_000 and not (q/'warning.json').exists(),space
        assert not (J/'PAUSE_AFTER_STAGE').exists()
        assert not (J.parent/'s1_vehicle_timing_20261229/hold').exists()
        assert data['gpu'].split(',')[0]==os.environ['ACTUAL_GPU']
        assert cmd('cat','/proc/sys/kernel/random/boot_id')==os.environ['EXPECTED_BOOT']
    return remain
def run(q,name,args,where=None):
    gpu=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
    monitor(q,name,strict=True)
    print(stamp(),'START',name,' '.join(map(str,args)),flush=True)
    with (q/(name+'.log')).open('x') as out:
        process=subprocess.Popen(args,env=gpu,stdin=subprocess.DEVNULL,stdout=out,stderr=out)
        while process.poll() is None:
            try:process.wait(45)
            except subprocess.TimeoutExpired:monitor(q,name,where,process.pid)
    write(q/(name+'.exit'),process.returncode)
    print(stamp(),'EXIT',name,process.returncode,monitor(q,name,where),flush=True)
    if process.returncode:raise RuntimeError(name)
def checkpoint(out,name):
    return out/name/('complete_%06d.pt'%TRAIN[name])
def stage(q,root,name):
    ch.quality_gate('stage-'+name)
    from check_steps import check
    phase='formal' if name in ORDER else ('replay' if name=='replay' else 'smoke')
    kind='fit' if phase=='formal' else 'pilot'
    method='R' if name in ('test_R','replay','R') else 'SH'
    parent=None
    if name=='replay':parent=root/'test_R'/'complete_000600.pt'
    elif name=='test_SH':parent=checkpoint(root,'test_R')
    elif name in ORDER[1:]:parent=checkpoint(root,ORDER[ORDER.index(name)-1])
    args=[T,'-IBu','child597.py','--method',method,'--phase',phase,'--until',str(TRAIN[name]),'--out',root/name]
    if parent:
        assert parent.exists()
        args+=['--parent',parent]
    run(q,name,args,root/name)
    result=check(root,through=name,kind=kind)
    write(q/(name+'_verified.json'),result)
    print(stamp(),'PASS',name,sha(q/(name+'_verified.json')),flush=True)
def hardware():
    return dict(boot=os.environ['EXPECTED_BOOT'],gpu=os.environ['ACTUAL_GPU'],pins=sha(ch.LOCK),
      device=cmd('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'),
      trainer=sha(HERE/'child597.py'))
def pilot_gate(pilot):
    from check_steps import check
    e=read(pilot/'pass.json')
    assert hardware()==e['hardware']
    assert e['verification']==check(pilot,through='test_SH',kind='pilot')
    p=read(pilot/'preview.json')
    assert sha(pilot/'preview.json')==e['preview'] and p['updates']==0 and p['views']==18
    assert p['checkpoint']==read(checkpoint(pilot,'test_SH').with_suffix('.pt.json'))['sha256']
    assert p['status']=='PASS' and p['smoke'] and p['step']==2001

def main():
    assert __debug__ and Path.cwd()==HERE and os.environ['CUDA_VISIBLE_DEVICES']==''
    queue,pilot,fit,*tasks=sys.argv[1:]
    assert all(re.fullmatch(r,s) for s,r in zip([queue,pilot,fit],['q[0-9]+','pilot[0-9]+','fit[0-9]+']))
    plan=['test_R','replay','test_SH','preview',*ORDER,'F10']
    assert tasks and tasks==plan[plan.index(tasks[0]):]
    pilot=J/pilot;fit=J/fit
    q=J/queue
    with (J/'sequence.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(ch.LOCK)==ch.pins()
        q.mkdir()
        write(q/'plan.json',dict(tasks=tasks,pilot=str(pilot),fit=str(fit),pid=os.getpid(),hardware=hardware(),code=sha(__file__)))
        try:
            monitor(q,'start',strict=True)
            for task in tasks:
                if task in ('test_R','replay','test_SH'):
                    stage(q,pilot,task)
                elif task=='preview':
                    run(q,'preview',[T,'-IBu','render_new.py','--checkpoint',checkpoint(pilot,'test_SH'),'--proof',pilot/'preview.json'])
                    from check_steps import check
                    result=check(pilot,'test_SH',kind='pilot')
                    assert result['cuda_seconds']>=600 and result['replay_updates']==11
                    write(pilot/'pass.json',dict(hardware=hardware(),verification=result,preview=sha(pilot/'preview.json')))
                    pilot_gate(pilot)
                elif task in ORDER:
                    pilot_gate(pilot)
                    if task=='R':
                        fit.mkdir()
                        write(fit/'gate.json',dict(pilot=str(pilot),gate=sha(pilot/'pass.json'),hardware=hardware()))
                    assert read(fit/'gate.json')==dict(pilot=str(pilot),gate=sha(pilot/'pass.json'),hardware=hardware())
                    stage(q,fit,task)
                    if task=='10000':
                        write(J/'STOP_AT_10000.json',dict(step=10000,fit=str(fit),checkpoint=ch.checkpoint(checkpoint(fit,'10000'))['sha256'],
                              hardware=hardware(),message='GPU read-only export then return to no-card for CPU diagnosis'))
                elif task=='F10':
                    assert read(J/'STOP_AT_10000.json')['checkpoint']==ch.checkpoint(checkpoint(fit,'10000'))['sha256']
                    run(q,'F10',[T,'-IBu','render_new.py','--checkpoint',checkpoint(fit,'10000'),'--tag','F10','--proof',fit/'F10.json'])
                    proof=read(fit/'F10.json')
                    assert proof['views']==597 and proof['updates']==0 and proof['status']=='PASS'
                    assert proof['manifest']==sha(J/'F10/manifest.json')
                    write(J/'READY_FOR_CPU.json',dict(queue=queue,checkpoint=proof['checkpoint'],boot=hardware()['boot'],step=10000,proof=sha(fit/'F10.json')))
                else:raise ValueError(task)
            monitor(q,'complete')
            write(q/'done.exit',0)
        except BaseException:
            write(q/'done.exit',1)
            raise
if __name__=='__main__':main()
