"""Finite 597-view GPU queue. Resume via a new queue name and the remaining commands.

Example: python -IBu sequence.py q1 pilot1 fit1 await U10 Omni40 pilot V10 U15 R 5000 10000 F10
A finished pilot on the same hardware, an exact restore and the 18-frame
evaluation gate every formal update. The comparison and fitting paths use
independent output directories and checkpoints.
"""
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
ORDER=['R','5000','10000','15000','20000','25000']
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
def score(q,tag):
    # One CPU evaluation at a time. A CPU failure never discards a GPU receipt.
    args=['flock',str(J/'cpu-scoring.lock'),'nice','-n','19',str(HERE/'full_eval.py'),str(J/tag),'--write']
    with (q/('eval_'+tag+'.log')).open('x') as f:
        subprocess.Popen(['bash','-c','out=$1;shift; "$@"; echo $? > "$out"','cpu',str(q/('eval_'+tag+'.exit')),*args],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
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
def loop(q,pilot,fit,tasks):
    for task in tasks:
        if task=='await':
            while not (V/'scale_done.exit').is_file():
                assert (U/'PAUSE_AFTER_STAGE').is_file()
                monitor(q,'U15_legacy',U/'scale_z/15000/run')
                time.sleep(15)
            assert read(U/'scale_z/15000/receipt.json')['status']=='Z_TRAIN_COMPLETE'
            assert (U/'PAUSE_AFTER_STAGE').is_file() and not (U/'scale_z/20000/run/steps.jsonl').exists()
            print('LEGACY_PAUSED',stamp(),sha(U/'scale_z/15000/receipt.json'),flush=True)
        elif task in ['U10','V10','U15','Omni40','K10','P10','L10','Q10']:
            if task=='Omni40':args=['./render_omni597.py','--gpu']
            elif task[0] in 'UV':args=['./render_hist597.py',task,'--gpu','--blackcar']
            else:args=['./render_baselines.py',task,'--gpu']
            try:
                run(q,task,args)
                assert read(J/task/'manifest.json')['views']==597
                score(q,task)
            except Exception:
                traceback.print_exc()
                write(q/(task+'.failed'),stamp())
        elif task=='pilot':
            assert not pilot.exists()
            for sub in ['test_R','replay','test_SH']:stage(q,pilot,sub)
            run(q,'preview',[T,'-IBu','render_new.py','--checkpoint',checkpoint(pilot,'test_SH'),'--proof',pilot/'preview.json'])
            write(pilot/'pass.json',dict(hardware=hardware(),verification=read(q/'test_SH_verified.json'),preview=sha(pilot/'preview.json')))
            pilot_gate(pilot)
        elif task in ORDER:
            pilot_gate(pilot)
            if task=='R':
                assert not fit.exists()
                fit.mkdir()
                write(fit/'gate.json',dict(pilot=str(pilot),gate=sha(pilot/'pass.json'),hardware=hardware()))
            assert read(fit/'gate.json')==dict(pilot=str(pilot),gate=sha(pilot/'pass.json'),hardware=hardware())
            stage(q,fit,task)
        elif task in ['F10','F15','F20','F25']:
            n=task[1:]+'000'
            run(q,task,[T,'-IBu','render_new.py','--checkpoint',checkpoint(fit,n),'--tag',task,'--proof',fit/(task+'.json')])
            score(q,task)
        else:raise ValueError(task)
def main():
    assert __debug__ and Path.cwd()==HERE and os.environ['CUDA_VISIBLE_DEVICES']==''
    queue,pilot,fit,*tasks=sys.argv[1:]
    assert all(re.fullmatch(s,r) for s,r in zip(['q[0-9]+','pilot[0-9]+','fit[0-9]+'],[queue,pilot,fit])) and tasks
    train=any(t in ['pilot',*ORDER] for t in tasks)
    if train:ch.quality_gate('training-queue')
    q=J/queue
    with (J/'sequence.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q.mkdir()
        write(q/'plan.json',dict(tasks=tasks,pilot=pilot,fit=fit,hardware=hardware(),pid=os.getpid(),code=sha(__file__)))
        try:
            if train:
                if ch.pins()!=read(ch.LOCK):raise RuntimeError('Training requires exact current pins')
            else:
                from history_binding import verify_read_only
                verify_read_only(ch.pins())
            monitor(q,'start',strict=True)
            loop(q,J/pilot,J/fit,tasks)
            monitor(q,'complete')
            write(q/'done.exit',0)
        except BaseException:
            write(q/'done.exit',1)
            raise
if __name__=='__main__':main()
