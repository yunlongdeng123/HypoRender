"""Single-GPU stage controller. One immutable production stream. Never resume from an engineering cut."""
import os,sys,time,fcntl,subprocess,shutil,json,math
from pathlib import Path
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
from archive import J,sha,read,save,boot,disk,archive,put
W=J.parent
ROOT=J/'scale_z'
P=Path('/root/autodl-tmp/envs/hyporender-cpu/bin/python')
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
BASE=J/'coord/trials/z1/job'
SLOT=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
SEED=BASE/'formal_SH/complete_005000.pt'
FORMAL=[10000,15000,20000,25000,30000,35000]
def time_stamp():return time.strftime('%FT%TZ',time.gmtime())
def stable():
    disk()
    hw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True).strip()
    assert 'MiB' in hw and '\n' not in hw
    for i in range(20):
        if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():break
        time.sleep(.4)
    else:raise RuntimeError('GPU occupied')
    return dict(gpu=hw,boot=boot())
def seal():
    src={f:sha(A/f) for f in ['train_z.py','train_z_cpu.json','views/capture.py','views/bindings.py']}
    assert read(A/'train_z_cpu.json')['sources']['child']==src['train_z.py']
    info=read(BASE/'complete.json')
    assert info['sha256']==read(SEED.with_suffix('.pt.json'))['sha256']
    assert read(J/'coord/eval/Z05/manifest.json')['checkpoint']==info['sha256']
    return dict(files=src,seed=info['sha256'],world=sha(J/'coord/D/build.json'),seed_receipt=sha(BASE/'complete.json'))
def progress(tag,status,**kw):
    r=dict(tag=str(tag),phase=status,at=time_stamp(),**kw)
    save(ROOT/'status.json',r);print(r,flush=True)
def launch(fd,cmd,log):
    env=dict(os.environ,Z_SCALE_LOCK=str(fd),H35_LOCK=str(fd),PYTHONNOUSERSITE='1',
             PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             MALLOC_ARENA_MAX='2',NUMEXPR_NUM_THREADS='1')
    for k in ('CUDA_VISIBLE_DEVICES','PYTHONPATH','PYTHONOPTIMIZE'):env.pop(k,None)
    with log.open('xb') as f:
        subprocess.run([str(T),'-Bu',*map(str,cmd)],cwd=A,stdout=f,stderr=subprocess.STDOUT,env=env,pass_fds=(fd,),check=True)
def checkpoint(tag,step):
    return ROOT/str(tag)/'run'/f'complete_{step:06d}.pt'
def check_eval(folder,proof):
    v=read(folder/'eval/manifest.json')
    assert v['status']=='PASS' and v['step']==proof['last'] and v['checkpoint']==proof['sha256']
    assert v['views']==(117 if proof['kind']=='formal' else 9)
    assert v['optimizer_updates']==0 and v['delete_a9_480']>0 and v['composition_mae_480']<1.e-4
    assert math.isfinite(v['physical_psnr']) and sha(folder/'eval/result.json')==v['evaluation']
    assert v['plan']==sha(J/'coord/D/build.json')
    return sha(folder/'eval/manifest.json')
def approved(parent):
    if parent==5000:return SEED
    assert parent in FORMAL
    path=ROOT/str(parent)
    m=read(path/'receipt.json')
    assert m['kind']=='formal' and m['last']==parent
    assert check_eval(path,m)==m['evaluation']
    p=checkpoint(parent,parent)
    assert read(p.with_suffix('.pt.json'))['sha256']==m['sha256']
    return p
def train(fd,tag,kind,mode,parent,end,hardware,pins):
    folder=ROOT/str(tag)
    assert stable()==hardware and seal()==pins
    assert shutil.disk_usage(J).free>6_000_000_000
    folder.mkdir()
    start=time.monotonic();begin=time_stamp()
    progress(tag,'train',kind=kind,mode=mode,parent=str(parent),end=end)
    launch(fd,[A/'train_z.py','--parent',parent,'--out',folder/'run','--kind',kind,'--mode',mode,'--until',end],folder/'train.log')
    r=folder/'run'
    m=read(r/'verified_z.json')
    assert m['kind']==kind and m['mode']==mode and m['status']=='Z_TRAIN_COMPLETE'
    assert m['parent']==read(parent.with_suffix('.pt.json'))['sha256'] and m['last']>=end
    assert (kind=='smoke' and m['cuda_s']>=600) or (kind!='smoke' and end==m['last'])
    orig=read(r/'roundtrip.json')
    assert orig['parent']==m['parent'] and orig['equal']['tensors']>0 and orig['equal']['arrays']>0
    assert sha(r/'steps.jsonl')==m['log']
    events=[json.loads(l) for l in (r/'steps.jsonl').read_text().splitlines()]
    assert len(events)==m['updates'] and all(math.isfinite(e['loss']) for e in events)
    if m['first']>15000:
        p=read(parent.parent/'verified_z.json')
        assert p['topology_after_15k']==m['topology_after_15k'] and p['counters']['densification_events']==m['counters']['densification_events']
    result=dict(m,controller=sha(__file__),child_record=sha(r/'verified_z.json'),started=begin,hardware=hardware,pins=pins,
                train_wall_s=time.monotonic()-start,peak=max(t['memory_peak_mib'] for t in events))
    if kind!='smoke':
        progress(tag,'cold_eval')
        launch(fd,[A/'views/capture.py','--tag',tag,'--checkpoint',Path(m['checkpoint']),'--out',folder/'eval'],folder/'capture.log')
        result['evaluation']=check_eval(folder,m)
    assert stable()==hardware and seal()==pins
    result.update(total_wall_s=time.monotonic()-start,finished=time_stamp())
    save(folder/'receipt.json',result)
    return result,events
def validate_gate(mode,pins,hardware):
    gate=read(ROOT/(mode+'_passed.json'))
    assert gate['hardware']==hardware and gate['pins']==pins and gate['cuda_s']>=600
    assert gate['replayed']==11 and gate['max_loss_abs']<=.002
    for t in ('smoke','replay'):
        folder=ROOT/(mode+'_'+t)
        assert sha(folder/'receipt.json')==gate[t]
        m=read(folder/'receipt.json');assert m['kind']==t and m['mode']==mode
        if t=='replay':assert m['evaluation']==check_eval(folder,m)
    return gate
def exercise(fd,mode,pins,hardware):
    start=5000 if mode=='low' else 10000
    m=mode+'_smoke';r=mode+'_replay'
    parent=approved(start)
    first,u=train(fd,m,'smoke',mode,parent,start+111,hardware,pins)
    cut=checkpoint(m,start+100)
    assert sha(cut)==first['states'][str(start+100)]
    second,v=train(fd,r,'replay',mode,cut,start+111,hardware,pins)
    window=u[100:111]
    assert len(window)==len(v)==11
    assert all(x[k]==y[k] for x,y in zip(window,v) for k in ['step','observation_id','time_shift','pose_timestamp','static_points','dynamic_points'])
    err=max(abs(x['loss']-y['loss']) for x,y in zip(window,v))
    assert err<=.002,err
    save(ROOT/(mode+'_passed.json'),dict(hardware=hardware,pins=pins,mode=mode,smoke=sha(ROOT/m/'receipt.json'),
         replay=sha(ROOT/r/'receipt.json'),max_loss_abs=err,replayed=len(v),cuda_s=first['cuda_s'],end=first['last'],parent=first['parent']))
    validate_gate(mode,pins,hardware)
    progress(mode,'engineering_pass',error=err)
def background(tag):
    folder=ROOT/str(tag)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    assert not (folder/'post.log').exists()
    with (folder/'post.log').open('xb') as f:
        proc=subprocess.Popen([str(P),'-Bu',str(A/'post_z.py'),str(tag)],cwd=A,env=env,stdout=f,
            stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    save(folder/'post_pid.json',dict(pid=proc.pid,boot=boot()))
def run(args):
    ROOT.mkdir(exist_ok=True)
    with SLOT.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hw=stable();pins=seal()
        for k in args:
            if k in ('low','high'):
                exercise(slot.fileno(),k,pins,hw)
                for suffix in ['_smoke','_replay']:background(k+suffix)
            else:
                goal=int(k);assert goal in FORMAL
                mode='low' if goal==10000 else 'high'
                validate_gate(mode,pins,hw)
                parent=approved(goal-5000)
                rec,_=train(slot.fileno(),k,'formal',mode,parent,goal,hw,pins)
                progress(k,'verified',sha=rec['sha256'],updates=rec['updates'])
                if goal<35000:background(k)
        progress(args[-1],'queue_complete')
if __name__=='__main__':
    assert len(sys.argv)>1 and __debug__
    run(sys.argv[1:])

