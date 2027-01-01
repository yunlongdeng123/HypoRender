"""Single 0-to-10K promotion of the measured visibility arm, isolated from all prior jobs."""
import os,sys,subprocess,fcntl,shutil,json,hashlib,time,math,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
SHORT=H.parent/'s1_joint_20270101'
G=H.parent/'s1_geometry_20261231'
sys.path.insert(0,str(SHORT))
import run as arm
from run import J as N,ch,ig,sha,write,read
import check_steps as steps
import sequence as seq
X=N/'vis10'
BASE=N/'finish25'
FIT=X/'fit'
PILOT=X/'pilot'
T=seq.T
ID='ed01bd5efa197e1760270403286b85371324968f83e0a53584b522f042a48997'
CONF='9e6584c98294d65000f89d8a456326cb77b2d0764d6a85620dc3cc5d1dfd17ad'
BOOT=Path('/proc/sys/kernel/random/boot_id')
ORDER=['test_R','replay','test_SH','preview','R','5000','10000','V10','edits']
TRAIN=ORDER[:3]+ORDER[4:7]
def task(k):
    if k not in TRAIN:raise ValueError(k)
    short=k in ORDER[:3];root=PILOT if short else FIT
    p,first,stop=(steps.PILOT if short else steps.FIT)[k]
    phase=('replay' if k=='replay' else 'smoke') if short else 'formal'
    return root,root/k,'R' if stop<=2000 else 'SH',phase,first,stop,(root/p/f'complete_{first:06}.pt' if p else None)
def free():
    return min(shutil.disk_usage(d).free for d in ('/',N,H,X))
def markers():
    assert __debug__ and X.resolve()==X and X.is_dir()
    assert not (X/'PAUSE_AFTER_STAGE').exists() and not (N.parent/'s1_vehicle_timing_20261229/hold').exists()
    assert arm.markers()==read(N/'joint01/plan.json')['stops']
    assert sha(N/'bound.json')=='f442a16876b1c90387340dec48561366e386090babe81ab8df6c3ca9e2a82fa8'
    assert sha(N/'fit1/R/capture_box_initialization.json')==ID
def recipe():
    markers()
    q=arm.protocol()
    assert q==read(N/'joint01/plan.json')
    assert read(N/'fit1/R/capture_box_initialization.json')['static_support']['reassigned']==120441
    return dict(parent=None,initialize_at=0,formal_limit=10000,training_views=597,holdout=0,
        enabled_from_step=1,visibility='shape_and_local_center',arm='center',initialization=ID,
        evidence=q['evidence'],runtime=q['inherited'],reference_code=q['code'],stops=q['stops'],
        controller=sha(Path(__file__)),renderer=sha(H/'render10.py'),editor=sha(H/'edit10.py'),
        audit=sha(G/'check_steps.py'),sequence=sha(G/'sequence.py'),
        inputs=sha(N/'joint01/plan.json'),seed=0,rgb_first_960=500,geometry=[480,320],
        baseline=read(N/'fit1/10000/complete_010000.pt.json')['sha256'])
def preflight():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert free()>11500000000
    arm.gate('visibility-fresh')
    assert ch.pins()==read(ch.LOCK)
    with tempfile.TemporaryDirectory(dir=X) as t:
        tr=arm.setup(Path(t),'center')
        import position
        position.test()
        assert not tr.torch.cuda.is_initialized() and tr.visibility_evidence==recipe()['evidence']
        assert tr.TRAIN==list(range(199)) and not tr.VAL and len(tr.SAME_IMAGE)==597
        assert task('R')[-1] is None and task('10000')[-1]==FIT/'5000/complete_005000.pt'
    p=recipe()
    write(X/'recipe.json',p)
    print('PREFLIGHT',sha(X/'recipe.json'),free(),flush=True)
def device():
    markers()
    assert os.environ['EXPECTED_BOOT']==BOOT.read_text().strip()
    assert os.environ['ACTUAL_GPU']==seq.cmd('nvidia-smi','--query-gpu=uuid','--format=csv,noheader')
    return dict(seq.hardware(),recipe=sha(X/'recipe.json'))
def validate_pilot():
    gate=read(X/'gate.json')
    assert gate['device']==device() and gate['recipe']==sha(X/'recipe.json')
    assert gate['preview']==sha(PILOT/'preview.json') and gate['verification']==steps.check(PILOT,'test_SH',kind='pilot')
    assert gate['verification']['cuda_seconds']>=600 and gate['verification']['stages']['replay']['identical_draws']==11
    assert read(PILOT/'preview.json')['views']==18
def validate_parent(k):
    root,out,method,phase,start,stop,source=task(k)
    if source:
        code=read(source.parent/'visibility.json')
        assert code['recipe']==sha(X/'recipe.json') and code['stage']==source.parent.name
        assert read(source.parent/'bound.json')['pins']==recipe()['runtime']
        assert read(source.with_suffix('.pt.json'))['step']==start
    else:assert start==0 and k in ('R','test_R')
    assert stop<=10000 and not (X/'STOP_AT_10000.json').exists()
    if phase=='formal':validate_pilot()
def child(k):
    assert arm.boot() is None
    assert read(X/'queue.json')['pid']==os.getppid()
    assert read(X/'recipe.json')==recipe() and read(X/'queue.json')['device']==device()
    root,out,method,phase,start,stop,source=task(k)
    assert out.resolve()==out and out.is_relative_to(X) and not out.exists()
    validate_parent(k)
    def guard(stage):
        markers()
        return arm.gate(stage)
    def accept(end,actual_phase,folder,src):
        assert end==stop and phase==actual_phase and folder==out and (Path(src) if src else None)==source
        validate_parent(k);guard('visibility-training')
    ch.quality_gate=guard;ch.enforce=ig.enforce=accept
    accept(stop,phase,out,source)
    with ch.SLOT.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        arm.boot()
        out.mkdir(parents=True)
        write(out/'visibility.json',dict(recipe=sha(X/'recipe.json'),stage=k,arm='center',start=start,stop=stop))
        tr=arm.setup(out,'center')
        assert tr.torch.cuda.is_available() and tr.torch.cuda.device_count()==1
        ch.execute(tr,method,phase,out,stop,source)
def cache(d):
    # Only closed, reproducible confidence caches. Preserve every path and
    # byte; never change a state file, training log, unique file or a producer.
    src=N/'fit1/10000/training_confidence.pt'
    dest=d/'training_confidence.pt'
    assert (d/'finished.json').is_file() and dest.resolve()==dest and src.resolve()==src
    if src.samefile(dest):return
    if sha(dest)!=CONF or sha(src)!=CONF:return
    a,b=src.stat(),dest.stat()
    if a.st_dev!=b.st_dev or b.st_nlink!=1 or a.st_mode!=b.st_mode:return
    link=dest.with_suffix('.identical')
    os.link(src,link)
    assert link.samefile(src) and dest.stat()==b
    os.replace(link,dest)
    assert src.samefile(dest)
    print('CACHE',d.name,free(),flush=True)
def verify_stage(k):
    root,out,method,phase,start,stop,source=task(k)
    pilot=phase!='formal'
    result=steps.check(root,k,kind='pilot' if pilot else 'fit')
    assert result['updates']==(2000 if k=='replay' else stop)
    if start==0:
        assert sha(out/'capture_box_initialization.json')==ID
        assert read(out/'effective_protocol.json')['origin']['mode']=='from_original_initialization'
    else:
        assert not (out/'capture_box_initialization.json').exists()
        assert result['stages'][k]['restore']==('shared_R_to_SH' if start==2000 else 'exact')
    info=read(out/'visibility.json')
    assert info['recipe']==sha(X/'recipe.json') and info['stage']==k
    nums=[0,0,0];zero=0
    for j,line in enumerate((out/'steps.jsonl').open('rb'),start+1):
        r=json.loads(line);v=r['stats']
        assert j==r['step']==v['visibility_step'] and math.isfinite(r['loss'])
        for i,field in enumerate(('visibility_pos','visibility_free','center_injected')):
            assert math.isfinite(v[field]) and v[field]>=-1e-6
            nums[i]+=int(v[field]>0)
        assert v['center_available']==v['center_injected']
        zero+=v['visibility_pixels']==0
    assert j==stop
    if stop-start>100:assert min(nums)>0
    rec=dict(stage=k,phase=phase,recipe=info['recipe'],updates=stop-start,visibility_steps=stop-start,
        positive_nonzero=nums[0],negative_nonzero=nums[1],local_center_nonzero=nums[2],no_witness=zero,
        checkpoint=result['stages'][k]['checkpoint_sha256'],log=sha(out/'steps.jsonl'))
    write(X/(k+'.json'),rec)
    print('STAGE_OK',k,rec,flush=True)
    return result
def launch(k,args,where=None):
    markers()
    assert read(X/'queue.json')['device']==device() and not seq.cmd('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')
    assert free()>(13_100_000_000 if k in TRAIN else 11_150_000_000)
    seq.monitor(X,k,where)
    print(seq.stamp(),'START',k,free(),flush=True)
    with (X/(k+'.log')).open('a') as f:
        p=subprocess.Popen([T,'-IBu',*args],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),
                           stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        while True:
            try:rc=p.wait(timeout=45);break
            except subprocess.TimeoutExpired:seq.monitor(X,k,where,p.pid)
    (X/(k+'.exit')).write_text(str(rc)+'\n')
    print(seq.stamp(),'EXIT',k,rc,seq.monitor(X,k,where),flush=True)
    assert rc==0,k
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and read(X/'recipe.json')==recipe()
    assert read(BASE/'edits.exit')==read(BASE/'queue.exit')==0
    with (N/'sequence.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert free()>18_900_000_000 and not (X/'queue.json').exists()
        write(X/'queue.json',dict(pid=os.getpid(),device=device(),tasks=ORDER,boot_time=time.time()))
        for r in ('next','formal'):cache(BASE/r)
        assert free()>20_000_000_000
        for k in ORDER:
            if k in TRAIN:
                where=task(k)[1]
                launch(k,[H/'train10.py',k],where)
                result=verify_stage(k);cache(where)
                if k=='10000':
                    assert result['updates']==10000 and result['views']==597
                    assert result['sample_sha256']==read(G/'review.json')['training']['formal']['sample_sha256']
                    write(X/'STOP_AT_10000.json',dict(step=10000,checkpoint=read(X/'10000.json')['checkpoint'],hold=True))
            elif k=='preview':
                src=PILOT/'test_SH/complete_002001.pt'
                launch(k,[G/'render_new.py','--checkpoint',src,'--proof',PILOT/'preview.json'])
                doc=read(PILOT/'preview.json')
                assert doc['views']==18 and doc['step']==2001 and doc['status']=='PASS' and doc['updates']==0
                assert doc['checkpoint']==read(src.with_suffix('.pt.json'))['sha256']
                qc=steps.check(PILOT,'test_SH',kind='pilot')
                write(X/'gate.json',dict(device=device(),verification=qc,preview=sha(PILOT/'preview.json'),
                      recipe=sha(X/'recipe.json')))
                validate_pilot()
            elif k=='V10':
                write(X/'audit.json',steps.check(FIT,'10000',kind='fit',verify_sha=True))
                launch(k,[H/'render10.py','--gpu'])
                proof=read(X/'V10.json')
                assert proof['checkpoint']==read(X/'STOP_AT_10000.json')['checkpoint']
                assert proof['status']=='PASS' and proof['updates']==0 and proof['views']==597
                assert proof['manifest']==sha(X/'V10/manifest.json') and proof['dense']==sha(X/'V10_contributions.json')
                write(X/'done.json',dict(status='GPU_COMPLETE',step=10000,checkpoint=proof['checkpoint'],manifest=proof['manifest'],
                    proof=sha(X/'V10.json'),adapter=sha(H/'render10.py'),audit=sha(X/'audit.json')))
            else:launch('edits',[H/'edit10.py','--gpu'])
        assert read(X/'STOP_AT_10000.json')['hold']
        print('10K_STOP_GPU_DONE',free(),flush=True)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    k=sys.argv[1]
    if k=='check':preflight()
    elif k=='run':run()
    else:child(k)
