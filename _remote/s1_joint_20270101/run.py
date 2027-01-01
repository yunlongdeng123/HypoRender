"""Isolated two-arm real training probe, not a continuation of any existing run."""
import os,sys,subprocess,time,math,json,shutil,fcntl,tempfile,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
G=H.parent/'s1_geometry_20261231'
V=H.parent/'s1_visibility_20270101'
sys.path[:0]=[str(H),str(G)]
import child597 as ch
from child597 import J,R,read,sha,write,NS
import identity_gate as ig
D=J/'joint01'
ARMS=('shape','center')
STOP=611
SEED='084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
def free(extra=0):
    assert __debug__ and D.is_dir() and D.resolve()==D
    n=min(shutil.disk_usage(p).free for p in ('/',J,D,H))
    assert n>10_000_000_000+extra,n
    return n

def markers():
    return {str(f.relative_to(J)):sha(f) for f in [J/'PAUSE_AFTER_STAGE',J/'STOP_AT_10000.json',J/'scale25/PAUSE_AFTER_STAGE']}

def protocol():
    return dict(code={p.name:sha(p) for p in (H/'run.py',H/'position.py',V/'visibility_runtime.py',V/'policy.py',G/'child597.py')},
        inherited=sha(ch.LOCK),evidence=read(V/'gpu_check.json')['manifest'],frozen=SEED,stops=markers(),
        arms=list(ARMS),times=199,views=597,seed=0,rgb_start=500,limit=STOP,replay=[601,611],formal=False)

def gate(stage):
    # The old study and scale25 keep their stops. Same inputs, isolated smoke outputs only.
    assert read(D/'plan.json')==protocol() and ch.pins()==read(ch.LOCK)
    assert read(J/'review20/F20.json')['checkpoint']==SEED
    return ig.iq.require(ig.decide(),read(ig.RECEIPT),stage)

def boot():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert os.environ['EXPECTED_BOOT']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']).decode().strip()
    assert gpu==os.environ['ACTUAL_GPU'] and gpu.startswith('GPU-') and '\n' not in gpu
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()

def setup(out,arm):
    tr=ch.bind(out)
    import position
    position.install(tr,arm=='center')
    assert tr.visibility_evidence==protocol()['evidence'] and tr.dual.first==500
    assert 'identity_gate' in tr.main.__code__.co_names and not tr.torch.cuda.is_initialized()
    return tr

def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    free(7_000_000_000)
    p=protocol()
    assert p['frozen']==sha(J/'fit1/20000/complete_020000.pt')
    assert all(sha(V/k)==a for k,a in read(V/'gpu_check.json')['code'].items())
    assert read(ch.LOCK)==ch.pins()
    ig.iq.require(ig.decide(),read(ig.RECEIPT),'cpu-check')
    with tempfile.TemporaryDirectory(dir=D) as root:
        tr=setup(Path(root),'center')
        import position,check_steps
        position.test()
        assert len(check_steps.schedule(STOP))==STOP+1
        assert len(tr.SAME_IMAGE)==597 and not tr.torch.cuda.is_initialized()
    write(D/'plan.json',p)
    print('CPU PASS',free(),sha(D/'plan.json'),flush=True)

def train(arm,stage):
    assert stage in ('smoke','replay')
    root=D/arm
    out=root/stage
    parent=None if stage=='smoke' else root/'smoke/complete_000600.pt'
    if parent:
        assert read(root/'smoke/protocol.json')==dict(arm=arm,stage='smoke',plan=sha(D/'plan.json'))
        assert ch.checkpoint(parent)['step']==600 and read(root/'smoke/finished.json')['step']==STOP
    def admission(until,phase,folder,src):
        assert until==STOP and phase==stage and folder==out and folder.resolve()==out
        assert (None if not src else Path(src))==parent
        gate('paired-short-training')
    admission(STOP,stage,out,parent)
    assert not out.exists() and out.parent.parent==D
    free(1_800_000_000)
    out.mkdir(parents=True)
    write(out/'protocol.json',dict(arm=arm,stage=stage,plan=sha(D/'plan.json')))
    ch.enforce=ig.enforce=admission
    ch.quality_gate=gate
    tr=setup(out,arm)
    assert tr.torch.cuda.device_count()==1
    start=time.time()
    ch.execute(tr,'R',stage,out,STOP,parent)
    print('TRAIN PASS',arm,stage,round(time.time()-start,1),free(),flush=True)

def evaluate(arm):
    import render_new as rr
    import measure
    source=D/arm/'smoke'
    path=source/'complete_000611.pt'
    assert read(source/'protocol.json')==dict(arm=arm,stage='smoke',plan=sha(D/'plan.json'))
    meta=ch.checkpoint(path)
    assert meta['method']=='R' and meta['step']==STOP
    rows,T=rr.hist.geometry(read(R/'views.json'),rr.info())
    out=D/arm/'render'
    if out.exists():
        assert not (out/'metrics.json').exists()
    out.mkdir(exist_ok=True)
    free()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root=Path(tmp)
        tr,cap=rr.route(root)
        assert tr.torch.cuda.device_count()==1
        cli=NS(method='R',phase='smoke',until=STOP,resume=str(path),shared=False,
            evaluate_only=True,shadow_objective='legacy',shadow_geometry='R',checkpoint_only=True,full_interface=False)
        scene,b,_,counters,origin,n,witness=tr.setup(cli,root,write_restore_probe=False)
        assert not witness and n==STOP==b.step==counters['optimizer_updates'] and counters['smoke']
        assert not b.shadow_enabled and b.handoff is None and read(root/'transform.json')['float32_equal']
        assert len(scene.getTrainCameras())==597 and not tr.VAL and origin==meta['origin']
        with tr.torch.no_grad(),tr.phase(True,'physical_597_checkpoint'):
            metrics=measure.run(tr,cap,b,rows,T,out)
        assert b.step==STOP and ch.checkpoint(path)==meta and not list(root.rglob('*.pt'))
        write(out/'finished.json',dict(checkpoint=meta['sha256'],metrics=sha(out/'metrics.json'),
            code=sha(H/'measure.py'),views=metrics['views'],updates=0,free=free()))
        print('EVAL PASS',arm,metrics['means'],flush=True)

def main():
    assert __debug__
    if sys.argv[1:]==['check']:return check()
    arm,stage=sys.argv[1:]
    assert arm in ARMS and stage in ('smoke','replay','render')
    with ch.SLOT.open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boot()
        gate('local-centre-'+stage)
        if stage=='render':evaluate(arm)
        else:train(arm,stage)
if __name__=='__main__':main()
