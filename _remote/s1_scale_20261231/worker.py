"""One clean native G10 worker per stage, with the reviewed 25K admission."""
from pathlib import Path
import fcntl
import os
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scale as control
from scale import G, N, S, PILOT, plan, ck, require, sha
import child597 as native
import identity_gate


def exact_request(name, until, phase, folder, parent):
    _, stop, out, source = plan(name)
    require(until==stop and phase=='formal' and folder==out and Path(parent)==source,
            'Wrong continuation request')


def bind(name):
    first, stop, out, source = plan(name)
    expected = control.admission(name)
    require(sha(source)==expected, 'Parent state hash')
    require(not out.exists() and source.stat().st_size==native.read(source.with_suffix('.pt.json'))['bytes'],
            'Parent or destination')
    # No pre-10K launcher or runtime files are edited. This isolated child retains
    # the bound input/instance quality gate. The old stop marker is itself a pin.
    def reviewed(stage):
        control.no_hold()
        return identity_gate.iq.require(identity_gate.decide(), native.read(identity_gate.RECEIPT), stage)
    def enforce(until, phase, folder, parent):
        exact_request(name, until, phase, folder, parent)
        require(control.admission(name)==expected, 'Changed admission')
        reviewed('scale-after-10K')
    native.quality_gate = reviewed
    native.enforce = identity_gate.enforce = enforce
    sys.argv = ['child597.py','--method','SH','--phase','formal','--until',str(stop),
                '--out',str(out),'--parent',str(source)]
    print('NATIVE',name,first,stop,expected)
    native.main()


def preview():
    """Reload a closed trial checkpoint in a new process, then evaluate 6 x 3 physical views."""
    import render_new as render
    expected = control.admission('preview')
    _, step, out, _ = plan('next')
    path = ck(out,step)
    meta = native.checkpoint(path)
    require(meta['method']=='SH' and meta['step']==step and meta['sha256']==expected,'Preview source')
    info = render.info()
    rows,_ = render.hist.geometry(native.read(info['views_path']),info)
    with native.SLOT.open('rb') as slot, tempfile.TemporaryDirectory(dir=S) as tmp:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        control.idle()
        root = Path(tmp)
        tr,cap = render.route(root)
        require(tr.torch.cuda.is_available() and tr.torch.cuda.device_count()==1,'Single CUDA GPU')
        cli = native.NS(method='SH',phase='formal',until=step,resume=str(path),shared=False,
                        evaluate_only=True,shadow_objective='domain',shadow_geometry='R',
                        checkpoint_only=True,full_interface=False)
        scene,b,_,counters,origin,n,witness = tr.setup(cli,root,write_restore_probe=False)
        require(not witness and n==step==b.step==counters['optimizer_updates'] and
                not counters['smoke'] and b.shadow_enabled and b.handoff is None and
                native.read(root/'transform.json')['float32_equal'] and
                len(scene.getTrainCameras())==597 and not tr.VAL and origin==meta['origin'],
                'Preview restore')
        with tr.torch.no_grad(),tr.phase(True,'scale_preview'):
            scores = render.preview(cap,b,rows,step)
        require(b.step==step and native.checkpoint(path)==meta and not list(root.rglob('*.pt')),
                'Preview mutated checkpoint')
        control.store(S/'preview.json',dict(status='PASS',step=step,checkpoint=expected,
                                           views=len(scores),updates=0,preview=scores))


def check():
    import inspect
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU check')
    require(native.J==N and native.HERE==G and native.enforce is identity_gate.enforce,
            'Unexpected G10 entry')
    require('quality_gate' in native.execute.__code__.co_names and
            'enforce' in native.main.__code__.co_names,'Worker gates')
    with tempfile.TemporaryDirectory(dir=N) as d:
        tr = native.bind(Path(d))
        require('identity_gate' in tr.main.__code__.co_names and
                'enforce' in tr.main.__code__.co_names and
                'from identity_gate import enforce' in inspect.getsource(tr.main) and
                not tr.torch.cuda.is_initialized(),'Unexpected native admission')
    for name in control.STEPS:
        _, stop, out, parent = plan(name)
        exact_request(name,stop,'formal',out,parent)
        exact_request(name,stop,'formal',out,str(parent))
    print('WORKER_CPU_PASS',native.HERE)


if __name__=='__main__':
    require(__debug__ and len(sys.argv)==2, 'One worker stage')
    name = sys.argv[1]
    if name=='--check':
        check()
    else:
        require(os.environ['CUDA_VISIBLE_DEVICES']=='0','Single GPU worker')
        control.frozen()
        if name=='preview':
            preview()
        else:
            bind(name)
