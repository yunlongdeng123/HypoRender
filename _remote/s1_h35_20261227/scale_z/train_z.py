"""One isolated world-Z continuation child. No controller, evaluation, archiving or GPU lease creation.

Run --check in the original drivingeditor environment with CUDA_VISIBLE_DEVICES=''.
The parent passes the already-locked GPU descriptor as Z_SCALE_LOCK via pass_fds.
"""
import argparse, ast, ctypes, fcntl, gc, hashlib, json, math, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

if not __debug__:
    raise RuntimeError('Assertions required')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
Z = HERE.parent / 'coord'
sys.path.insert(0, str(Z))
import run_coord as rc

R, J, I, S = rc.R, rc.J, rc.I, rc.base.HI
Q = S.parent / 's1_d_scale_20261227'
JOB = J / 'trials/z1/job'
SEED = JOB / 'formal_SH/complete_005000.pt'
CPU = HERE / 'train_z_cpu.json'
sha, read, save = rc.sha, rc.read, rc.save
CAMERAS = rc.base.CAMS
START = {'low': 5000, 'high': 10000}
CAP = {'low': 10000, 'high': 35000}
SIZE = {'low': (480,320), 'high': (960,640)}
KINDS = ('smoke','replay','formal')
TRAIN = '2e383fc1607911374c7ebd74f38a81adc0e88fe9b408b42c64ba7b2bdca9b4a7'
PLAN = 'b14742aab8ab7df3a0632ca0f8740c8c5185639d8e3a0f9bf1a37bdc01077b6d'
SOURCES = {
    Q/'extend.py': '07a0308d345b1befe268d34f44528c3a377466777e06fe0b5263bb956fab3445',
    S/'extend.py': 'bdae0fd6663b379c03d776564e013fd810825681994bfcc4ed0585507142b953',
    S/'fixed.py': 'bc999d24ea85baf94a5d320ef5c94bb127201951d58916598e79fb21dd09a3ee',
    S/'dual.py': 'bcb3f9b4daee3ac40be71caa525bdc859aa4949bfbabbd892803c76b6addaa17',
    S/'native_rgb.py': '92c51c9e72e160deb00a0c8856564bab93f29749f7043b877cf3841c06f58110',
    S/'reset_probe.py': '0bc4197839ffebaa12024d9bbde8991d9dd27907f9d6f9ea2bdcd6e5644943e4',
    S/'geometry/mass.py': '031600548610ccb18b45945eefa04336451c659644c0560c34437519510b8f10',
    Z/'run_coord.py': 'b85427275086a7ff3aaf4b3c6ff8064cc521ccd306310023593dcc817a70fff1',
    Z/'assemble.py': 'a8c9e7699f4475f8c0c4160ef28a875e6bef477c814648c3005a82379e546e50',
    I/'initlib.py': '71ac9fa8d6596b34d6d723e00a87e1a6393c9e366c1100c9ee043fc343544e44',
    I/'train_stage.py': 'd8dd225252d373f185e2c87acb7d92bb67fc3d9e5c13c43b22741713e97b8a04',
    J/'D/build.json': PLAN, R/'code/train.py': TRAIN,
}
def sources():
    for p, expected in SOURCES.items():
        assert sha(p)==expected, p
    binding = rc.inputs()
    ready = read(J/'trials/ready.json')
    assert ready['pins']==binding and binding['plan']==PLAN
    assert sha(R/'inputs/s1_dz.json')==binding['offsets']
    cfg = read(R/'config_C.json')
    assert cfg['resolution_scales']==[4] and cfg['iterations']==10000 and not cfg['neg_fov']
    assert [cfg[k] for k in ('position_lr_max_steps','sgcm_end','densify_until_iter','dynamic_densify_until_iter','opacity_reset_interval')]==[30000,15000,15000,15000,3000]
    target = J/'targets/records/targets.json'
    t = read(target)
    assert t['train_only'] and t['views']==cfg['front3_views_sha256'] and t['offsets']==binding['offsets']
    assert len(t['rows'])==160 and t['camera']==CAMERAS[2]
    receipt = S/'records/rgb_check.json'
    rgb = read(receipt)
    assert rgb['status']=='VERIFIED' and rgb['source_py']==sha(S/'native_rgb.py')
    assert sha(Path(rgb['cache'])/'manifest.json')==rgb['manifest_sha256']
    assert (R/'inputs/image/image_0').samefile(rgb['legacy_source'])
    return dict(child=sha(__file__),binding=binding,build=PLAN,targets=sha(target),
                rgb=sha(receipt),manifest=rgb['manifest_sha256'],
                files={str(k):v for k,v in SOURCES.items()})

def schedule(mode,kind,first,until):
    assert mode in START and kind in KINDS
    assert START[mode]<=first<until<=CAP[mode]
    if kind=='smoke':
        assert first==START[mode] and until>=first+111
    elif kind=='replay':
        assert first==START[mode]+100 and until==first+11
    return 600 if kind=='smoke' else 0

def command(opt):
    return ['train.py','--method','SH','--phase','formal','--shadow-geometry','R',
            '--shadow-objective','domain','--checkpoint-only','--resume',str(opt.parent),
            '--until',str(opt.until),'--output',str(opt.out),
            '--min-seconds',str(600 if opt.kind=='smoke' else 0)]

def compile_main(mode,kind):
    # Extract only the historical main compiler. Never run its old bind(), cache(),
    # launch(), output selection, cold archive or checkpoint verification functions.
    path = (Q if mode=='low' else S)/'extend.py'
    tree = ast.parse(path.read_text())
    node, = [v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='compile_main']
    src = ast.get_source_segment(path.read_text(),node)
    def edit(a,b):
        nonlocal src
        assert src.count(a)==1, a
        src=src.replace(a,b)
    edit('and cli.until>15000','and cli.until>'+str(CAP[mode]))
    edit('extension ends at 15K','extension ends at '+str(CAP[mode]//1000)+'K')
    edit('15000,20000]+([','15000,20000,25000,30000,35000]+([')
    if kind=='smoke':
        # Measure completed training CUDA events. Do not account setup/wall time.
        edit('    main,=[n for n',
             '    replace("elapsed=iteration_wall_total if cli.checkpoint_only",'
             '"elapsed=cuda_event_total if cli.checkpoint_only")\n'
             '    replace("max(cli.until,first+10000) if cli.min_seconds",'
             '"'+str(CAP[mode])+' if cli.min_seconds")\n'
             '    main,=[n for n')
    ns=dict(ast=ast,R=R,TRAIN=TRAIN,sha=sha)
    exec(compile(src,str(path),'exec'),ns)
    return ns['compile_main'](kind)

def verify_state(p,step=None):
    info=read(p.with_suffix('.pt.json'))
    assert info['status']=='COMPLETE_STATE_SAVED' and info['method']=='SH'
    assert step is None or info['step']==step
    assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256']
    return info

def check_parent(opt):
    p=opt.parent
    assert p.is_absolute() and p.is_file() and '..' not in p.parts
    info=verify_state(p)
    step=info['step']
    schedule(opt.mode,opt.kind,step,opt.until)
    complete=p.name==f'complete_{step:06d}.pt'
    rolling=p.name==f'step_{step:06d}.pt' and p.parent.name=='rolling' and step%1000==0
    assert complete or rolling
    base=read(SEED.with_suffix('.pt.json'))
    assert info['origin']==base['origin'] and base['step']==5000 and base['method']=='SH'
    assert base['origin']['source']==str(JOB/'formal_R/complete_002000.pt')
    assert base['origin']['shared_updates']==2000 and not base['origin']['pretrained_C_parameters_used']
    assert read(JOB/'complete.json')['sha256']==base['sha256']
    if step==5000:
        assert p==SEED and info==base
    else:
        root=p.parent.parent if rolling else p.parent
        prev=read(root/'request_z.json')
        assert prev['seed_sha256']==base['sha256'] and prev['build']==PLAN
        if opt.kind=='replay':
            assert complete and prev['kind']=='smoke' and prev['mode']==opt.mode
        else:
            assert prev['kind']=='formal' and prev['mode']==('low' if step<=10000 else 'high')
        assert prev['start_step']<step
    return info,base['sha256']

def cache(out):
    # Compare the exact two regenerated CPU tables with the new 5K SH parent.
    # As in fixed.cache, share only identical closed tables on the same SSD.
    refs={}
    for n in ('confidence_receipt.json','observed_witnesses.json'):
        assert read(out/n)==read(SEED.parent/n),n
    for n in ('training_confidence.pt','frozen_training_witnesses.pt'):
        p,q=out/n,SEED.parent/n
        assert p.is_file() and not p.is_symlink() and p.stat().st_nlink==1
        refs[n]=sha(p)
        assert refs[n]==sha(q),n
        if not q.is_symlink() and p.stat().st_dev==q.stat().st_dev:
            tmp=out/(n+'.verified')
            os.link(q,tmp)
            os.replace(tmp,p)
            assert p.samefile(q)
    return refs

def install(out):
    child=rc.child()
    assert child['R']==R
    tr=child['install'](out,out)
    import fixed, phase_barrier, dual, native_rgb, reset_probe
    assert tr.ROOT==fixed.R==R and phase_barrier.DIR==out/'coordination'
    for mod in (fixed,dual,native_rgb,reset_probe):
        assert Path(mod.__file__)==S/(mod.__name__+'.py')
    assert tr.route.__globals__['ARM']=='D'
    tr.dual=dual
    # Low and high previously sampled the cut and its replay on different steps.
    def passive(b,step):
        if step in (5100,5111):
            reset_probe.watch(b,'end',step)
        else:
            reset_probe.after(b,step)
    tr.passive_check=passive
    return tr,child['check_restore'],reset_probe

def on_restore(opt,info,compare,probe):
    def run(b,cli):
        import numpy as np
        out=opt.out
        assert b.step==info['step'] and b.out==out and cli.resume==str(opt.parent)
        assert b.handoff is None and b.shadow_enabled and b.shadow_start==4000 and b.shadow_variant=='domain'
        assert b.bank.enabled_residual and not b.args.neg_fov
        assert b.static.active_sh_degree==b.dynamic.active_sh_degree==min(3,b.step//2000)
        assert not (out/'capture_box_initialization.json').exists()
        assert read(out/'loaded_protocol.json')==read(SEED.parent/'loaded_protocol.json')
        transform=read(out/'transform.json')
        assert transform['float32_equal'] and transform['max_abs']<1e-9
        assert transform['source']==transform['export']==sha(R/'inputs/transform_matrix.txt')
        assert (out/'road_initialization_latest.json').is_file()
        d=read(J/'scene/offsets.json')
        assert np.array_equal(b.bank._frame_delta.detach().cpu().numpy(),np.asarray(d['delta_model'],dtype=np.float32))
        fresh=out/'restore_probe_complete.pt'
        # Exact=True walks all serialized fields, including RNG, optimiser,
        # sampler, unique row IDs, confidence-related states and receivers.
        eq=compare(opt.parent,fresh,True)
        assert eq['exact'] and not eq['exclusions'] and eq['parent']==info['sha256']
        assert eq['probe']==read(fresh.with_suffix('.pt.json'))['sha256']
        gc.collect()
        ctypes.CDLL('libc.so.6').malloc_trim(0)
        refs=cache(out)
        save(out/'roundtrip.json',dict(step=b.step,parent=eq['parent'],restored=eq['probe'],equal=eq,
            cache=refs,sh_degree=b.static.active_sh_degree,pose_residual=True,shadow='domain',
            static_points=len(b.static.get_xyz),dynamic_points=len(b.dynamic.get_xyz),
            rgb=list(SIZE[opt.mode]),geometry=[480,320],offsets=sha(J/'scene/offsets.json')))
        if opt.mode=='high':
            save(out/'hires.json',dict(parent=eq['parent'],rgb=[960,640],geometry=[480,320],arm='D',
                 inputs=sha(CPU),world=PLAN))
        probe.install(b)
    return run

def audit(opt,info):
    out=opt.out
    first=info['step']
    end=read(out/'finished.json')
    last=end['step']
    count=end['counters']
    assert end['status']=='TRAIN_CHECKPOINT_COMPLETE' and end['method']=='SH' and end['phase']=='formal'
    assert end['origin']==info['origin'] and count['optimizer_updates']==last and not count['smoke']
    assert last>=opt.until and (last==opt.until or opt.kind=='smoke') and last<=CAP[opt.mode]
    assert end['training_cuda_event_seconds']>=schedule(opt.mode,opt.kind,first,opt.until)
    protocol=read(out/'effective_protocol.json')
    assert protocol['start_step']==first and protocol['shadow_geometry']=='R' and protocol['shadow_objective']=='domain'
    trace=hashlib.sha256()
    cams=set()
    grads=set()
    rows=0
    topology=None
    with (out/'steps.jsonl').open() as f:
        for i,line in enumerate(f,first+1):
            row=json.loads(line)
            assert row['step']==i and 0<=row['raw']<199 and row['raw']%5!=4
            c=row['camera_name']
            assert c in CAMERAS and row['shadow_active'] and row['shadow_objective']=='domain'
            assert math.isfinite(row['loss']) and row['iteration_cuda_event_seconds']>0 and row['memory_peak_mib']>0
            stats=row['stats']
            assert (stats.get('surface_arm')=='D')==(c==CAMERAS[2])
            assert not stats.get('surface_free_loss',0) and 'opacity_excluded_l2' not in stats
            if opt.mode=='high':
                assert (stats['rgb_width'],stats['rgb_height'])==SIZE['high']
                for k in ('rgb_loss','rgb_static','rgb_env','screen_combined'):
                    assert math.isfinite(stats[k]),k
            else:
                assert 'screen_combined' not in stats
            for k in ('surface_opacity_grad_l2','screen_static_hr','screen_dynamic_hr','screen_static_lr'):
                if stats.get(k,0)>0:grads.add(k)
            if i>=15000:
                sizes=(row['static_points'],row['dynamic_points'])
                if topology is None:topology=sizes
                assert topology==sizes
            trace.update(json.dumps([row[k] for k in ('step','observation_id','pose_timestamp','time_shift')]).encode()+b'\n')
            cams.add(c)
            rows+=1
    assert rows==last-first
    if rows>=111:
        assert cams==set(CAMERAS) and 'surface_opacity_grad_l2' in grads
        if opt.mode=='high':
            assert {'screen_static_hr','screen_dynamic_hr','screen_static_lr'}<=grads
    assert Path(end['checkpoint'])==out/f'complete_{last:06d}.pt'
    cuts={last} | set(range(5000*(first//5000+1),last+1,5000))
    if opt.kind=='smoke':cuts.add(first+100)
    states={str(j):verify_state(out/f'complete_{j:06d}.pt',j)['sha256'] for j in sorted(cuts)}
    rec=dict(status='Z_TRAIN_COMPLETE',mode=opt.mode,kind=opt.kind,first=first+1,last=last,updates=rows,
             cuda_s=end['training_cuda_event_seconds'],draws=trace.hexdigest(),parent=info['sha256'],
             checkpoint=end['checkpoint'],sha256=states[str(last)],states=states,counters=count,
             log=sha(out/'steps.jsonl'),restore=sha(out/'roundtrip.json'),proof=sha(out/'finished.json'),
             request=sha(out/'request_z.json'),active=sorted(grads),topology_after_15k=topology)
    save(out/'verified_z.json',rec)
    print('Z_TRAIN_COMPLETE',rec['kind'],rec['mode'],last,rec['cuda_s'],flush=True)

def lock():
    if 'Z_SCALE_LOCK' not in os.environ:
        raise RuntimeError('Z_SCALE_LOCK descriptor required')
    fd=int(os.environ['Z_SCALE_LOCK'])
    assert os.path.samefile(fd,rc.base.LOCK)
    # Do not acquire a new lease. An independent open must see our inherited lock.
    with rc.base.LOCK.open('rb') as test:
        try:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('Parent must already own the slot lock')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)

def run(opt):
    lock()
    out=opt.out
    assert out.is_absolute() and out.resolve()==out and out.is_relative_to(J.parent)
    assert not out.is_relative_to(J/'D') and not out.is_relative_to(J/'scene')
    assert not out.is_relative_to(J/'targets') and not out.is_relative_to(J/'trials')
    assert not out.exists() or (out.is_dir() and not any(out.iterdir()))
    pins=sources()
    assert read(CPU)['sources']==pins
    info,seed=check_parent(opt)
    out.mkdir(parents=True,exist_ok=True)
    req=dict(parent=str(opt.parent),parent_sha256=info['sha256'],start_step=info['step'],until=opt.until,
             kind=opt.kind,mode=opt.mode,seed_sha256=seed,build=PLAN,preflight=sha(CPU),argv=command(opt))
    save(out/'request_z.json',req)
    tr,compare,probe=install(out)
    assert tr.torch.cuda.is_available() and tr.torch.cuda.device_count()==1
    tr.after_restore=on_restore(opt,info,compare,probe)
    exec(compile_main(opt.mode,opt.kind),vars(tr))
    sys.argv=req['argv']
    tr.main()
    audit(opt,info)

def parent_fixture(temp):
    # Test routing with standalone metadata and tiny byte strings. No torch deserialization.
    global JOB,SEED
    original=JOB,SEED
    JOB=temp/'simulated_job'
    SEED=JOB/'formal_SH/complete_005000.pt'
    origin=dict(source=str(JOB/'formal_R/complete_002000.pt'),shared_updates=2000,pretrained_C_parameters_used=False)
    def state(root,n,rolling=False):
        p=root/'rolling'/f'step_{n:06d}.pt' if rolling else root/f'complete_{n:06d}.pt'
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(str(n).encode())
        save(p.with_suffix('.pt.json'),dict(step=n,status='COMPLETE_STATE_SAVED',method='SH',origin=origin,
            sha256=sha(p),bytes=p.stat().st_size))
        return p
    def check(p,mode,kind,stop):
        return check_parent(SimpleNamespace(parent=p,mode=mode,kind=kind,until=stop))
    def request(where,n,mode,kind):
        save(where/'request_z.json',dict(seed_sha256=sha(SEED),build=PLAN,start_step=n,mode=mode,kind=kind))
    try:
        state(SEED.parent,5000)
        save(JOB/'complete.json',dict(sha256=sha(SEED)))
        check(SEED,'low','smoke',5111)
        check(SEED,'low','formal',10000)
        for mode,start in START.items():
            root=temp/mode
            request(root,start,mode,'formal')
            check(state(root,start+1000,True),mode,'formal',start+5000)
            complete=state(root,start+5000)
            check(complete,'high','formal',start+10000)
            if mode=='low':check(complete,'high','smoke',10111)
            smoke=temp/(mode+'_engineering')
            request(smoke,start,mode,'smoke')
            p=state(smoke,start+100)
            check(p,mode,'replay',start+111)
            try:check(p,mode,'formal',start+5000)
            except AssertionError:pass
            else:raise AssertionError('engineering parent allowed for formal work')
    finally:
        JOB,SEED=original

def cpu_check():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'Z_SCALE_LOCK' not in os.environ
    try:lock()
    except RuntimeError as err:assert 'descriptor required' in str(err)
    else:raise AssertionError('missing lock accepted')
    pins=sources()
    tests=[]
    with tempfile.TemporaryDirectory(prefix='train_z_check_',dir=J.parent) as temp:
        root=Path(temp)
        parent_fixture(root)
        tr,compare,probe=install(root)
        import numpy as np
        import torch,checkpoint,native_rgb
        assert not torch.cuda.is_initialized()
        torch.set_num_threads(1)
        assert len(list(probe.camera_sets()))==13
        for c in CAMERAS:
            assert tuple(native_rgb.get_rgb(0,c).shape)==(3,640,960)
            try:native_rgb.get_rgb(4,c)
            except ValueError:pass
            else:raise AssertionError('training allowed holdout')
        # Use small synthetic in-memory CPU tensors to check the complete equality
        # walker and a one-value disagreement. No real checkpoint access here.
        a,b=root/'a',root/'b'
        for p in (a,b):p.write_bytes(b'x')
        def fake(p):
            return dict(x=(torch.tensor([1,2 if p==a else variant]),[np.arange(3)]),step=5000)
        saved=checkpoint.load
        try:
            checkpoint.load=fake
            variant=2
            assert compare(a,b,True)['exact']
            variant=3
            try:compare(a,b,True)
            except AssertionError:pass
            else:raise AssertionError('corrupted tensor accepted')
        finally:checkpoint.load=saved
        for mode in START:
            base=START[mode]
            for kind in KINDS:
                first=base+(100 if kind=='replay' else 0)
                until=CAP[mode] if kind=='formal' else base+111
                minimum=schedule(mode,kind,first,until)
                x=SimpleNamespace(parent=root/'absent.pt',out=root/'no_run',until=until,mode=mode,kind=kind)
                scope=vars(tr).copy()
                exec(compile_main(mode,kind),scope)
                fn=scope['main']
                code=fn.__code__
                assert ('dual' in code.co_names)==(mode=='high')
                assert {'after_restore','passive_check','route','densify'}<=set(code.co_names)
                expected=(2000,5000,10000,15000,20000,25000,30000,35000)+((base+100,) if kind=='smoke' else ())
                assert expected in code.co_consts
                # Exercise the native parser before the CUDA guard, without a CUDA runtime call.
                scope['torch']=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
                for stop,exc in [(until,RuntimeError),(CAP[mode]+1,ValueError)]:
                    x.until=stop
                    sys.argv=command(x)
                    try:fn()
                    except exc as err:
                        assert ('Real CUDA' if exc==RuntimeError else 'extension ends') in str(err),str(err)
                    else:raise AssertionError('missing limit or device guard')
                assert not x.out.exists()
                tests.append(dict(mode=mode,kind=kind,first=first,until=until,seconds=minimum,permanent_steps=expected))
        for v in (('low','formal',5000,10001),('high','formal',5000,15000),('high','replay',10000,10111),
                  ('low','replay',5100,5112),('high','smoke',10000,10110),('low','smoke',5100,5500)):
            try:schedule(*v)
            except AssertionError:pass
            else:raise AssertionError(v)
        # Confirm the SSD manifest still spans exactly the original 757 RGB inputs.
        rgb=native_rgb._manifest()
        assert len(rgb)==757
        for k in rgb:
            assert (native_rgb.SSD/k).stat().st_size==640*960*3*(2 if k.endswith('.u16') else 1)
        assert not torch.cuda.is_initialized()
    rec=dict(status='CPU_PASS',sources=pins,entries=tests,seed=str(SEED),
             limit_rejections=6,lock_required=True,training_updates=0,cuda_calls_for_training=0,
             checks=['bound world and train code','isolated install','native parser and simulated no-device guard',
                     'synthetic formal, rolling and engineering parent separation','synthetic exact state plus corruption rejection','held-out RGB rejected',
                     '757 RGB sizes and manifest digest, 3 real training reads','13 passive ray sets'],
             pending='Real 5K parent, GPU restore and training, paired replay and cold evaluation. Controlled by parent.')
    save(CPU,rec)
    print('CPU_PASS',len(tests),sha(CPU),flush=True)

def main():
    if sys.argv[1:]==['--check']:
        return cpu_check()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--until',type=int,required=True)
    ap.add_argument('--kind',choices=KINDS,required=True)
    ap.add_argument('--mode',choices=list(START),required=True)
    run(ap.parse_args())
if __name__=='__main__':main()

