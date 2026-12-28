"""Training continuation for the unmodified H15 baseline. No default GPU action."""
import os,sys,inspect,fcntl,subprocess,math,ast,shutil,time,json
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
H=HERE.parents[1]/'s1_d_hires_20261227'
sys.path.insert(0,str(H))
import fixed as f
import extend as ex
import launch as old
from fixed import read,sha,save,W,R,T,CAMS
BASE=f.G/'15k/job/formal_SH/complete_015000.pt'
PIN='1eea6c0cc2b2a48d542d68c899b43fedf537574e65c64bc7bd0c8b24b6cc0209'
ROOT=W/HERE.parent.name/'scale'
PLAN={'smoke':(15000,15111,600),'replay':(15100,15111,0),
      **{str(s):(s-5000,s,0) for s in (20000,25000,30000,35000)}}
CPU=HERE/'cpu.json'
GATE=ROOT/'smoke_passed.json'
def sources():
    p=H/'records/preflight.json'
    assert __debug__ and sha(p)=='96ba5e4c9278be253b058844f1f91b9f22f86a538b85db813e7cb0d03d956db4'
    assert read(p)['sources']==old.files()
    assert sha(f.D/'build.json')==f.BUILD
    for k,v in read(f.D/'build.json')['files'].items():assert sha(R/k)==v,k
    assert sha(R/'config_C.json')==read(p)['bind']['config']
    assert sha(R/'protocol.json')==read(p)['bind']['protocol']
    assert sha(W/'S1_front3_vehicle_box_only_20261210/ops/run_front3.py')=='f38b3ce835361a727b549d513dd30a9dd0642f8bddc897304a0c9baeb9d7ed4e'
    return dict(source=sha(__file__),prior=sha(p),build=f.BUILD,baseline=PIN,
        rgb=read(H/'records/rgb_check.json')['manifest_sha256'],dual=sha(H/'dual.py'))
def out(tag):return ROOT/tag/'run'
def ckpt(tag,step):return out(tag)/f'complete_{step:06}.pt'
def parent(tag):
    start,goal,minimum=PLAN[tag]
    if start==15000:return BASE
    if tag=='replay':return ckpt('smoke',15100)
    return ckpt(str(start),start)
def adapter():
    # Only change extension caps, checkpoint schedule, restore assertion and
    # engineering duration accounting. Preserve the actual H15 loss/gradient code.
    text=inspect.getsource(ex.compile_main)+inspect.getsource(ex.after_restore)
    for a,b in [
        ('and cli.until>15000','and cli.until>35000'),
        ('extension ends at 15K','extension ends at 35K'),
        ('15000,20000]+([10100]','15000,20000,25000,30000,35000]+([15100]'),
        ('assert b.step in (10000,10100)','assert b.step in (15000,15100,20000,25000,30000)'),
        ('    main,=[n for n','    if kind=="smoke":replace("elapsed=iteration_wall_total if cli.checkpoint_only","elapsed=cuda_event_total if cli.checkpoint_only")\n    main,=[n for n')]:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    env=vars(ex).copy()
    exec(compile(text,'<H15-35k-adapter>','exec'),env)
    return env
def argv(tag):
    start,goal,mins=PLAN[tag]
    return ['train.py','--method','SH','--phase','formal','--shadow-geometry','R','--shadow-objective','domain',
        '--checkpoint-only','--resume',str(parent(tag)),'--until',str(goal),'--output',str(out(tag)),'--min-seconds',str(mins)]
def imports():
    sys.path.insert(0,str(R/'code'))
    import train,dual,native_rgb,native_eval,reset_probe
    assert train.ROOT==R and train.route.__globals__['ARM']=='D' and Path(dual.__file__)==H/'dual.py'
    return train,dual,native_rgb,native_eval,reset_probe
def eval_cold(tag):
    train,_,rgb,n,_=imports()
    torch=train.torch
    np=n.np
    from phase_barrier import phase
    from PIL import Image
    torch.set_num_threads(2)
    p=ckpt(tag,PLAN[tag][1]);step=PLAN[tag][1]
    folder=ROOT/tag/'evaluation'
    folder.mkdir()
    f.loaders(folder)
    import models
    def audit(path,value):
        assert Path(path)==R/"evidence/road_initialization_latest.json"
        save(folder/Path(path).name,value)
    models.atomic=audit
    cli=SimpleNamespace(method='SH',phase='formal',until=step,resume=str(p),shared=False,evaluate_only=True,
        shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    scene,b,_,counts,_,actual,_=train.setup(cli,folder,write_restore_probe=False)
    assert actual==step and not counts['smoke'] and b.handoff is None and b.shadow_enabled and b.bank.enabled_residual
    assert not b.args.neg_fov
    records=[]
    views=n.cap.views()
    with torch.no_grad(),phase(True,'cold_export'):
        grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
            torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
        for raw in (n.SAMPLE if tag=='replay' else n.cap.HELD):
            assert raw%5==4
            for c in CAMS:
                lo=b.scene.get_physical(raw,c)
                cam=n.hi_camera(lo,grid,views[raw,c])
                x=b.render(cam,aux=False)['render']
                assert x.shape==(3,640,960) and torch.isfinite(x).all()
                pic=n.to8(x.permute(1,2,0).cpu().numpy())
                gt,valid=n.gt_for(views[raw,c])
                mse=float(np.square(pic[valid].astype(float)-gt[valid]).mean())
                psnr=-10*math.log10(mse/255**2)
                assert math.isfinite(psnr)
                path=folder/f'{raw:03}_{c}.png'
                Image.fromarray(pic).save(path,compress_level=1)
                with Image.open(path) as im:assert np.array_equal(pic,np.asarray(im))
                records.append(dict(raw=raw,camera=c,psnr=psnr,file=path.name,sha=sha(path)))
                if raw==119 and c=='CAM_FRONT':
                    ref=b.render(lo,aux=False)['render']
                    deleted=b.render(lo,aux=False,delete=10)['render']
                    parts,full=b.contributions(lo)
                    change=float((ref-deleted).abs().mean())
                    mae=float((sum(parts.values())-full).abs().mean())
                    assert change>0 and mae<1e-4
    assert read(folder/'transform.json')['float32_equal']
    save(folder/'result.json',dict(step=step,checkpoint=sha(p),views=records,physical_psnr=float(np.mean([r['psnr'] for r in records])),
        rgb='960 physical, valid pixels, uncalibrated',delete_a9_480=change,composition_mae_480=mae))
def child(action,tag):
    # The controller alone holds the slot lock and passes this inherited file descriptor.
    fd=int(os.environ['H35_LOCK'])
    assert os.path.samefile(fd,f.LOCK)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sources()==read(CPU)['sources']
    if action=='evaluation':
        assert tag!='smoke'
        f.verify(ckpt(tag,PLAN[tag][1]),PLAN[tag][1])
        return eval_cold(tag)
    assert action=='train' and not out(tag).exists()
    check_parent(tag)
    train,dual,_,_,probe=imports()
    train.torch.set_num_threads(2)
    f.loaders(out(tag))
    import models
    def audit(path,value):
        assert Path(path)==R/"evidence/road_initialization_latest.json"
        save(out(tag)/Path(path).name,value)
    models.atomic=audit
    env=adapter()
    train.dual=dual
    train.after_restore=env['after_restore']
    train.passive_check=probe.after
    exec(env['compile_main'](tag),vars(train))
    sys.argv=argv(tag)
    train.main()
def check_parent(tag):
    start,goal,mins=PLAN[tag]
    if tag not in ('smoke','replay'):
        gate=read(GATE)
        assert gate['sources']==sources() and gate['identity']==old.gpu()
        assert gate['smoke_seconds']>=600 and gate['max_loss_abs']<=.002 and gate['replay_updates']==11
        for name in ['smoke','replay']:
            assert gate[name]==sha(ROOT/name/'receipt.json')
        audit_eval('replay')
    if start==15000:expected=PIN
    elif tag=='replay':
        expected=read(ROOT/'smoke/receipt.json')['cut']
    else:
        prev=read(ROOT/str(start)/'receipt.json')
        assert prev['gate']==sha(GATE) and prev['evaluation']==audit_eval(str(start))
        expected=prev['sha256']
    assert f.verify(parent(tag),start)['sha256']==expected
def audit_eval(tag):
    d=ROOT/tag/'evaluation'
    ev=read(d/'result.json')
    assert ev['step']==PLAN[tag][1] and ev['checkpoint']==read(ckpt(tag,ev['step']).with_suffix('.pt.json'))['sha256']
    assert len(ev['views'])==(9 if tag=='replay' else 117) and ev['delete_a9_480']>0 and ev['composition_mae_480']<1e-4
    assert all(math.isfinite(v['psnr']) and sha(d/v['file'])==v['sha'] for v in ev['views'])
    return sha(d/'result.json')
def launch(fd,tag,action):
    env=dict(os.environ,H35_LOCK=str(fd),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',
        PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',MALLOC_ARENA_MAX='2')
    with (ROOT/tag/(action+'.log')).open('xb') as log:
        subprocess.run([str(T),'-Bu',__file__,'child',action,tag],pass_fds=(fd,),env=env,cwd=HERE,
            stdout=log,stderr=subprocess.STDOUT,check=True)
def stage(fd,tag):
    check_parent(tag)
    first,goal,mins=PLAN[tag]
    folder=ROOT/tag
    assert shutil.disk_usage(ROOT).free>6500000000
    folder.mkdir()
    launch(fd,tag,'train')
    d=out(tag)
    proof=read(d/'finished.json')
    last=proof['step']
    assert last>=goal and (mins or last==goal) and proof['training_cuda_event_seconds']>=mins
    assert proof['phase']=='formal' and proof['method']=='SH' and not proof['counters']['smoke']
    assert proof['counters']['optimizer_updates']==last and proof['counters']['densification_events']==151
    assert proof['origin']==read(BASE.with_suffix('.pt.json'))['origin']
    assert read(d/'effective_protocol.json')['start_step']==first and read(d/'transform.json')['float32_equal']
    state=read(d/'roundtrip.json')
    assert state['step']==first and state['parent']==read(parent(tag).with_suffix('.pt.json'))['sha256']
    assert state['equal']['tensors']>0 and state['equal']['arrays']>0
    rows=old.rows(d)
    assert [r['step'] for r in rows]==list(range(first+1,last+1))
    assert all(r['static_points']==1812464 and r['dynamic_points']==997952 and math.isfinite(r['loss']) and
        r['memory_peak_mib']>0 and r['raw']%5!=4 and r['shadow_active'] and r['shadow_objective']=='domain'
        and r['stats']['rgb_width']==960 and r['stats']['rgb_height']==640
        and ((r['stats'].get('surface_arm')=='D')==(r['camera_name']==CAMS[2]))
        and all(math.isfinite(r['stats'][k]) for k in ('rgb_loss','rgb_static','rgb_env','screen_combined')) for r in rows)
    if tag!='replay':
        assert {r['camera_name'] for r in rows}==set(CAMS)
        assert any(r['stats'].get('surface_opacity_grad_l2',0)>0 for r in rows)
        for k in ['screen_static_hr','screen_dynamic_hr','screen_static_lr']:
            assert any(r['stats'][k]>0 for r in rows)
    assert not (d/'sgcm.jsonl').exists() and not list((d/'reset').glob('*_before.json'))
    p=ckpt(tag,last)
    assert Path(proof['checkpoint'])==p
    meta=f.verify(p,last)
    result=dict(parent=state['parent'],sha256=meta['sha256'],step=last,updates=len(rows),cuda_s=proof['training_cuda_event_seconds'],
        peak_mib=max(r['memory_peak_mib'] for r in rows),roundtrip=state,log=sha(d/'steps.jsonl'))
    if tag=='smoke':result['cut']=f.verify(ckpt('smoke',15100),15100)['sha256']
    else:
        launch(fd,tag,'evaluation')
        result['evaluation']=audit_eval(tag)
        if tag!='replay':result['gate']=sha(GATE)
    save(folder/'receipt.json',result)
    return rows,result
def execute(tag):
    assert tag in ('smoke','20000','25000','30000','35000')
    assert read(CPU)['sources']==sources() and f.boot()!=read(CPU)['boot']
    f.mount()
    with f.LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=old.gpu()
        if tag=='smoke':
            assert not GATE.exists()
            rows,a=stage(lock.fileno(),'smoke')
            r,b=stage(lock.fileno(),'replay')
            window=rows[100:111]
            assert len(r)==11 and old.trace(window)==old.trace(r)
            drift=max(abs(u['loss']-v['loss']) for u,v in zip(window,r))
            assert drift<=.002 and old.gpu()==identity
            save(GATE,dict(identity=identity,sources=sources(),smoke_seconds=a['cuda_s'],max_loss_abs=drift,
                 replay_updates=b['updates'],smoke=sha(ROOT/'smoke/receipt.json'),replay=sha(ROOT/'replay/receipt.json')))
        else:stage(lock.fileno(),tag)
def preflight():
    assert not Path('/dev/nvidia0').exists() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not GATE.exists() and not any((ROOT/k).exists() for k in PLAN)
    f.mount()
    pins=sources()
    cfg=read(R/'config_C.json')
    assert [cfg[k] for k in ('position_lr_max_steps','opacity_reset_interval','densify_until_iter',
        'dynamic_densify_until_iter','sgcm_end','sgcm_interval','sgcm_offset')]==[30000,3000,15000,15000,15000,100,50]
    assert f.verify(BASE,15000)['sha256']==PIN and not BASE.is_symlink()
    assert read(BASE.parent/'finished.json')['counters']['densification_events']==151
    tr,dual,rgb,n,probe=imports()
    assert not tr.torch.cuda.is_available() and not tr.torch.cuda.is_initialized()
    manifest=rgb._manifest()
    assert len(manifest)==757
    for path,digest in manifest.items():assert sha(rgb.SSD/path)==digest
    for c in CAMS:
        assert rgb.get_rgb(0,c).shape==(3,640,960)
        assert rgb.get_physical_rgb(4,c).shape==(3,640,960)
        try:rgb.get_rgb(4,c)
        except ValueError:pass
        else:raise AssertionError('held-out leakage')
    env=adapter()
    assert len(list(probe.camera_sets()))==13
    assert len(n.cap.HELD)==39 and len(n.SAMPLE)==3
    for tag in PLAN:
        context=vars(tr).copy()
        exec(env['compile_main'](tag),context)
        for end,exc in [(PLAN[tag][1],RuntimeError),(35001,ValueError)]:
            sys.argv=argv(tag)
            sys.argv[sys.argv.index('--until')+1]=str(end)
            try:context['main']()
            except exc as e:assert ('CUDA' if end<35001 else '35K') in str(e)
            else:raise AssertionError('guard failure')
        assert not out(tag).exists()
    for tag in ['replay','20000','25000','30000','35000']:
        try:check_parent(tag)
        except FileNotFoundError:pass
        else:raise AssertionError('prior-stage gate bypass')
    from utils.general_utils import get_expon_lr_func
    schedule=get_expon_lr_func(cfg['position_lr_init'],cfg['position_lr_final'],max_steps=cfg['position_lr_max_steps'])
    assert schedule(30000)==schedule(35000)<schedule(25000)<schedule(15000)
    for step in [15000,18000,20000,25000,30000,35000]:
        for dynamic in [False,True]:
            assert not tr.native.densify(object(),SimpleNamespace(**cfg),step,None,None,None,None,dynamic)
    assert not tr.torch.cuda.is_initialized()
    report=dict(status='CPU_ONLY',boot=f.boot(),sources=pins,source_code=sha(f.R/'code/train.py'),
        arms='D SH domain, 960 RGB / 480 geometry. H15 unchanged state. No point edits or teacher.',
        plan=PLAN,parent=str(BASE),held_frames=39,cache_verified=len(manifest),free_bytes=shutil.disk_usage(ROOT).free,
        tested=['six compiled entry points and no-GPU guard','35001 rejection','missing gate and replay parent rejection',
          'training target isolation','native no-densify/no-reset including 18000 and 30000','position LR clamp at 30000'],
        schedule='Independent from old config iterations=10000. Generic densification, opacity reset and SGCM end before step 15000. No LR retiming.',
        risks=['GPU smoke and CPU/GPU repeated state validation pending. Use one GPU session. Existing stage directories are never overwritten.',
               'Permanent and rolling checkpoints, restore probes and evaluation PNGs remain on SSD. Check space before each stage.',
               'Evaluation is native uncalibrated RGB PSNR and deletion plumbing only. Calibrated consistency, LiDAR and edit checks are separate.'],
        pending=['Real 600 CUDA-second smoke, checkpoint at 15100, independent cold replay to 15111, native 9-view evaluation and deletion',
                 'Formal 20000, 25000, 30000, 35000 stages with 117-view evaluation each. Archive closed checkpoints separately.'],
        training_updates=0,gpu_forwards=0)
    save(CPU,report)
    print('CPU_PASS',pins)
if __name__=='__main__':
    assert __debug__
    args=sys.argv[1:]
    if args==['preflight']:preflight()
    elif len(args)==2 and args[0]=='gpu':execute(args[1])
    elif len(args)==3 and args[0]=='child':child(*args[1:])
    else:raise SystemExit('No default action')
