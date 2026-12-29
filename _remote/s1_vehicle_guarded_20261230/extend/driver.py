"""Pinned V05 continuation. Never transfer an engineering checkpoint to a formal chain.

--check                          CPU routing, capture assets and pinned runtime
--plan                           CPU resource and V05 preflight
low 10000                        600 CUDA seconds plus exact replay, then formal V10
high 15000 20000 25000           high resolution gate then 5K stages, same boot
--verify 10000                   CPU full hash audit of exported observations
--archive low 10000              cardless archive, retain milestones on SSD
"""
import ast,fcntl,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path

if not __debug__:
    raise RuntimeError('Python assertions required')
sys.dont_write_bytecode=True
A=Path(__file__).resolve().parent
B=A.parent
OLD=B.parent/'s1_h35_20261227'
E=B.parent/'s1_vehicle_timing_20261229'/'early'
HI=B.parent/'s1_d_hires_20261227'
sys.path[:0]=[str(E),str(B)]
Z=OLD/'scale_z'
HIST=Z/'driver_z.py'
CAP=Z/'views/capture.py'
PINS={
    HIST:'7da6098d5228f4265239dd753d99074b9dfcb5c58d0763fac1ba27c94ca91e3d',
    CAP:'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04',
    Z/'views/bindings.py':'333d7c2627e55ca577ff3ac557a9f7cad0938451dc37e5d2b287ebebb4c6d51b',
    OLD/'archive.py':'3e0090ca873dbcb769bf6e0b68ceea42142ad14f63117e21103c44bb02942476',
    Z/'train_z.py':'b09d4e5c9f419e8d792966172a7f57d8dc0afdc4abbabb5df4071945ea3792eb',
}
for p,digest in PINS.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,p
sys.path.insert(0,str(OLD))
import archive as vault
from archive import sha,read,save,boot
assert Path(vault.__file__)==OLD/'archive.py'
W=vault.J.parent
PLAN=vault.J/'coord/D/build.json'
J=W/B.name
vault.J=J
def disk():return vault.mount().parent/B.name
vault.disk=disk
ROOT=J/'scale_z'
BASE=J/'V05/job'
SEED=BASE/'formal_SH/complete_005000.pt'
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
SLOT=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
FORMAL=(10000,15000,20000,25000)
MODES=('low','high')
ENGINE=None
def place(tag):
    if str(tag).isdigit():
        assert str(int(tag))==str(tag) and int(tag) in FORMAL
        return ROOT/str(tag)
    assert tag in [m+'_'+kind for m in MODES for kind in ('smoke','replay')]
    return ENGINE/tag

def evaluation(folder):
    if folder.name.isdigit():
        assert folder==place(folder.name)
        return J/'score'/('V%02d'%(int(folder.name)//1000))
    return folder/'eval'

def inherit():
    # Compile only the frozen GPU, exact replay and cold evidence rules.
    text=HIST.read_text()
    names={'time_stamp','stable','progress','launch','checkpoint','check_eval','approved','validate_gate','exercise'}
    used=set()
    for fn in ast.parse(text).body:
        if not isinstance(fn,ast.FunctionDef) or fn.name not in names:continue
        src=ast.get_source_segment(text,fn)
        if fn.name=='checkpoint':
            src=src.replace('ROOT/str(tag)','place(tag)')
        if fn.name=='check_eval':
            src=src.replace("folder/'eval/","evaluation(folder)/'").replace("J/'coord/D/build.json'",'PLAN')
        if fn.name in ('validate_gate','exercise'):
            src=src.replace('ROOT/','ENGINE/')
        exec(compile(src,str(HIST),'exec'),globals())
        used.add(fn.name)
    assert used==names
inherit()

def files():
    cpu=read(A/'train_z_cpu.json')
    assert cpu['status']=='CPU_PASS' and cpu['seed']==str(SEED)
    assert cpu['sources']['child']==sha(A/'child.py')
    assert cpu['sources']['upstream']==sha(Z/'train_z.py')
    assert cpu['sources']['position_lr']==sha(B/'position_lr.py')=='b4840c839142bfc2ef234d159f7be6db86790e06682793c6014c00822c68a9a5'
    assert cpu['sources']['staged']==sha(B/'staged.py')
    assert cpu['sources']['actor_scale']==sha(B/'actor_scale.py')
    assert cpu['sources']['build']==sha(PLAN)
    assert sha(B/'frozen.json')==sha(J/'ready.json')
    extra=read(J/'ready.json')['pins']['extra']
    for name in ('position_lr.py','actor_scale.py','staged.py'):
        assert extra[str(B/name)]==sha(B/name),name
    local=[A/'driver.py',A/'child.py',A/'train_z_cpu.json',B/'position_lr.py',B/'actor_scale.py',B/'staged.py',B/'frozen.json']
    assert cpu['arm']=='B6-guarded' and cpu['first_960']==500 and cpu['lineage']
    assert cpu['rgb']==[960,640] and cpu['geometry']==[480,320]
    touched=dict(early_sha=E/'early_rgb.py',lineage_sha=E/'lineage.py',prune_proxy_sha=E/'prune_proxy.py',
                 design=E.parent/'design.json',grid_audit=B/'grid_audit.py')
    hi_receipt=HI/'records/rgb_check.json'
    manifest=Path(read(hi_receipt)['cache'])/'manifest.json'
    for k,p in touched.items():assert cpu['sources'][k]==sha(p),p
    assert cpu['sources']['rgb']==sha(hi_receipt) and cpu['sources']['manifest']==sha(manifest)
    for p in [*touched.values(),HI/'dual.py',HI/'native_rgb.py',hi_receipt,manifest]:
        assert extra[str(p)]==sha(p),p
    for name,digest in cpu['sources']['growth'].items():
        assert sha(B/name)==digest==extra[str(B/name)]
        local.append(B/name)
    local.extend([*touched.values(),HI/'dual.py',HI/'native_rgb.py',hi_receipt])
    assert all(sha(p)==h for p,h in PINS.items())
    return {str(p):sha(p) for p in [*local,*PINS]}

def seal():
    src=files()
    seed=read(BASE/'complete.json')
    assert seed['name']=='V05' and seed['status']=='TRAINING_AND_COLD_EXPORT_VERIFIED'
    assert seed['training_updates']==5000 and seed['gate']==sha(J/'test/job/passed.json')
    meta=read(SEED.with_suffix('.pt.json'))
    assert seed['sha256']==meta['sha256'] and meta['step']==5000
    assert SEED.stat().st_size==meta['bytes'] and Path(seed['checkpoint'])==SEED
    # Reuse the untouched initial scales and bind the original V05 source to the
    # formal R to SH transition. The RGB and observation hooks remain active.
    assert meta['origin']['source']==str(BASE/'formal_R/complete_002000.pt')
    assert meta['origin']['sha256']==seed['first']['sha256']==seed['second']['restored']['parent']
    assert seed['second']['sha256']==seed['sha256']
    receipt=BASE/'formal_R/init_applied.json'
    init=read(receipt)
    assert seed['changes']['init']==sha(receipt)
    assert not (BASE/'formal_R/actor_scale.json').exists()
    assert not (SEED.parent/'actor_scale.json').exists()
    for part in ('formal_R','formal_SH'):
        marker=read(BASE/part/'intervention.json')
        assert marker['code']==sha(B/'position_lr.py') and marker['branch']=='V05'
        assert marker['arm']=='B6-guarded' and marker['actor_knn']==False and marker['staged_sha']==sha(B/'staged.py')
        assert marker['early_sha']==sha(E/'early_rgb.py') and marker['lineage_sha']==sha(E/'lineage.py')
        assert marker['prune_proxy_sha']==sha(E/'prune_proxy.py') and marker['first_960']==500
        assert marker['scale_code']==sha(B/'actor_scale.py') and marker['binding']==sha(BASE/'binding.json')
    manifest=J/'score/V05/manifest.json'
    v=read(manifest)
    assert v['status']=='PASS' and v['views']==117 and v['step']==5000
    assert v['checkpoint']==seed['sha256'] and not v['optimizer_updates']
    for name in ('frozen_training_witnesses.pt','training_confidence.pt'):
        tbl=SEED.parent/name
        assert tbl.is_file() and not tbl.is_symlink() and tbl.stat().st_dev==(J/'ready.json').stat().st_dev
    return dict(files=src,seed=seed['sha256'],world=sha(PLAN),
                seed_receipt=sha(BASE/'complete.json'),initialization_receipt=sha(receipt),export=sha(manifest))

def pass_lr(folder,m):
    code=sha(B/'position_lr.py')
    r=folder/'run'
    for file,step in [('lr_parent.json',m['first']-1),('lr_end.json',m['last'])]:
        proof=read(r/file)
        assert proof['step']==step and proof['source']==code
        assert math.isclose(proof['lr'],proof['expected'],rel_tol=1e-10)
    rows=[json.loads(x) for x in (r/'lr.jsonl').read_text().splitlines()]
    assert rows[0]['step']==m['first']
    if m['kind']=='formal':assert rows[-1]['step']==m['last']
    assert all(0<row['actual']<row['base'] for row in rows)
    return sha(r/'lr.jsonl')

def verified(folder,m,parent,mode,kind,end):
    r=folder/'run'
    assert m['kind']==kind and m['mode']==mode and m['status']=='Z_TRAIN_COMPLETE'
    assert Path(m['checkpoint'])==r/f"complete_{m['last']:06d}.pt"
    p=read(parent.with_suffix('.pt.json'))
    assert m['parent']==p['sha256'] and m['first']==p['step']+1 and m['last']>=end
    assert (kind=='smoke' and m['cuda_s']>=600) or (kind!='smoke' and end==m['last'])
    assert m['sha256']==read(Path(m['checkpoint']).with_suffix('.pt.json'))['sha256']
    orig=read(r/'roundtrip.json')
    assert orig['parent']==m['parent'] and orig['equal']['tensors']>0 and orig['equal']['arrays']>0
    assert orig['equal']['exact'] and not orig['equal']['exclusions']
    assert orig['rgb']==[960,640] and orig['geometry']==[480,320]
    assert sha(r/'steps.jsonl')==m['log'] and sha(r/'roundtrip.json')==m['restore']
    events=[json.loads(l) for l in (r/'steps.jsonl').read_text().splitlines()]
    assert len(events)==m['updates'] and all(math.isfinite(e['loss']) for e in events)
    if m['first']>15000:
        previous=read(parent.parent/'verified_z.json')
        assert previous['topology_after_15k']==m['topology_after_15k']
        assert previous['counters']['densification_events']==m['counters']['densification_events']
    import sys
    sys.path.insert(0,str(B))
    import staged
    assert Path(staged.__file__).resolve()==B/'staged.py'
    rows=[json.loads(l) for l in (r/'capacity.jsonl').read_text().splitlines()]
    assert rows[0]['step']==m['first'] and rows[0]['before']==orig['dynamic_points']
    previous=rows[0]['before']
    for e in rows:
        assert e['cap']==staged.cap(e['step']) and e['before']==previous
        assert e['event']==staged.event_due(e['step'],previous)
        assert e['after']<=e['cap']
        if not e['event']:assert e['after']==previous
        previous=e['after']
    assert all(e['dynamic_points']<=staged.cap(e['step']) for e in events)
    assert previous==events[-1]['dynamic_points']
    if m['first']==5001 and m['last']>=5100:
        assert any(e['step']==5100 and e['event'] for e in rows)
    from grid_audit import verify_leg
    verify_leg(r)
    return events

def free():return shutil.disk_usage(J).free
def reserve(mode,kind):
    # Include uncached confidence tables, live checkpoint, rolling overlap and cold export.
    return int(({'low':{'smoke':2.7,'replay':2.15,'formal':3.65},
                 'high':{'smoke':3.9,'replay':2.9,'formal':4.65}}[mode][kind])*2**30)

def budget(mode,kind):
    need=reserve('high',kind)
    if free()<need:
        progress(mode,'archive_pressure',kind=kind,free=free(),need=need)
        available=closed()
        for path in available:
            if free()>=need:break
            if not (path/'archive.json').exists():archive_closed(path)
    if free()<need:raise RuntimeError(f'SSD requires {need} bytes for {mode} {kind}, free {free()}')
    return need

def closed():
    out=sorted((ROOT/'engineering').glob('*/*_*/receipt.json'))
    eng=[p.parent for p in out if (p.parent.parent/(p.parent.name.split('_')[0]+'_passed.json')).is_file()]
    return eng+[place(step) for step in FORMAL if (place(step)/'receipt.json').is_file()]

def snapshots(folder,m):
    primary=Path(m['checkpoint'])
    r=folder/'run'
    assert primary.parent==r and read(primary.with_suffix('.pt.json'))['sha256']==m['sha256']
    others=sorted(q for q in r.glob('complete_*.pt') if q!=primary)
    return [primary,*others,r/'restore_probe_complete.pt',*sorted(r.glob('rolling/step_*.pt'))]

def archive_closed(folder):
    assert folder in closed() and folder.resolve()==folder and folder.is_relative_to(ROOT)
    m=read(folder/'receipt.json')
    mode,kind=m['mode'],m['kind']
    formal=kind=='formal'
    gate=Path(m['gate_path'])
    assert gate.is_relative_to(ROOT/'engineering') and gate.name==mode+'_passed.json'
    g=read(gate)
    assert g['hardware']==m['hardware'] and g['pins']==m['pins']
    if formal:
        assert gate.is_file() and m['gate']==sha(gate)
    else:
        assert gate.parent==folder.parent and g[kind]==sha(folder/'receipt.json')
    if kind!='smoke':assert check_eval(folder,m)==m['evaluation']
    assert m['lr']==pass_lr(folder,m)
    assert m['pins']==seal(), 'run bindings changed since training'
    results={}
    for path in snapshots(folder,m):
        release=not formal or path!=Path(m['checkpoint'])
        results[str(path.relative_to(J))]=vault.archive(path,canlink=release)
        print('CLOUD',folder.name,path.name,free(),flush=True)
    meta=disk()/'meta'/m['sha256']
    aux=[folder/'receipt.json',folder/'stage.json',BASE/'complete.json',J/'ready.json',gate,
         BASE/'binding.json',BASE/'formal_R/init_applied.json',BASE/'formal_R/intervention.json',BASE/'formal_SH/intervention.json',
         *[Path(src) for src in m['pins']['files']]]
    r=folder/'run'
    aux+=[r/x for x in ('roundtrip.json','finished.json','verified_z.json','steps.jsonl','transform.json','request_z.json',
         'confidence_receipt.json','effective_protocol.json','loaded_protocol.json','observed_witnesses.json',
         'capacity.jsonl','lr.jsonl','lr_parent.json','lr_end.json')]
    if (r/'topology.jsonl').is_file():aux.append(r/'topology.jsonl')
    aux.extend([r/'hires.json', r/'growth_binding.json'])
    aux.extend(sorted((r/'lineage').glob('B6_*.npz')))
    if kind!='smoke':aux.extend([evaluation(folder)/key for key in ('manifest.json','result.json')])
    for path in aux:
        name=str(path.relative_to(J)) if path.is_relative_to(J) else 'code/'+str(path.relative_to(B.parent))
        results[name]=vault.put(path,meta/name)
    save(folder/'archive.json',dict(sha=m['sha256'],files=results,free=free(),completed=time_stamp()))
    print('ARCHIVE_PASS',folder,free(),flush=True)

def record_training(folder,tag,kind,mode,parent,end,hardware,pins,started,start):
    r=folder/'run'
    m=read(r/'verified_z.json')
    events=verified(folder,m,parent,mode,kind,end)
    gate=ENGINE/(mode+'_passed.json')
    result=dict(m,controller=sha(__file__),child_record=sha(r/'verified_z.json'),started=started,
                hardware=hardware,pins=pins,gate_path=str(gate),lr=pass_lr(folder,m),
                train_wall_s=time.monotonic()-start,peak=max(t['memory_peak_mib'] for t in events))
    if kind=='formal':
        if mode=='low':
            # Match B0's formal 5K-10K draw sequence. Log any divergence independently
            # of model quality and keep all exported views for paired diagnostics.
            b0='bd4b098c3fbae110e3e7cd71249fb7dd1a8660f7dffecaf61134747d14c952f1'
            result['B0_draws']=dict(reference=b0,equal=m['draws']==b0)
        validate_gate(mode,pins,hardware)
        result['gate']=sha(gate)
    save(folder/'stage.json',result)
    return result,events

def cold(fd,tag,folder,result):
    if result['kind']=='smoke':return
    out=evaluation(folder)
    assert out.parent.resolve()==out.parent and out.is_relative_to(J)
    assert not out.is_symlink() and (not out.exists() or out.is_dir())
    assert sha(Path(result['checkpoint']))==result['sha256']
    if out.exists() and not (out/'manifest.json').is_file() and any(out.iterdir()):
        # Keep an interrupted cold export under a unique name, never touch a completed one.
        backup=out.with_name(out.name+'.interrupted.'+str(time.time_ns()))
        assert not backup.exists()
        os.rename(out,backup)
    progress(tag,'cold_eval',dest=str(out))
    log=folder/'capture.log'
    if log.exists():log=folder/('capture.'+str(time.time_ns())+'.log')
    launch(fd,[CAP,'--tag',tag,'--checkpoint',Path(result['checkpoint']),'--out',out],log)
    result['evaluation']=check_eval(folder,result)

def train(fd,tag,kind,mode,parent,end,hardware,pins):
    folder=place(tag)
    assert stable()==hardware and seal()==pins
    assert parent.is_file() and not parent.is_symlink()
    start=time.monotonic()
    if (folder/'stage.json').is_file():
        # Exact completed training with interrupted evaluation, no more optimizer steps.
        result=read(folder/'stage.json')
        assert result['hardware']==hardware and result['pins']==pins
        assert result['child_record']==sha(folder/'run/verified_z.json')
        events=verified(folder,result,parent,mode,kind,end)
        assert pass_lr(folder,result)==result['lr']
        if (folder/'receipt.json').exists():
            prior=read(folder/'receipt.json')
            assert all(prior[k]==v for k,v in result.items())
            if kind!='smoke':assert check_eval(folder,prior)==prior['evaluation']
            return prior,events
        carried=result['train_wall_s']
    else:
        budget(mode,kind)
        folder.mkdir()
        started=time_stamp()
        progress(tag,'train',kind=kind,mode=mode,parent=str(parent),end=end,free=free())
        launch(fd,[A/'child.py','--parent',parent,'--out',folder/'run','--kind',kind,
                   '--mode',mode,'--until',end],folder/'train.log')
        result,events=record_training(folder,tag,kind,mode,parent,end,hardware,pins,started,start)
        carried=0
    cold(fd,tag,folder,result)
    assert stable()==hardware and seal()==pins
    result.update(total_wall_s=carried+time.monotonic()-start,finished=time_stamp())
    save(folder/'receipt.json',result)
    if kind=='smoke' and free()<reserve('high','replay'):
        # Replay cut must remain local. Other completed engineering states can go cold.
        cut=checkpoint(tag,result['first']-1+100)
        for path in snapshots(folder,result):
            if free()>=reserve('high','replay'):break
            if path!=cut and not path.is_symlink():vault.archive(path,canlink=True)
    return result,events

def verified_cpu(steps):
    for step in steps:
        folder=place(step)
        v=read(folder/'receipt.json')
        assert v['kind']=='formal' and v['last']==int(step)
        assert v['evaluation']==check_eval(folder,v) and v['lr']==pass_lr(folder,v)
        assert sha(approved(int(step)))==v['sha256']
        subprocess.run([str(T),'-Bu',str(CAP),'--tag',str(step),'--out',str(evaluation(folder)),'--verify'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)

def check():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import child
    child_ns=child.bind()
    assert child_ns['sources']()==read(A/'train_z_cpu.json')['sources']
    assert files()
    assert child_ns['SEED']==SEED and child_ns['CPU']==A/'train_z_cpu.json'
    assert child_ns['rc'].base.LOCK==SLOT
    for step in FORMAL:
        assert evaluation(place(step))==J/'score'/('V%02d'%(step//1000))
        assert checkpoint(step,step)==ROOT/str(step)/'run'/f'complete_{step:06d}.pt'
    assert approved(5000)==SEED
    assert ROOT==J/'scale_z' and J.name=='s1_vehicle_guarded_20261230'
    assert disk().name==J.name
    subprocess.run([str(T),'-Bu',str(CAP),'--check'],check=True)
    print('CPU_ROUTING_PASS',sha(A/'driver.py'),dict(root=str(ROOT),seed=str(SEED),free=free()))

def process(args):
    global ENGINE
    assert args
    if args==['--check']:return check()
    if args==['--plan']:
        print('READY',seal()['seed'],free(),disk())
        return
    if args[0]=='--verify' and len(args)>1:return verified_cpu(args[1:])
    assert J.is_dir() and J.resolve()==J
    assert (J/'score').is_dir() and (J/'score').resolve()==J/'score'
    if args[0]=='--archive' and len(args)>1:
        with (ROOT/'archive.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for arg in args[1:]:
                assert arg in [*MODES,*map(str,FORMAL)]
                found=[p for p in closed() if p.name==arg or p.name.startswith(arg+'_')]
                assert found,arg
                for path in found:archive_closed(path)
        return
    assert all(t in [*MODES,*map(str,FORMAL)] for t in args)
    assert os.environ.get('S1_BOOT')==boot()
    assert Path('/dev/nvidia0').is_char_device()
    maxmem=Path('/sys/fs/cgroup/memory.max').read_text().strip()
    assert maxmem=='max' or int(maxmem)>=30_000_000_000
    assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits']))>=23500
    with SLOT.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hw=stable()
        pins=seal()
        assert sha(SEED)==pins['seed']
        key=hashlib.sha256(json.dumps([hw,pins],sort_keys=True).encode()).hexdigest()[:24]
        ENGINE=ROOT/'engineering'/key
        assert ENGINE.resolve()==ENGINE
        ENGINE.mkdir(exist_ok=True,parents=True)
        with (ROOT/'archive.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for tag in args:
                assert not (J/'PAUSE_AFTER_STAGE').exists()
                if tag in MODES:
                    if not (ENGINE/(tag+'_passed.json')).exists():
                        exercise(slot.fileno(),tag,pins,hw)
                    validate_gate(tag,pins,hw)
                else:
                    goal=int(tag)
                    mode='low' if goal==10000 else 'high'
                    validate_gate(mode,pins,hw)
                    parent=approved(goal-5000)
                    result,_=train(slot.fileno(),tag,'formal',mode,parent,goal,hw,pins)
                    progress(tag,'verified',sha=result['sha256'],updates=result['updates'],free=free())
            progress(args[-1],'queue_complete')
if __name__=='__main__':
    process(sys.argv[1:])
