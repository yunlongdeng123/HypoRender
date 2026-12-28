"""Execute fresh 2K + 5K on demand. Engineering and formal paths never share a checkpoint."""
from initlib import *
from collections import Counter
import statistics, datetime

DRAW=('step','raw','camera_name','observation_id','pose_timestamp','time_shift')
DENSITY=('static_points','dynamic_points')
SGCM=('pruned','cloned','split_parents','points_before','points_after')

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def values(v,keys):return [v[k] for k in keys]
def trace(t):return [values(v,DRAW) for v in t]
def avg(v):return statistics.fmean(v)
def dsha(t):
    return digest(json.dumps([values(v,('step','raw','camera_name','time_shift')) for v in t]).encode())

def audit_steps(tag,seq,end,protocol):
    method,phase,until,anchor,shared=OPS[tag]
    start=0 if not anchor else (600 if tag=='replay' else 2000)
    last=end['step']
    assert last==until or (tag=='test_SH' and until<last<=12000)
    assert end['method']==method and end['status']=='TRAIN_CHECKPOINT_COMPLETE' and end['phase']==phase
    assert [v['step'] for v in seq]==list(range(start+1,last+1))
    assert protocol['start_step']==start and protocol['stop_step']==until and protocol['method']==method
    assert protocol['phase']==phase and protocol['shadow_geometry']=='R'
    assert protocol['shadow_objective']==('domain' if shared else 'legacy')
    assert protocol['protocol_sha256']==sha(R/'protocol.json')
    assert protocol['shadow_evidence_sha256']==sha(R/'evidence/shadow_evidence.json')
    cnt=end['counters']
    assert cnt['optimizer_updates']==last and cnt['smoke']==(phase in ('smoke','replay'))
    assert not end['origin']['pretrained_C_parameters_used']
    if shared:assert end['origin']['shared_updates']==2000
    assert end['training_cuda_event_seconds']==seq[-1]['training_cuda_event_seconds']>0
    assert all(0<=r['raw']<=198 and r['raw']%5!=4 and r['camera_name'] in CAMS for r in seq)
    assert all(r['memory_peak_mib']>0 and math.isfinite(r['loss']) and r['iteration_cuda_event_seconds']>0 for r in seq)
    active=Counter()
    for row in seq:
        assert row['shadow_active']==(shared and (tag=='test_SH' or row['step']>=4000))
        assert row['active_transfer_slots']==0 and row['shadow_objective']==protocol['shadow_objective']
        stat=row['stats']
        assert ('road_added_pixels' in stat)==(row['camera_name']!=CAMS[0])
        assert ('surface_arm' in stat)==('median_target' in stat)==(row['camera_name']==CAMS[2])
        if 'surface_arm' in stat:
            assert stat['surface_arm']=='D' and 'opacity_excluded_l2' not in stat
            assert stat.get('surface_free_loss',0)==0
        for k in ('surface_loss','surface_opacity_grad_l2','median_depth','road_added_l1'):
            val=stat.get(k,0)
            assert math.isfinite(val)
            active[k]+=val>0
    observations=len({r['observation_id'] for r in seq})
    if tag in ('test_R','formal_R','formal_SH'):
        assert observations==480 and cnt['deletion_forwards'] and cnt['densification_events']
        assert active['surface_loss']>20 and active['surface_opacity_grad_l2']>0
        assert active['road_added_l1']>0 and active['median_depth']>20
    return dict(tag=tag,first=start+1,last=last,updates=len(seq),draws=dsha(seq),observations=observations,
        cameras=dict(Counter(v['camera_name'] for v in seq)),cuda_s=end['training_cuda_event_seconds'],
        peak_mib=max(v['memory_peak_mib'] for v in seq),loss_last100=avg(r['loss'] for r in seq[-100:]),
        active_steps=dict(active),counters=cnt,final_points=values(seq[-1],DENSITY),checkpoint=end['checkpoint'])

def stage(root,tag):
    out=root/tag
    method,phase,goal,anchor,shared=OPS[tag]
    seq=rows(out/'steps.jsonl')
    end=read(out/'finished.json')
    record=audit_steps(tag,seq,end,read(out/'effective_protocol.json'))
    check=Path(end['checkpoint'])
    assert check==out/f"complete_{end['step']:06d}.pt"
    record['sha256']=verify(check,method,end['step'])['sha256']
    assert read(out/'transform.json')['float32_equal']
    if anchor:
        assert not (out/'init_applied.json').exists() and not (out/'capture_box_initialization.json').exists()
        restore=read(out/'restore.json')
        assert restore['exact']==(not shared) and restore['tensors']>0
        assert restore['parent']==sha(root/anchor) and restore['probe']==sha(out/'restore_probe_complete.pt')
        record['restored']=restore
    else:
        m=read(out/'init_applied.json')
        assert m['source']=='GPU_NATIVE_STEP_0' and m['plan_sha']==sha(PLAN)
        assert m['changed']==m['selected']==232 and m['changed_groups']==['scaling']
        assert m['before_parameters']==read(out/'capture_box_initialization.json')['retained_parameter_sha256']
        assert m['rng_equal'] and m['lineage_equal'] and m['unselected_scales_bitwise_equal']
        assert m['parameter_identity_retained'] and not m['optimizer_updates']
        assert m['probe']['uid']==394304 and abs(m['probe']['after_m']-.0774441659450531)<1.e-6
        record['seed']={k:v for k,v in m.items() if k not in ('uid','before_m','after_m')}
    save(out/'audit.json',record)
    return record,seq

def cold_export(root,tag,record):
    out=root/tag
    m=read(out/'manifest.json')
    smoke=tag=='preview'
    assert m['smoke']==smoke and m['name']=='D' and m['step']==record['last'] and m['checkpoint']==record['sha256']
    assert read(out/'transform.json')['float32_equal']
    raw=[39,44,49,79,119,184] if smoke else list(range(4,199,5))
    assert [(r['raw'],r['camera']) for r in m['views']]==[(i,c) for i in raw for c in CAMS]
    deleted=0
    for r in m['views']:
        name=f"{r['raw']:03d}_{r['camera']}.png"
        assert r['held'] and r['output']['file']==name and math.isfinite(r['output']['valid_psnr'])
        assert sha(out/'pred'/name)==r['output']['sha256']
        if 'delete_a3' in r:
            assert sha(out/'delete'/name)==r['delete_a3']['sha256']
            deleted+=1
    assert deleted==(0 if smoke else 12)
    probe,=[r for r in m['views'] if 'delete_a9' in r]
    assert probe['delete_a9']>0 and probe['composition_mae']<1.e-4 and probe['raw']==119
    return dict(views=len(m['views']),sha=sha(out/'manifest.json'),psnr=m['mean_valid_psnr'],probe=probe,
                deleted_a3_views=deleted,checkpoint=m['checkpoint'])

def compare(root,t,out=None):
    # Pair by optimization step. Equality with the archived run is an observation, not a gate.
    tags=('formal_R','formal_SH')
    old=sum((rows(BASE/tag/'steps.jsonl') for tag in tags),[])
    assert len(old)==len(t)==5000
    detail=[]
    def first(rows):return next(iter(rows),None)
    for x,y in zip(old,t):
        assert x['step']==y['step']
        changed=[k for k in DRAW+DENSITY if x[k]!=y[k]]
        d={'step':x['step'],'different':changed,'new_minus_old_loss':y['loss']-x['loss']}
        for key,v in [('D',x),('trial',y)]:
            d[key]=dict(draw=values(v,DRAW[1:]),loss=v['loss'],points=values(v,DENSITY),
                road=v['stats'].get('road_added_pixels'),surface=v['stats'].get('median_target'))
        detail.append(d)
    def summary(items):
        draw=[v['step'] for v in items if any(k in DRAW for k in v['different'])]
        counts=[v['step'] for v in items if any(k in DENSITY for k in v['different'])]
        return dict(n=len(items),draw_differences=len(draw),first_draw_difference=first(draw),
            topology_count_differences=len(counts),first_topology_count_difference=first(counts),
            target_count_differences={k:sum(v['D'][k]!=v['trial'][k] for v in items) for k in ('road','surface')},
            mean_last100={k:avg(v[k]['loss'] for v in items[-100:]) for k in ('D','trial')},
            loss_delta_mean=avg(v['new_minus_old_loss'] for v in items),
            loss_delta_abs_max=max(abs(v['new_minus_old_loss']) for v in items),final=items[-1])
    def density(base):
        return {v['step']:values(v,SGCM) for tag in tags for v in rows(base/tag/'sgcm.jsonl')}
    before,after=density(BASE),density(root)
    events=[dict(step=s,D=before.get(s),trial=after.get(s)) for s in sorted(set(before)|set(after))]
    change=[e['step'] for e in events if e['D']!=e['trial']]
    report=dict(sample_keys=DRAW[1:],point_count_keys=DENSITY,sgcm_keys=SGCM,
        D_draws=dsha(old),trial_draws=dsha(t),full=summary(detail),prefix=summary(detail[:2000]),
        secondary=summary(detail[2000:]),sgcm=dict(first=first(change),different=len(change),total=len(events)),
        interpretation='Step-aligned training losses and counts. Compare paired views separately if draws diverge. Matching counts do not imply identical particles.')
    if out:
        save(out/'per_step.json',detail)
        save(out/'sgcm_pairs.json',events)
        report.update(steps_sha=sha(out/'per_step.json'),sgcm_sha=sha(out/'sgcm_pairs.json'))
        save(out/'differences.json',report)
    return report

def account(root):
    entries=[read(p) for p in sorted((root/'time').glob('*.json'))]
    sums={}
    for category in ('smoke','replay','formal','evaluation'):
        legs=[e for e in entries if e['category']==category]
        sums[category]=dict(wall_s=sum(e['wall_s'] for e in legs),updates=sum(e['updates'] for e in legs),
            training_cuda_s=sum(e['cuda_s'] for e in legs))
    save(root/'timing.json',dict(totals=sums,legs=entries,scope='Child wall includes load, checkpoint I/O and restore. CUDA seconds refer to training iterations.'))
    return sums

def child(root,fd,tag):
    assert not (root/tag).exists() and shutil.disk_usage(G).free>=2*2**30
    env=dict(os.environ,S1_INIT_LOCK=str(fd),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    if tag in ('formal_R','formal_SH','holdout'):gate(root)
    category={'replay':'replay','preview':'evaluation','holdout':'evaluation'}.get(tag,'formal' if tag.startswith('formal') else 'smoke')
    cmd=[str(T),'-Bu',str(A/'train_stage.py'),root.parent.name,tag]
    begin=time.monotonic()
    print(now(),'START',tag,flush=True)
    status=None
    try:
        with (root/(tag+'.log')).open('xb') as f:
            status=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=A,pass_fds=(fd,),env=env)
        if status:raise RuntimeError(f"{tag} returned {status}, see {root}/{tag}.log")
    finally:
        log=root/tag/'steps.jsonl'
        seq=rows(log) if log.exists() else []
        save(root/'time'/(tag+'.json'),dict(tag=tag,category=category,status=status,wall_s=time.monotonic()-begin,
            updates=len(seq),cuda_s=seq[-1]['training_cuda_event_seconds'] if seq else 0.))
        account(root)
    print(now(),'END',tag,flush=True)
    if tag not in OPS:return
    # Only link byte-identical, closed files in this attempt. Never link to D.
    for key in ('frozen_training_witnesses.pt','training_confidence.pt'):
        p,q=root/tag/key,root/'test_R'/key
        if p!=q and p.is_file() and q.is_file() and sha(p)==sha(q):
            assert not p.is_symlink() and not q.is_symlink() and p.stat().st_nlink==1
            tmp=p.with_suffix('.link')
            os.link(q,tmp)
            os.replace(tmp,p)
    return stage(root,tag)

def smoke(root,fd):
    a,t=child(root,fd,'test_R')
    for step in (600,611,1200):
        verify(root/'test_R'/f'complete_{step:06d}.pt','R',step)
    r,replay=child(root,fd,'replay')
    assert len(replay)==11 and trace(t[600:611])==trace(replay)
    drift=max(abs(x['loss']-y['loss']) for x,y in zip(t[600:611],replay))
    assert drift<=.002 and r['restored']['exact']
    b,more=child(root,fd,'test_SH')
    assert b['cuda_s']+a['cuda_s']>=600 and more[-1]['shadow_active']
    child(root,fd,'preview')
    preview=cold_export(root,'preview',b)
    checks={}
    for tag in ['test_R','replay','test_SH','preview']:
        for p in (root/tag).iterdir():
            if p.is_file() and (p.suffix in ('.json','.jsonl') or p.name.startswith(('complete_','restore_probe'))):
                checks[str(p.relative_to(root))]=sha(p)
    assert binding()==read(root/'binding.json')
    save(root/'passed.json',dict(binding=binding(),cuda_s=a['cuda_s']+b['cuda_s'],loss_max_abs=drift,
        full_restore=r['restored'],preview=preview,transition_step=b['last'],replay_n=len(replay),
        engineering=[a,r,b],timing=account(root),checks=checks,completed=now()))
    print(now(),'SMOKE PASS',gate(root),flush=True)

def formal(root,fd):
    token=gate(root)
    assert binding()==read(root/'binding.json')
    a,t=child(root,fd,'formal_R')
    b,more=child(root,fd,'formal_SH')
    seq=t+more
    assert len(seq)==5000 and b['restored']['parent']==a['sha256']
    delta=compare(root,seq,root)
    child(root,fd,'holdout')
    evaluation=cold_export(root,'holdout',b)
    assert token==gate(root) and binding()==read(root/'binding.json')
    costs=account(root)
    assert costs['formal']['updates']==5000
    result=dict(status='TRAINING_AND_COLD_EXPORT_VERIFIED',name='D_sigma_only',gate=token,
        first=a,second=b,checkpoint=b['checkpoint'],sha256=b['sha256'],draws=dsha(seq),evaluation=evaluation,
        training_updates=5000,formal_cuda=a['cuda_s']+b['cuda_s'],timing=costs,comparison=delta,
        prefix_engineering_draws_equal=trace(t)==trace(rows(root/'test_R/steps.jsonl')),finished_utc=now())
    save(root/'complete.json',result)
    print(now(),'FORMAL PASS',result['sha256'],flush=True)

def execute(name,mode):
    assert mode in ('smoke','all','formal') and os.environ.get('S1_INIT_ACTION')==mode
    root=job(name)
    assert shutil.disk_usage(G).free>=(8 if mode!='formal' else 4)*2**30
    with LOCK.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=binding()
        if mode!='formal':
            root.parent.mkdir(exist_ok=False)
            save(root/'binding.json',info)
            smoke(root,slot.fileno())
        if mode!='smoke':
            assert not (root/'formal_R').exists() and not (root/'complete.json').exists()
            formal(root,slot.fileno())

if __name__=='__main__':execute(*sys.argv[1:])
