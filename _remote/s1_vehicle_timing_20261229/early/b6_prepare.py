"""Rebuild U05, the B6 arm, in a fresh independent directory. No training or checkpoint I/O.

Run from early/ with Python 3.10+. Requires the P05 generated source tree, but
no P05 optimizer state. Keep U05 and U10 on one unchanged method and calendar.
"""
import hashlib,json,os,sys,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent
P=E.parents[1]/'s1_vehicle_staged_20261229'
U=P.parent/'s1_vehicle_b6_20261229'
J=Path('/root/autodl-tmp/_wsjob')/U.name
A=E.parent/'staged'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
assert __debug__ and sha(A/'prepare.py')=='7187df4c7c6647cb676ce98955d5161acc8ee0c2e891339bd069f4ce694543e6'
sys.dont_write_bytecode=True
sys.path.insert(0,str(A))
from prepare import edit
TEMPLATES='position_lr.py actor_scale.py staged.py design.json launch.py preflight.py score/bridge.py score/cpu.sh score/summary.py score/dual.py score/fixed_pair.py eval_lr.py whole.py rescue_road.py stage_geometry.py overlap.py screen.py receipt.py queue.sh seal.py post5.sh tail_actor.py'.split()
def verify_templates():
    manifest=''.join(sha(P/s)+'  '+s+'\n' for s in TEMPLATES)
    assert hashlib.sha256(manifest.encode()).hexdigest()=='0b6e1bfd1590c5e09b7a2e78225d4e57732238fdc2d21142de80b0b1a5a0cded'
    assert sha(E.parent/'design.json')=='51c050f9278d84be4f984360fdcc91906c824986d12bbb22e1571747f0aa64b9'
    assert sha(E/'early_rgb.py')=='d5922a6121d053e31df572fe3b7e91fde0377f6a8f96970340430f704523d2fb'
    assert sha(E/'lineage.py')=='18eb60c308948b2820f3bc4fdf4e1be0f891a38f20805620fa12813de490c206'
    assert sha(P/'records/P05.json')=='6ad2bfdec1de42c5133f1e552d2eeed193a2e6519086b65cf6a91377e0746180'
    assert sha(P/'records/P10.json')=='f3a0f01d996a5dd5d8838be32dcaf958db4b244e3b0114e8b14f44fac27a531e'
    assert sha(E/'early_rgb.py')==read(E/'cpu.json')['source']['early_rgb.py']
    assert sha(E/'lineage.py')==read(E/'lineage_cpu.json')['source']['lineage.py']
def source(s):
    assert s in TEMPLATES
    return (P/s).read_text().replace(P.name,U.name).replace('P05','U05').replace('P10','U10')
def render(name,text):
    p=U/name
    assert p.is_relative_to(U) and not p.is_symlink()
    if p.suffix=='.py':compile(text,str(p),'exec')
    if p.suffix=='.sh':subprocess.run(['bash','-n'],input=text.encode(),check=True)
    if p.suffix=='.json':json.loads(text)
    if p.exists() and p.read_bytes()==text.encode():return
    assert not any(x.exists() for x in (U/'frozen.json',J/'ready.json',J/'test/job',J/'U05/job'))
    p.parent.mkdir(exist_ok=True,parents=True)
    # Only this generator's U05 files are eligible before the first CPU freeze.
    assert p.is_relative_to(U) and (not p.exists() or p.stat().st_nlink==1)
    p.write_bytes(text.encode())
def make_design():
    d=read(P/'design.json')
    plan=read(E.parent/'design.json')
    assert d['method']==plan['arms']['B2']
    d.update(arm='B6',tag='U05',method=plan['arms']['B6'],paired_reference='B2',
             reference_sha256={'5000':read(P/'records/P05.json')['weights'],
              '10000':read(P/'records/P10.json')['checkpoints']['P10']['sha']},
             changes=['B2 method with 960x640 RGB from absolute step 500. All geometry remains 480x320.'],
             audit=['Per-step grid and gradient source','Per-event parent and child UID log',
                    'Read-only pre-cap pruning summary'])
    assert d['calendar']==plan['fixed']
    assert d['method']['first_960']==500 and d['method']['staged'] and not d['method']['actor_knn']
    assert d['method']['completed_960_before_600']==100
    return json.dumps(d,indent=2)+'\n'

def make_launch():
    s=source('launch.py')
    s=edit(s,'"""B2. Low position learning rate, staged growth from scratch."""',
             '"""B6. B2 training with an independent RGB switch at step 500."""')
    s=edit(s,"def pins():",'''E=B.parent/'s1_vehicle_timing_20261229'/'early'
HI=B.parent/'s1_d_hires_20261227'
P2=B.parent/'s1_vehicle_staged_20261229'
sys.path.insert(0,str(E))
from grid_audit import verify_leg,verify_grids
def bind_rgb(tr,out):
    import early_rgb,lineage,prune_proxy
    for mod in (early_rgb,lineage,prune_proxy):
        assert Path(mod.__file__).resolve()==E/(mod.__name__+'.py')
    early_rgb.install(tr,'B6')
    lineage.install(tr,'B6',out)
    assert tr.dual is tr._timing_rgb and tr.dual.first==500 and tr.dual.arm=='B6'
    assert tr.native.densify._uid_ledger and tr.native.densify._staged
    assert set(('dual','routing_backward'))<=set(tr.main.__code__.co_names)
def pins():''')
    s=edit(s,"    meta=read(B/'design.json')['baseline_sha256']",'''    rgb=read(HI/'records/rgb_check.json')
    manifest=Path(rgb['cache'])/'manifest.json'
    assert rgb['status']=='VERIFIED' and rgb['source_py']==sha(HI/'native_rgb.py')
    assert sha(manifest)==rgb['manifest_sha256'] and (R/'inputs/image/image_0').samefile(rgb['legacy_source'])
    spec=read(B/'design.json')
    assert spec['arm']=='B6' and spec['source']==sha(E.parent/'design.json')
    assert spec['method']==read(E.parent/'design.json')['arms']['B6']
    assert spec['reference_sha256']['5000']==read(P2/'records/P05.json')['weights']
    assert spec['reference_sha256']['10000']==read(P2/'records/P10.json')['checkpoints']['P10']['sha']
    files.extend([E/'early_rgb.py',E/'lineage.py',E/'prune_proxy.py',E.parent/'design.json',
        HI/'dual.py',HI/'native_rgb.py',HI/'records/rgb_check.json',manifest,
        B/'grid_audit.py',B/'preflight.py',B/'receipt.py',B/'seal.py',B/'queue.sh',
        B/'eval_lr.py',B/'whole.py',B/'stage_geometry.py',B/'rescue_road.py',B/'overlap.py',B/'post5.sh',
        B/'screen.py',B/'tail_actor.py',P2/'records/P05.json',P2/'records/P10.json'])
    meta=spec['baseline_sha256']''')
    s=edit(s,'''            save(out/'intervention.json',dict(arm="B2",''',
              '''            bind_rgb(tr,out)
            save(out/'intervention.json',dict(arm="B6",early_sha=sha(E/'early_rgb.py'),lineage_sha=sha(E/'lineage.py'),prune_proxy_sha=sha(E/'prune_proxy.py'),first_960=500,''')
    s=edit(s,'    return token',"""    proof=verify_grids(smoke,('test_R','replay','test_SH'))
    if root!=smoke:assert read(J/'test/coverage.json')['grid']==proof
    return token""")
    s=edit(s,'dict(pass_sha=token,topology=cov,init=',"dict(pass_sha=token,topology=cov,grid=verify_grids(root,('test_R','replay','test_SH')),init=")
    s=edit(s,'stats=dict(init=verify_init(root,"formal_R")',"stats=dict(grid=verify_grids(root,('formal_R','formal_SH')),init=verify_init(root,\"formal_R\")")
    return s

GRID=r'''"""CPU post-step checks on B6. Requires only NumPy, plus the bound Python source files."""
from pathlib import Path
import hashlib,io,json,math
import numpy as np
import staged
B=Path(__file__).resolve().parent
E=B.parent/'s1_vehicle_timing_20261229'/'early'
assert __debug__ and Path(staged.__file__).resolve()==B/'staged.py'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def ledger(root,r,event,topo):
    s=r['stats']
    g=s['dynamic_grid_window']
    z=s['vehicle_lineage']
    i=r['step']
    assert z['step']==i and z['arm']=='B6' and z['source']==digest(E/'lineage.py')
    assert z['uid_after']==event['uid_after'] and z['uid_before']==event['uid_before']
    assert z['before']==event['before'] and z['after']==event['after']==r['dynamic_points']
    assert z['next_before']==event['next_uid_before'] and z['next_after']==event['next_uid']
    assert z['confidence_rejected']==event['confidence_rejected']
    assert g['qualified']==event['qualified']==topo['qualified']
    assert g['actors']==event['actors']==topo['actors']
    assert sum(g['denominator'])==event['denominator']
    assert 0<=sum(g['observed_hr_denominator'])<=event['denominator']
    assert all(math.isfinite(v) for k in ('lo_norm','hi_norm','sum_norm') for v in g[k])
    assert z['hr_observed_from']==g['hr_observed_from']
    assert z['partial_after_restore']==g['partial_after_restore']
    if not g['partial_after_restore']:
        assert z['gained_parents']==sum(g['gained']) and z['lost_parents']==sum(g['lost'])
    if i==600:
        assert g['hr_observed_from']==500 and not g['partial_after_restore']
        assert 0<sum(g['observed_hr_denominator'])<event['denominator']
        assert sum(g['hi_norm'])>0 and sum(g['sum_norm'])>0
    retired=[sum(sum(t) for t in event['pruned'][k].values()) for k in ('split_parent','native_prune','capacity_prune')]
    assert z['retired']==retired and z['children']==sum(topo['clone'])+2*sum(topo['split'])
    assert ('prune_proxy' in event)==bool(retired[2])
    if retired[2]:
        proxy=event['prune_proxy']
        assert proxy['step']==i and proxy['cap']==event['cap']
        assert proxy['old']['cut']+proxy['new']['cut']==retired[2]
    assert z['file']==f'lineage/B6_{i:06d}.npz'
    blob=(root/z['file']).read_bytes()
    assert len(blob)==z['bytes'] and hashlib.sha256(blob).hexdigest()==z['sha256']
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:
        assert json.loads(str(f['meta']))=={k:v for k,v in z.items() if k not in ('file','bytes','sha256')}
        ids=f['child_uid']
        assert np.array_equal(ids,np.arange(z['next_before'],z['next_after']))
        assert len(f['parent_uid'])==len(ids)==z['children']
        assert (f['parent_uid']<z['next_before']).all()
        assert int((f['outcome']==0).sum())==event['surviving_new']
        if i==600:
            assert (f['denominator']<=600).all() and (f['observed_hr']<=101).all()
    return dict(step=i,log=z['sha256'],proposed=z['children'],kept=event['surviving_new'],
        gained=z['gained_parents'],lost=z['lost_parents'],gained_kept=z['gained_kept'],
        from_step=z['hr_observed_from'],partial=z['partial_after_restore'],retired=retired,
        all_samples=event['denominator'],samples_960=sum(g['observed_hr_denominator']))

def verify_leg(path):
    p=Path(path)
    cap={r['step']:r for r in rows(p/'capacity.jsonl')}
    top={r['step']:r for r in rows(p/'topology.jsonl')} if (p/'topology.jsonl').is_file() else {}
    first=read(p/'effective_protocol.json')['start_step']+1
    last=read(p/'finished.json')['step']
    logged={first,*range(((first+99)//100)*100,min(15000,last)+1,100),
            *(j for j in staged.STARTS if first<=j<=last)}
    assert set(cap)==logged
    count=cap[first]['before']
    events=[]
    high=0
    checked={}
    active=0
    n=0
    with (p/'steps.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            i=row['step']
            assert i==first+n and 0<=row['raw']<=198 and row['raw']%5!=4
            n+=1
            a=row['stats']
            assert a['grid_arm']=='B6' and a['rgb_first_960']==500
            assert a['rgb_phase']==('R' if i<=2000 else 'SH')
            assert [a['geometry_width'],a['geometry_height']]==[480,320]
            assert [a['rgb_width'],a['rgb_height']]==([480,320] if i<500 else [960,640])
            assert a['rgb_target']==('legacy_front' if row['camera_name']=='CAM_FRONT' else 'rectified_side')
            if i>=500:
                high+=1
                assert all(math.isfinite(a[k]) for k in ('rgb_loss','rgb_static','rgb_env','screen_combined',
                    'screen_dynamic_hr','screen_static_lr','screen_static_hr'))
                active+=int(a['screen_dynamic_hr']>0)
                if i<15000:assert a['dynamic_collecting']==staged.is_open(i,count)
            else:
                assert 'screen_combined' not in a
            if i in (first,last,1,499,500,501,599,600,601,2000,2001,4000,5001,5100,10000,10001,10100,12501,12600,14900):
                checked[str(i)]=[a['rgb_width'],a['geometry_width'],a['rgb_phase'],a['rgb_target'],
                    a.get('screen_dynamic_hr'),row['camera_name'],row['raw']]
            event=staged.event_due(i,count)
            assert event==('vehicle_lineage' in a)==('dynamic_grid_window' in a)==(i in top)
            if i in cap:
                e=cap[i]
                assert e['before']==count and e['cap']==staged.cap(i)
                assert e['event']==event and e['collecting']==staged.is_open(i,count)
                if event:
                    events.append(ledger(p,row,e,top[i]))
                count=e['after']
            assert row['dynamic_points']==count<=staged.cap(i)
    assert n==last-first+1 and high==max(0,last-max(499,first-1))
    if high>=101:assert active>0
    assert sorted(top)==[e['step'] for e in events]
    assert len(list((p/'lineage').glob('*.npz')))==len(events)
    return dict(first=first,last=last,low=n-high,high=high,active_hr=active,checked=checked,events=events,
        steps_sha=digest(p/'steps.jsonl'),cap_sha=digest(p/'capacity.jsonl'),observer=digest(Path(__file__)))

def verify_grids(root,stages):
    out={}
    for name in stages:
        p=root/name
        marker=read(p/'intervention.json')
        assert marker['arm']=='B6' and not marker['actor_knn'] and marker['first_960']==500
        for key,src in [('early_sha','early_rgb.py'),('lineage_sha','lineage.py'),('prune_proxy_sha','prune_proxy.py')]:
            assert marker[key]==digest(E/src)
        assert marker['staged_sha']==digest(B/'staged.py')
        out[name]=verify_leg(p)
    if 'formal_R' in out:
        assert out['formal_R']['high']==1501 and out['formal_SH']['high']==3000
    if 'test_R' in out:
        assert out['test_R']['high']==1501 and out['test_SH']['high']>=1 and out['replay']['high']==11
    return out
'''

def generate():
    verify_templates()
    assert sha(E/'prune_proxy.py')=='64ea6e2545ea4e4fdd607e6e4540e99f77c76616a4ed4b547f02b4214b953577'
    assert U.resolve()==U and J.resolve()==J
    J.mkdir(exist_ok=True,parents=True)
    for sub in ('records','score/records'):(U/sub).mkdir(exist_ok=True,parents=True)
    render('grid_audit.py',GRID)
    for name in TEMPLATES:
        s=source(name)
        if name=='design.json':
            s=make_design()
        elif name=='launch.py':
            s=make_launch()
        elif name=='staged.py':
            s=edit(s,'"""B2.', '"""B6.')
            # Exact observed counts. Float32 totals above 2**24 lose integer resolution.
            s=edit(s,'denominator=int(den.sum().item())','denominator=int(den.long().sum().item())')
            s=edit(s,'denom_after=int(model.denom.sum().item())','denom_after=int(model.denom.long().sum().item())')
            key='            lo, hi = scores[mask].max(), scores[~mask].min()'
            s=edit(s,key,key+"""
            from prune_proxy import summarize
            row['prune_proxy'] = summarize(row, uid[rows], owner[rows], birth[rows], scores, mask, actors, start)""")
        elif name=='score/fixed_pair.py':
            s=edit(s,"'ZLP'","'ZLU'")
            assert s.count("tag[0]=='P'")==2
            s=s.replace("tag[0]=='P'", "tag[0]=='U'")
        elif name in ('whole.py','rescue_road.py'):
            s=edit(s,sha(P/'score/fixed_pair.py'),sha(U/'score/fixed_pair.py'))
        elif name=='preflight.py':
            s+='''
bind_rgb(t,out)
for tag in c.base.OPS:
    sys.argv=c.base.argv(out,tag)
    try:t.main()
    except RuntimeError as exc:assert 'Real CUDA' in str(exc)
    else:raise AssertionError('CUDA guard bypass')
assert not torch.cuda.is_initialized()
print('B6 native 5K child CPU guard passed',t.dual.first,t.native.densify._uid_ledger)
'''
        elif name=='receipt.py':
            s=edit(s,'    report.update(archive_manifest=',"""    from grid_audit import verify_grids
    grid=verify_grids(h,('test_R','replay','test_SH') if tag=='test' else ('formal_R','formal_SH'))
    assert grid==(read(j/'coverage.json')['grid'] if tag=='test' else proof['changes']['grid'])
    report.update(arm='B6',grid=grid,archive_manifest=""")
        elif name=='seal.py':
            s=edit(s,'from launch import J,B','from launch import E,J,B')
            s=edit(s,'    if not smoke:paths.extend(',"""    paths.extend([B/'grid_audit.py',*sorted(folder.glob('*/lineage/B6_*.npz'))])
    for name in ('early_rgb.py','lineage.py','prune_proxy.py'):
        rel='code/early/'+name
        proofs[rel]=a.put(E/name,meta/rel)
    if not smoke:paths.extend(""")
        # Keep projection matrices named K. Replace only inherited trial descriptions.
        if name=='eval_lr.py':s=edit(s,'Score K only.','Score U only.')
        if name=='stage_geometry.py':s=s.replace('K versus','U versus')
        if name=='whole.py':s=s.replace('K minus','U minus').replace('Read L and K once','Read L and U once')
        if name=='rescue_road.py':s=s.replace('L to K.','L to U.').replace('Z,L,K dimensions','Z,L,U dimensions').replace('present in K.','present in U.')
        render(name,s)
    print('U05 assembled',U,J)
if __name__=='__main__':generate()
