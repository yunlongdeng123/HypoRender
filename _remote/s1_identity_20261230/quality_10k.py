"""Read-only review after the 10K no-GPU transition. This file cannot launch or resume training."""
from pathlib import Path
import sys,json,math,os,shutil,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import J,F,HERE,ACT,CAMS,read,sha,save
from check_steps import check
from identity_gate import decide,pins,iq,RECEIPT
Q=J/'score'
def losses(p):
    return [json.loads(s) for s in p.open() if s.strip()]
def verify_fit(fit,n=10000,check=check):
    log=[];top=[];grads=[];counts={};confidence=set()
    schedule=['R','5000','10000'] if n==10000 else ['R','5000','10000','15000','20000','25000']
    pilot=Path(read(fit/'gate.json')['pilot'])
    test=check(pilot,'test_SH',kind='pilot',verify_sha=True)
    train=check(fit,str(n),kind='fit',verify_sha=True)
    assert test['complete'] and test['cuda_seconds']>=600 and test['replay_updates']==11
    assert read(pilot/'preview.json')['views']==18 and read(pilot/'preview.json')['updates']==0
    assert train['updates']==n and train['views']==597
    for sub in schedule:
        root=fit/sub
        log+=losses(root/'steps.jsonl')
        top+=losses(root/'topology.jsonl') if (root/'topology.jsonl').exists() else []
        if (root/'gradient_audit.jsonl').exists():grads+=losses(root/'gradient_audit.jsonl')
        confidence.add(read(root/'confidence_receipt.json')['map_sha256'])
        meta=read(root/'loaded_protocol.json')
        assert meta['train_views']==597 and meta['validation_views']==0
        if not counts:counts=meta['actor_seed_counts']
        assert counts==meta['actor_seed_counts']
    assert len(confidence)==1 and len(log)==n and len(grads)>0
    assert all(math.isfinite(r['loss']) and r['step']==i for i,r in enumerate(log,1))
    for r in grads:
        assert all(v is None or math.isfinite(v) for v in r['gradients'].values())
    assert any(r['gradients'].get('dynamic._xyz',0)>0 for r in grads)
    assert any(r['gradients'].get('static._xyz',0)>0 for r in grads)
    views={f'{t:03d}/{k}':0 for k in CAMS for t in range(199)}
    for r in log:views[r['observation_id']]+=1
    assert min(views.values())==n//597 and max(views.values())<=n//597+1
    actors=['a%d'%(i-1) for i in ACT]
    current=[counts[str(i)] for i in ACT]
    minima=current[:]
    for rec in top:
        assert rec['actors']==actors and rec['before']==current and len(rec['after'])==len(actors)
        current=rec['after'];minima=list(map(min,zip(minima,current)))
    def window(lo,hi):
        v=[r['loss'] for r in log[lo:hi]]
        return dict(begin=lo+1,end=hi,median=statistics.median(v),mean=statistics.mean(v))
    report=dict(step=n,checkpoint=read(fit/str(n)/('complete_%06d.pt.json'%n))['sha256'],
        seed=counts,minimum_alive=dict(zip(actors,minima)),topology=len(top),last_event=dict(zip(actors,current)),
        gradient_checks=len(grads),smoke_seconds=test['cuda_seconds'],replay_seconds=test['replay_cuda_seconds'],
        formal_seconds=train['cuda_seconds'],views=train['views'],former_holdout_draws=train['former_holdout_draws'],
        minimum_draws=min(views.values()),maximum_draws=max(views.values()),memory_mib=max(r['memory_peak_mib'] for r in log),
        windows=[window(i,min(i+500,n)) for i in range(0,n,500)],final_static=log[-1]['static_points'],final_dynamic=log[-1]['dynamic_points'],
        confidence=next(iter(confidence)),sample_checksum=train['sample_sha256'],verify_sha=True)
    return report
def matched(paired,uncert,tag='I10'):
    assert paired['status']==uncert['status']=='PASS' and paired['support']==uncert['support']
    data={k:v['all_597'] for k,v in paired['models'].items()}
    problems=[];flags=[];actors={};overall={}
    for arm in data.values():
        assert arm['whole']['n']==597 and arm['main']['equal_actors']['n']==15 and arm['main']['n']==2220
    for base in ('F10','U10','Omni40'):
        if base==tag:continue
        p=uncert['pairs'][tag+'_minus_'+base]
        overall[base]={k:dict(delta=p[k]['equal_delta'],p95=p[k]['10']['equal']['p95'],
            blocks={h:p[k][h]['equal']['p95'] for h in ('5','10','20')},improved=p[k]['better_actors'],
            worse=p[k]['worse_actors'],n=p[k]['n']) for k in ('target','core')}
    ref='F10' if tag=='I10' else 'U10'
    v=data[tag];f=data[ref]
    if v['whole']['psnr']<f['whole']['psnr']-.3 or v['whole']['lpips']>f['whole']['lpips']+.005:
        problems.append('whole_image_regression')
    for k in ('target','core'):
        if overall[ref][k]['p95'][0]>0:problems.append('paired_regression_'+k)
    u=uncert['pairs'][tag+'_minus_'+ref]
    for a,vals in v['main']['by_actor'].items():
        old=f['main']['by_actor'][a]
        t,c=[vals[k+'_lpips']-old[k+'_lpips'] for k in ('target','core')]
        ci,ci2=[u[k]['10']['by_actor'][a].get('p95') for k in ('target','core')]
        if t>0 and ci and ci[0]>0:flags.append('target_worse/'+a)
        if t>0 and c>0 and ci and ci2 and min(ci[0],ci2[0])>0 and t>=max(.003,old['target_lpips']*.05):
            problems.append('paired_actor_regression/'+a)
        actors[a]=dict(n=vals['n'],delta_target=t,delta_core=c,p95_target=ci,p95_core=ci2,
             worst=u['target']['10']['by_actor'][a].get('worst_window'),
             metrics={k:arm['main']['by_actor'][a] for k,arm in data.items()})
    return dict(whole={k:v['whole'] for k,v in data.items()},mean={k:v['main']['equal_actors'] for k,v in data.items()},
        support=paired['support'],actors=actors,paired=overall,flags=flags,problems=problems)
def attribution():
    d=read(J/'F10_contributions.json');r=read(J/'delete_10k.json')
    assert len(d['rows'])==d['views']==597 and d['checkpoint']==r['checkpoint'] and d['updates']==r['updates']==0
    assert len(r['rows'])==16 and all(t['owner_channel_zero'] for t in r['rows'])
    out={};issues=[];flags=[]
    for a in ACT:
        k=str(a-1);tag='a'+k
        visible=[rec['actors'][k] for rec in d['rows'].values() if k in rec['actors']]
        num=sum(v['pixels'] for v in visible)
        value={p:sum(v[p]*v['pixels'] for v in visible)/num if num else None for p in ('own','static','other','environment','majority')}
        probe,=[e for e in r['rows'] if e['code']==a]
        if tag!='a18':
            if not num or value['own']<.5:issues.append('weak_instance_contribution/'+tag)
            if probe['core_own']<.5 or probe['core_change']<=probe['distant_change']:issues.append('deletion_mismatch/'+tag)
            if value['own'] is not None and value['own']<.8:flags.append('inspect_contribution/'+tag)
        out[tag]=dict(**value,pixels=num,views=len(visible),probe=probe)
    return dict(actors=out,problems=issues,flags=flags,closure=max(v['error'] for v in d['rows'].values()))
def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert not any(Path('/dev').glob('nvidia[0-9]*'))
    assert min(shutil.disk_usage(p).free for p in ('/',J))>=10e9
    hand=read(J/'handoff_verified.json')
    assert (J/'PAUSE_AFTER_STAGE').exists() and hand['boot']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    iq.require(decide(),read(RECEIPT),'review')
    assert pins()==read(J/'bound.json')
    fit=Path(read(J/'STOP_AT_10000.json')['fit'])
    state=verify_fit(fit)
    proof=read(fit/'F10.json')
    paired=read(Q/'paired.json');uncert=read(Q/'uncertainty.json')
    assert hand['checkpoint']==state['checkpoint']==proof['checkpoint']==paired['evidence']['I10']['checkpoint']
    assert all(sha(Q/(k+'.json'))==h for k,h in uncert['score_files'].items())
    assert paired['masks']==sha(J/'masks/manifest.json')==uncert['mask_manifest']
    score=matched(paired,uncert);attr=attribution()
    problems=score['problems']+attr['problems']
    if min(state['minimum_alive'].values())<=0 or min(proof['actors'].values())<=0:problems.append('lost_actor')
    assert sum(proof['actors'].values())==state['final_dynamic']
    assert all(state['last_event']['a'+str(int(k)-1)]==v for k,v in proof['actors'].items())
    d=dict(status='REVIEW' if problems else 'NUMERICAL_PASS',requires_visual_review=True,problems=problems,
           flags=score['flags']+attr['flags'],state=state,score=score,attribution=attr,script=sha(Path(__file__)),
           zero_update_export=True,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),handoff=sha(J/'handoff_verified.json'))
    save(Q/'review10.json',d);print(d['status'],problems,d['flags'])
if __name__=='__main__':
    if sys.argv[1:]==['--exercise']:
        import importlib.util
        spec=importlib.util.spec_from_file_location("historical",HERE.parent/'s1_vehicle_full_20261230/check_steps.py')
        archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
        old=verify_fit(F/'fit1',check=archive.check)
        print('archive',old['step'],old['topology'])
        print('diagnostic example',matched(read(Q/'baselines.json'),read(Q/'uncertainty_baselines.json'),'F10')['problems'])
    else:run()
