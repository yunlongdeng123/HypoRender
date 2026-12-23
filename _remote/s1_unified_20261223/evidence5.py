"""Recheck the final trace, collect lightweight evidence. Never exports a model."""
from paired5 import *
import json,collections,math
from milestone import p,validate
target=g/'results'
def train_summary(name):
    d=root/name
    info=read(d/'finished.json')
    steps=[json.loads(line) for line in (d/'steps.jsonl').read_text().splitlines()]
    seq=[(v['step'],v['observation_id'],v['time_shift']) for v in steps]
    assert all(row['raw']%5!=4 and math.isfinite(row['loss']) and math.isfinite(row['exposure_seconds']) for row in steps)
    assert abs(sum(row['iteration_cuda_event_seconds'] for row in steps)-info['training_cuda_event_seconds'])<1e-6
    checkpoint=Path(info['checkpoint'])
    proof=read(checkpoint.with_suffix('.pt.json'))
    assert proof['sha256']==sha(checkpoint)
    grad=[json.loads(line) for line in (d/'gradient_audit.jsonl').read_text().splitlines()] if (d/'gradient_audit.jsonl').exists() else []
    grad_vals=[v for u in grad for v in u['gradients'].values()]
    assert all(math.isfinite(v) for v in grad_vals)
    flags=[row['step'] for row in steps if row['shadow_active']]
    s=steps[-1]
    record=dict(updates=len(seq),start=seq[0][0],end=s['step'],trace_sha256=sha(d/'steps.jsonl'),
        draws=collections.Counter(x['camera_name'] for x in steps),seen=len(set(x['observation_id'] for x in steps)),
        peak_mib=max(x['memory_peak_mib'] for x in steps),loss_finite=len(seq),holdout_draws=0,
        exposure_ms=round(1000*(max(x['exposure_seconds'] for x in steps)-min(x['exposure_seconds'] for x in steps)),4),
        loss_head_100=float(np.mean([x['loss'] for x in steps[:100]])),loss_tail_100=float(np.mean([x['loss'] for x in steps[-100:]])),
        first_shadow=flags[0] if flags else None,shadow_steps=len(flags),shadow_receivers=s['shadow_receivers'],
        grad_checked=len(grad_vals),grad_nonzero=sum(float(x)!=0 for x in grad_vals),
        gaussian_counts=[s['static_points'],s['dynamic_points']],checkpoint_sha256=proof['sha256'],
        checkpoint_bytes=proof['bytes'],report=info)
    return steps,record

def coverage(rows,first,second):
    def matched(q):
        return [u for u in rows if u['px'] is not None and q(u)]
    out={}
    for tag,subset in [('vehicle',matched(lambda x:True)),('without_a19',matched(lambda x:x['actor']!='a19')),
                       ('vehicle_LF',matched(lambda x:x['pair']=='LF')),('vehicle_FR',matched(lambda x:x['pair']=='FR'))]:
        u=np.asarray([(int(r['px'][first] is not None),int(r['px'][second] is not None)) for r in subset])
        d=u[:,1]-u[:,0]
        out[tag]=dict(eligible=len(d),gained=int((d==1).sum()),lost=int((d==-1).sum()),delta=float(d.mean()),
          both=int((u[:,0]*u[:,1]).sum()),none=int(((1-u[:,0])*(1-u[:,1])).sum()),ci=m.interval(subset,d))
    return out

def compute():
    target.mkdir(exist_ok=True)
    assert validate()==read(g/'confirmed.json')
    assert read(root/'passed_5000.json')['sha256']==sha(p)
    traces,parts={},{}
    for name in ['smoke_R','restore_R','transition_SH','formal_R','formal_5000']:
        traces[name],parts[name]=train_summary(name)
    spec=read(root/'smoke_passed.json')
    assert parts['formal_5000']['first_shadow']==4000
    assert all(parts[name]['grad_nonzero']>0 for name in ['formal_R','formal_5000'])
    t=traces['formal_R']+traces['formal_5000']
    assert [u['step'] for u in t]==list(range(1,5001))
    assert parts['formal_5000']['report']['counters']['optimizer_updates']==5000
    cams=collections.Counter(u['camera_name'] for u in t)
    obs=read(D/'obs/all.json')
    times={(x['raw'],m.CAM[x['camera']]):x for x in obs['rows']}
    stamps={}
    epoch=[]
    for v in t:
        r=times[v['raw'],v['camera_name']]
        assert r['train']
        k=(r['raw'],r['camera'])
        if k not in stamps:
            packet=D/'obs/065'/('%03d_%d.npz'%k)
            assert sha(packet)==r['sha256']
            with np.load(packet) as z:stamps[k]=float(z['t'])
        epoch.append(abs(v['exposure_seconds']-stamps[k]))
    assert max(epoch)==0
    e=read(out/'eval.json')
    assert len(e['images'])==597
    ablate=[{k:a[k] for k in ['raw','camera','delete_a9_abs']} for a in e['images'] if 'delete_a9_abs' in a]
    assert len(ablate)==6 and any(u['delete_a9_abs']>0 for u in ablate if u['camera']=='CAM_FRONT')
    corrected={s:float(np.mean([u['corrected_psnr'] for u in e['images'] if u['holdout']==(s=='held')])) for s in ['held','fit']}
    train=dict(gate=spec,stages=parts,binding=read(g/'confirmed.json'),archive=read(g/'cloud_verified.json'),
        engineering_updates=sum(parts[n]['updates'] for n in ['smoke_R','restore_R','transition_SH']),
        formal_updates=len(t),train_distinct=len(set(v['observation_id'] for v in t)),draws=cams,
        holdout_draws=0,exposure_max_abs_s=max(epoch),
        formal_seconds=sum(parts[n]['report']['training_cuda_event_seconds'] for n in ['formal_R','formal_5000']),
        engineering_seconds=sum(parts[n]['report']['training_cuda_event_seconds'] for n in ['smoke_R','restore_R','transition_SH']),
        formal_peak_mib=max(v['memory_peak_mib'] for v in t),delete_probe=ablate,corrected_psnr=corrected,
        smoke_formal_observation_matches=sum(v['observation_id']==w['observation_id'] for v,w in zip(t,traces['smoke_R'])))
    assert train['engineering_updates']==spec['engineering_updates']
    save(target/'train.json',train)
    pairs=read(dest/'result.json')
    pairs['coverage']=coverage(read(dest/'rows.json'),1,4)
    save(target/'paired.json',pairs)
    vis=read(out/'score/visual.json')
    old=read(m.Z/'omni/all/visual.json')
    assert vis['count']==597 and vis['routes']==['real','native','omni','updated']
    old_map={(x['raw'],x['camera']):x['scores'] for x in old['rows']}
    diff={k:max(abs(r['scores'][a][k]-old_map[r['raw'],r['camera']][a][k])
        for r in vis['rows'] for a in ['native','omni']) for k in ['psnr','ssim','lpips']}
    assert max(diff.values())<1e-5,diff
    data=read(out/'score/summary.json')
    data['visual']={k:v for k,v in vis.items() if k!='rows'}
    data['coverage']=coverage(read(out/'score/rows.json'),1,3)
    data['historical_max_abs']=diff
    data['crops']=read(g/'figures/crops.json')
    save(target/'comparison.json',data)
    extra=read(g/'appearance.json')
    assert extra['source']==sha(A/'appearance5.py')
    cars=[x for x in pairs['three'] if x.startswith('a') and x[1:].isdigit()]
    equal=np.mean([pairs['three'][x]['residual']['mean'] for x in cars],axis=0)
    keep=[x for x in read(dest/'rows.json') if x['actor'] not in ('static','a7')]
    assert len(keep)==35 and len(cars)==8
    extra['sensitivity_held']=dict(equal_actor=equal.tolist(),equal_order=pairs['primary'],actor_count=len(cars),
          without_a7=m.stats(keep),without_order=pairs['routes'])
    save(target/'appearance.json',extra)
    save(target/'crops.json',data['crops'])
    print('OK',train['draws'],train['formal_seconds'],diff)

if __name__=='__main__':compute()
