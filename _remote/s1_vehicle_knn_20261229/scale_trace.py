"""CPU only. Trace the roots of visible vehicle Gaussians on the fixed 6,359 beam pairs.
Run with drivingeditor/bin/python -Bu scale_trace.py 5000 or 10000.
"""
import argparse
import gc
import inspect
import sys
from pathlib import Path

sys.dont_write_bytecode=True
import usage as u  # CUDA disabled, CPU nice +15, one thread
from usage import B,D,J,Z,b,r,sha,read,seed,np,torch,expit,count,name

assert __debug__ and not torch.cuda.is_initialized() and torch.get_num_threads()==1
assert sha(B/'usage.py')=='52a6c7c2818b81cfe6ee4abaf1531268b2ea3d31dd498e2f901aeb5069cf46e7'
REF=read(D/'seed_lineage.json')
assert sha(Path(seed.__file__))==REF['source_sha256']=='20d08bf7c523aeb59aa881170ccf32909466b4cb916bef8faeb03e75933b850c'
TAGS=(18,4,8)
PROTOCOL=(
    'Roots are the original ordered seed IDs in each run. CPU RMS 3-NN approximates the CUDA '
    'initial isotropic sigma, with its native 1e-7 minimum squared distance in model coordinates. '
    'world_cm pools all actors in world space; same_actor_world_cm excludes other actors; '
    'body_cm is the CPU within-vehicle estimate in canonical box-clipped coordinates. '
    'initial_cm is measured local_sigma.npy for K, CPU pooled-world estimate for L and Z. '
    'The high group is frozen on the original world vs body CPU comparison, including K. '
    'world_le5cm_of_wide and world_le10cm_of_wide always refer to original world estimates. '
    'initial_le5cm_of_wide and initial_le10cm_of_wide use each arm own seed scales. '
    'actual_cm is max principal sigma at the checkpoint. high means world_cm > 2*body_cm. '
    'Rows include inherited lineages irrespective of present opacity. Original and descendant '
    'are defined by birth. All mass shares are relative to total target vehicle T*alpha on the '
    'same valid shared beams in both cameras with all occluders present; weighted scales are '
    'conditional on the group. Not a full-image or causal effect. Front/side each use own total. '
    'wide means actual_cm > 10. Fractions ending _of_wide use only wide mass as denominator.')


def init():
    # Keep the seed reconstruction pinned; override only the cKDTree worker count.
    src=inspect.getsource(seed.knn)
    assert src.count('workers=2')==1
    ns=dict(vars(seed))
    exec(src.replace('workers=2','workers=1')+'\n'+inspect.getsource(seed.init),ns)
    tag,t0,world,mixed,same,body,fac,cfg=ns['init']()
    assert len(tag)==672078 and np.isclose(fac,r.fac) and cfg==u.CFG
    assert np.isfinite(body).all() and (body>0).all()
    assert np.all(world<=same+1.e-7)
    high=world>2*body
    baseline={}
    for t in TAGS:
        s=tag==t
        a=REF['actors'][name(t)]
        assert count(s)==a['init'] and count(s&high)==a['world_over_2x_local']
        assert seed.q(world[s])==a['world_cm'] and seed.q(body[s])==a['canonical_cm']
        assert seed.q(same[s])==a['world_same_actor_cm'] and count(s&mixed)==a['mixed']
        baseline[name(t)]=dict(n=count(s),high=count(s&high),fraction=count(s&high)/count(s),
           mixed=count(s&mixed),world_cm_p50=a['world_cm'][1],body_cm_p50=a['canonical_cm'][1])
    return (tag,t0,world,same,body,mixed,high),baseline


def replay(folder,meta,state):
    # Expose per-row depth-sorted mass already calculated by the pinned 10K replay.
    src=inspect.getsource(u.contribution)
    side={}
    for before,after in [
        ("(d,10000,meta['checkpoint']", "(d,meta['step'],meta['checkpoint']"),
        ('weights+=np.bincount(ii[own],w[own],minlength=num)',
         'weights+=np.bincount(ii[own],w[own],minlength=num)\n'
         '            if cam==1 and t in TAGS:\n'
         '                side.setdefault(t,np.zeros(num))[:] += np.bincount(ii[own],w[own],minlength=num)'),
        ('return dict(actors=out','return bank,dict(actors=out')]:
        assert src.count(before)==1
        src=src.replace(before,after)
    ns=dict(vars(u),side=side,TAGS=TAGS)
    exec(src,ns)
    mass,checks=ns['contribution'](folder,meta,state)
    assert checks['observations']==12718 and checks['rays_sha256']==meta['ray_index']
    return mass,side,checks


def labels(state,initial):
    tag,t0,world,same,body,mixed,high=initial
    dyn=state['dynamic']
    ids=dyn[18].numpy().ravel()
    line=dyn[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    uid=state['unique_rows']['dynamic']['uid'].numpy().ravel()
    born=state['local']['dynamic']['birth'].numpy().ravel()
    original=born==0
    assert len(np.unique(uid))==len(uid) and np.array_equal(original,uid<len(tag))
    assert np.array_equal(uid[original],line[original]) and np.all((line>=0)&(line<len(tag)))
    assert np.array_equal(tag[line],ids)
    assert np.array_equal(t0[line[original]],dyn[7].detach().numpy().ravel()[original])
    sigma=np.exp(dyn[4].detach().numpy()).max(1)/r.fac
    keep=expit(dyn[6].detach().numpy().ravel())>=1/255
    rows={}
    for t in TAGS:
        ok=ids==t
        k=line[ok]
        rows[t]=(k,keep[ok],original[ok],high[k],mixed[k],world[k],same[k],body[k],sigma[ok])
    return rows


def summarize(row,mass,front,ref,sigma):
    k,keep,orig,h,mixed,w,s,body,actual=row
    initial=sigma[k]
    assert count(keep)==len(mass)==len(front)
    m=np.zeros(len(k));f=np.zeros(len(k))
    m[keep]=mass;f[keep]=front
    assert (m>=0).all() and (m>=f-1.e-9).all() and (f>=0).all()
    total=m.sum();wide=actual>.10;big=m[wide].sum()
    assert total>f.sum()>0
    assert np.isclose(total/ref['rays_both_views'],ref['owner'],rtol=1.e-8)
    assert np.isclose(big/total,ref['mass_over10cm'],rtol=1.e-8)
    assert np.isclose(100*(m@actual)/total,ref['weighted_cm'],rtol=1.e-8)
    def share(mask,weights=m):
        return float(weights[mask].sum()/weights.sum())
    def group(mask):
        v=m[mask]
        def mean(x):
            return float(100*(v@x[mask])/v.sum()) if v.sum() else None
        return dict(rows=count(mask),roots=len(np.unique(k[mask])),visible_rows=count(v>0),
            mass=share(mask),world_cm=mean(w),same_actor_world_cm=mean(s),
            body_cm=mean(body),actual_cm=mean(actual),initial_cm=mean(initial))
    stats=dict(rays=ref['rays_both_views'],mean_owner=ref['owner'],high_front=share(h,f),
        high_side=share(h,m-f),mixed_mass=share(mixed),wide_mass=share(wide),
        high_of_wide=float(m[wide&h].sum()/big) if big else None,
        initial_le5cm_of_wide=float(m[wide&(initial<=.05)].sum()/big) if big else None,
        initial_le10cm_of_wide=float(m[wide&(initial<=.10)].sum()/big) if big else None,
        world_le10cm_of_wide=float(m[wide&(w<=.10)].sum()/big) if big else None,
        world_le5cm_of_wide=float(m[wide&(w<=.05)].sum()/big) if big else None,
        all=group(k>=0),high=group(h),high_original=group(h&orig),
        high_descendant=group(h&~orig),other=group(~h),wide=group(wide))
    assert abs(stats['high']['mass']+stats['other']['mass']-1)<1.e-10
    assert abs(stats['high']['mass']-stats['high_original']['mass']-stats['high_descendant']['mass'])<1.e-10
    return stats


def run(step,arm,initial,sigma):
    assert arm=='K'
    job,path,folder=u.locations(arm+'10')
    if step==5000:
        path=job/'formal_SH'
        folder=J/'score/K05'
    meta=read(folder/'manifest.json')
    ck=path/f'complete_{step:06d}.pt'
    assert Path(meta['checkpoint_path'])==ck and meta['step']==step and meta['status']=='PASS'
    assert meta['views']==117 and meta['resolution']==[960,640] and meta['optimizer_updates']==0
    assert meta['ray_index']==sha(b.REF) and Path(meta['runtime'])==seed.D
    d,digest,receipt=seed.load_state(ck)
    assert digest==meta['checkpoint'] and seed.DIGESTS==REF['inputs_sha256']
    assert d['step']==step and d['method']=='SH' and not d['counters']['smoke']
    lr,=[g['lr'] for g in d['dynamic'][14]['param_groups'] if g['name']=='xyz']
    x=step/u.CFG['position_lr_max_steps'];mult=1
    assert abs(lr-(u.CFG['position_lr_init']*mult)**(1-x)*u.CFG['position_lr_final']**x)<1.e-10
    rows=labels(d,initial)
    bank,front,checks=replay(folder,meta,d)
    out={}
    for t in TAGS:
        a=name(t)
        q=out[a]=summarize(rows[t],bank[t],front[t],checks['actors'][a],sigma)
        print(step,arm,a,'high',q['high'],'all',q['all'],'wide',q['wide_mass'],flush=True)
    return dict(manifest=sha(folder/'manifest.json'),checkpoint=digest,receipt=receipt,lr=lr,
        actors=out,observations=checks['observations'],owner_error_mean=checks['owner_error_mean'],
        owner_error_max=checks['owner_error_max'])


ARCHIVE={5000:'4b7bc8396c3ecc409f77d6d057661ede3971a4e3ae776ea7f1a87a6fb67d9d22',
         10000:'be340de2eff6a97480fc8f1456ac96edb946666282c0ef71cf30d217e6d4fc3d'}


def historical(step,baseline):
    path=u.B12/f'scale_trace_{step}.json'
    assert sha(path)==ARCHIVE[step]
    history=read(path)
    assert history['source']==sha(u.B12/'scale_trace.py')
    assert history['initial']==baseline and history['step']==step
    assert all(v==history['pins'][k] for k,v in u.PINS.items() if k!='usage.py')
    suffix=f'{step//1000:02d}'
    result={}
    for arm in ('Z','L'):
        key=arm+suffix
        record=result[key]=history[key]
        if step==5000:
            folder=seed.J/'eval/Z05' if arm=='Z' else u.J12/'score/L05'
        else:
            folder=u.locations(key)[2]
        assert record['manifest']==sha(folder/'manifest.json')
        meta=read(folder/'manifest.json')
        assert meta['ray_index']==sha(b.REF) and meta['checkpoint']==record['checkpoint']
        assert record['observations']==12718 and record['owner_error_mean']<.0002
        for actor,stats in record['actors'].items():
            for group in ('all','high','high_original','high_descendant','other','wide'):
                stats[group]['initial_cm']=stats[group]['world_cm']
            for lim in (5,10):
                stats[f'initial_le{lim}cm_of_wide']=stats[f'world_le{lim}cm_of_wide']
    return result


def paired(old,new):
    out={}
    for a,base in old['actors'].items():
        trial=new['actors'][a]
        assert base['rays']==trial['rays']
        values={}
        for key in ('high','high_descendant','high_original','wide','all'):
            for metric in ('mass','initial_cm','actual_cm','visible_rows'):
                values[key+'_'+metric]=[v[key][metric] for v in (base,trial)]
        for key in ('mean_owner','high_front','high_side','high_of_wide',
                    'initial_le5cm_of_wide','initial_le10cm_of_wide'):
            values[key]=[v[key] for v in (base,trial)]
        out[a]=values
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',type=int,choices=[5000,10000])
    ap.add_argument('--check',action='store_true')
    opt=ap.parse_args()
    step=opt.step
    initial,baseline=init()
    tag,t0,world,same,body,mixed,high=initial
    bands={name(t):u.hashlib.sha256(np.flatnonzero(high&(tag==t)).astype('<i8').tobytes()).hexdigest()
           for t in TAGS}
    arms=historical(step,baseline)
    suffix=f'{step//1000:02d}'
    old,new='L'+suffix,'K'+suffix
    if opt.check:
        assert paired(arms[old],arms[old])['a17']['high_mass'][0]>0
        print('SCALE_REFERENCE_OK',step,bands)
        return
    record,sigma=u.scale_init()
    deviation=np.abs(sigma-body)*100
    record.update(delta_cpu_cm=u.values(deviation),max_delta_cpu_cm=float(deviation.max()),
        per_actor={name(t):dict(n=count(tag==t),high_n=count(high&(tag==t)),
            sigma_cm=u.values(sigma[tag==t]*100),mean_delta_cpu_cm=float(deviation[tag==t].mean()))
            for t in TAGS})
    # Keep actual measured seed sigmas, including small host vs device differences.
    arms[new]=run(step,'K',initial,sigma)
    assert arms[old]['checkpoint']!=arms[new]['checkpoint']
    assert not torch.cuda.is_initialized()
    u.write(B/f'scale_trace_{step}.json',dict(step=step,protocol=PROTOCOL,initial=baseline,
        source=sha(Path(__file__)),pins=u.PINS,baseline_sha256=ARCHIVE[step],high_ids_sha256=bands,
        actor_scale=record,paired=dict(order=[old,new],actors=paired(arms[old],arms[new])),**arms))

if __name__=='__main__':
    main()
