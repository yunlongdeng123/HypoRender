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
assert sha(B/'usage.py')=='597920762db4a7e860cd362c068e6ef870b73896a62937806446f5ef06844e06'
REF=read(D/'seed_lineage.json')
assert sha(Path(seed.__file__))==REF['source_sha256']=='20d08bf7c523aeb59aa881170ccf32909466b4cb916bef8faeb03e75933b850c'
TAGS=(18,4,8)
PROTOCOL=(
    'Roots are the original ordered seed IDs in each run. CPU RMS 3-NN approximates the CUDA '
    'initial isotropic sigma, with its native 1e-7 minimum squared distance in model coordinates. '
    'world_cm pools all actors in world space; same_actor_world_cm excludes other actors; '
    'body_cm is a counterfactual within-vehicle estimate in canonical, box-clipped coordinates. '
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


def summarize(row,mass,front,ref):
    k,keep,orig,h,mixed,w,s,body,actual=row
    assert count(keep)==len(mass)==len(front)
    m=np.zeros(len(k));f=np.zeros(len(k))
    m[keep]=mass;f[keep]=front
    assert (m>=0).all() and (m>=f-1.e-9).all() and (f>=0).all()
    total=m.sum();wide=actual>.10;big=m[wide].sum()
    assert total>f.sum()>0 and big>0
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
            body_cm=mean(body),actual_cm=mean(actual))
    stats=dict(rays=ref['rays_both_views'],mean_owner=ref['owner'],high_front=share(h,f),
        high_side=share(h,m-f),mixed_mass=share(mixed),wide_mass=share(wide),
        high_of_wide=float(m[wide&h].sum()/big),
        world_le10cm_of_wide=float(m[wide&(w<=.10)].sum()/big),
        world_le5cm_of_wide=float(m[wide&(w<=.05)].sum()/big),
        all=group(k>=0),high=group(h),high_original=group(h&orig),
        high_descendant=group(h&~orig),other=group(~h),wide=group(wide))
    assert abs(stats['high']['mass']+stats['other']['mass']-1)<1.e-10
    assert abs(stats['high']['mass']-stats['high_original']['mass']-stats['high_descendant']['mass'])<1.e-10
    return stats


def run(step,arm,initial):
    job,path,folder=u.locations(arm+'10')
    if step==5000:
        path=job/'formal_SH'
        folder=seed.J/'eval/Z05' if arm=='Z' else J/'score/L05'
    meta=read(folder/'manifest.json')
    ck=path/f'complete_{step:06d}.pt'
    assert Path(meta['checkpoint_path'])==ck and meta['step']==step and meta['status']=='PASS'
    assert meta['views']==117 and meta['resolution']==[960,640] and meta['optimizer_updates']==0
    assert meta['ray_index']==sha(b.REF) and Path(meta['runtime'])==seed.D
    d,digest,receipt=seed.load_state(ck)
    assert digest==meta['checkpoint'] and seed.DIGESTS==REF['inputs_sha256']
    assert d['step']==step and d['method']=='SH' and not d['counters']['smoke']
    lr,=[g['lr'] for g in d['dynamic'][14]['param_groups'] if g['name']=='xyz']
    x=step/u.CFG['position_lr_max_steps'];mult=10 if arm=='Z' else 1
    assert abs(lr-(u.CFG['position_lr_init']*mult)**(1-x)*u.CFG['position_lr_final']**x)<1.e-10
    rows=labels(d,initial)
    bank,front,checks=replay(folder,meta,d)
    if arm=='Z':
        old=read(D/'contribution_A.json') if step==5000 else read(B/'usage_Z10.json')
        assert old['checkpoint']==digest
        validation=old['actors'] if step==5000 else old['visible']['actors']
        for t in TAGS:
            a=name(t)
            for key in ('rays_both_views','owner','weighted_cm','mass_over10cm','cover90','ever_nonzero'):
                assert abs(checks['actors'][a][key]-validation[a][key])<1.e-7
    out={}
    for t in TAGS:
        a=name(t)
        q=out[a]=summarize(rows[t],bank[t],front[t],checks['actors'][a])
        print(step,arm,a,'high',q['high'],'all',q['all'],'wide',q['wide_mass'],flush=True)
    return dict(manifest=sha(folder/'manifest.json'),checkpoint=digest,receipt=receipt,lr=lr,
        actors=out,observations=checks['observations'],owner_error_mean=checks['owner_error_mean'],
        owner_error_max=checks['owner_error_max'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',type=int,choices=[5000,10000])
    step=ap.parse_args().step
    initial,baseline=init()
    arms={}
    for arm in ('Z','L'):
        arms[arm+f'{step//1000:02d}']=run(step,arm,initial)
        gc.collect()
    z,l=arms.values()
    assert z['checkpoint']!=l['checkpoint']
    for a in baseline:
        assert z['actors'][a]['rays']==l['actors'][a]['rays']
    assert not torch.cuda.is_initialized()
    u.write(B/f'scale_trace_{step}.json',dict(step=step,protocol=PROTOCOL,initial=baseline,
        source=sha(Path(__file__)),pins=u.PINS,**arms))

if __name__=='__main__':
    main()
