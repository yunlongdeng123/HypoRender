"""Read-only, one-core CPU compositing for scene-065 vehicle birth cohorts.

CUDA_VISIBLE_DEVICES='' nice -n 15 ionice -c3 /root/autodl-tmp/envs/drivingeditor/bin/python -Bu actor_mass.py P05
Only writes a small, non-overwriting mass_LABEL.json beside this file.
"""
import argparse
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

assert __debug__
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1')
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
if os.nice(0)<15:
    os.nice(15-os.nice(0))
assert os.nice(0)>=15 and len(os.sched_getaffinity(0))==1
import numpy as np
from scipy.special import expit
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_initialized()

HERE=Path(__file__).resolve().parent
CODE=HERE.parents[1]
K=CODE/'s1_vehicle_knn_20261229'
D=CODE/'s1_vehicle_density_20261228'
ROOT=Path('/root/autodl-tmp/_wsjob')
GROUPS={'P':('B2','s1_vehicle_staged_20261229'),'Q':('B1+B2','s1_vehicle_joint_20261229'),
        'L':('B0','s1_vehicle_lr_20261228'),'K':('B1','s1_vehicle_knn_20261229')}
sys.path.insert(0,str(D))
import seed_lineage as seed
from contribution import r,b,sha,read
assert sha(seed.__file__)=='20d08bf7c523aeb59aa881170ccf32909466b4cb916bef8faeb03e75933b850c'
assert sha(r.__file__)=='d0ce4061e56966db15247e122e859157ba9ab96be646ec946b76342951c607de'
assert sha(K/'usage.py')=='52a6c7c2818b81cfe6ee4abaf1531268b2ea3d31dd498e2f901aeb5069cf46e7'
assert sha(b.REF)=='f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f'
CFG=read(seed.D/'config_C.json')
TAGS=CFG['dynamic_actor_ids']
assert len(TAGS)==16 and not CFG['neg_fov']
ACTORS=['a'+str(int(t)-1) for t in TAGS]
SEEDS=read(D/'seed_lineage.json')['actors']
STEP0=SEEDS['all']['init']


def ratio(x,y):
    return float(x/y) if y else None


def unpack(d,meta):
    # Same CPU state decoding and branch as archived usage.py. Only carry local
    # dynamic Gaussian indices through the sort; the compositing order stays fixed.
    source=inspect.getsource(r.restore)
    code="def parse(state,actual,expected,rt,cfg,s=1):\n"+source[source.index("    assert state['step']==actual"):]
    sampler=inspect.getsource(r.samples)
    assert sampler.count('np.full(tile.sum(),-1)')==1
    sampler=sampler.replace('np.full(tile.sum(),-1)','indices')
    # Empty fields in a whole view must report zero support rather than fail concatenate.
    old='    ray,alpha,z,tags,orig=[np.concatenate(q) for q in zip(*out)]'
    assert sampler.count(old)==1
    sampler=sampler.replace(old,"    if not out:return tuple(np.empty(0,dtype=k) for k in (int,float,float,int,int))\n"+old)
    ns=dict(vars(r))
    exec(code+'\n'+sampler,ns)
    world=ns['parse'](d,meta['step'],meta['checkpoint'],seed.D,CFG)
    return world,ns['samples']


def inspect_state(d,meta):
    assert d['step']==meta['step'] and d['method']=='SH' and not d['counters']['smoke']
    dyn=d['dynamic']
    lr,=[g['lr'] for g in dyn[14]['param_groups'] if g['name']=='xyz']
    progress=d['step']/CFG['position_lr_max_steps']
    expected=CFG['position_lr_init']**(1-progress)*CFG['position_lr_final']**progress
    assert abs(lr-expected)<1.e-10
    tags=dyn[18].numpy().ravel()
    birth=d['local']['dynamic']['birth'].numpy().ravel()
    uid=d['unique_rows']['dynamic']['uid'].numpy().ravel()
    assert len(tags)==len(uid)==len(birth)==meta['dynamic_points']
    assert np.array_equal(uid<STEP0,birth==0) and np.all(uid[1:]>uid[:-1])
    assert np.all((birth>=0)&(birth<=d['step'])) and np.isin(tags,TAGS).all()
    alpha=expit(dyn[6].detach().numpy().ravel())
    sigma=np.exp(dyn[4].detach().numpy()).max(1)/r.fac
    assert np.isfinite(alpha).all() and np.isfinite(sigma).all() and np.all(sigma>0)
    fields={}
    for t in TAGS:
        m=tags==t
        fields[t]=(birth[m],alpha[m],sigma[m])
    return fields,dict(lr=lr,next_uid=int(d['unique_rows']['dynamic']['next_uid']),
        uid_order_sha256=hashlib.sha256(uid.astype('<i8',copy=False).tobytes()).hexdigest())


def schedule(root,label,step,fields,snapshot):
    job=root/(label[0]+'05/job')
    stages=[job/'formal_R',job/'formal_SH']
    if step==10000:
        stages.append(root/'scale_z/10000/run')
    # All tested low-resolution arms use the same initial counts. Rows may vanish.
    events={0:{a:SEEDS[a]['init'] for a in ACTORS}}
    accepted={0:events[0]}
    sources={}
    previous=events[0]
    final=None
    for part in stages:
        path=part/'topology.jsonl'
        topo={}
        if path.is_file():
            sources[str(path.relative_to(root))]=sha(path)
            for row in map(json.loads,path.read_text().splitlines()):
                s=row['step']
                labels=row['actors']
                assert s not in events and s<=step and set(labels)==set(ACTORS)
                assert dict(zip(labels,row['before']))==previous
                events[s]={a:c+2*z for a,c,z in zip(labels,row['clone'],row['split'])}
                previous=dict(zip(labels,row['after']))
                topo[s]=row
        if label[0] in ('P','Q'):
            path=part/'capacity.jsonl'
            sources[str(path.relative_to(root))]=sha(path)
            actual=[]
            for row in map(json.loads,path.read_text().splitlines()):
                if not row['event']:
                    continue
                s=row['step']
                actual.append(s)
                n=row['retained']
                accepted[s]={a:x+y for a,x,y in zip(row['actors'],n['clone'],n['split_children'])}
                final=row
            assert actual==list(topo)
    assert previous==dict(zip(ACTORS,[len(fields[t][0]) for t in TAGS]))
    born=np.concatenate([fields[t][0] for t in TAGS])
    assert set(np.unique(born))<=set(events)
    if label[0] in ('P','Q'):
        assert final and final['uid_after']==snapshot['uid_order_sha256']
        assert final['next_uid']==snapshot['next_uid']
        k,n=np.unique(born,return_counts=True)
        assert {str(int(a)):int(c) for a,c in zip(k,n)}==final['surviving_by_birth']
    return events,accepted,sources


def integrate(ray,p,owner,idx,t,n):
    # Match the native 1e-4 transmittance cutoff, including omission of the crossing term.
    w=np.zeros(len(ray))
    cuts=np.r_[0,np.bincount(ray,minlength=n).cumsum()]
    for lo,hi in zip(cuts,cuts[1:]):
        if hi<=lo:continue
        trans=np.cumprod(1.-p[lo:hi])
        k=int(np.count_nonzero(trans>=1.e-4))
        if k:w[lo:lo+k]=p[lo:lo+k]*np.r_[1.,trans[:k-1]]
    keep=(owner==t)&(w>0)
    return idx[keep],w[keep],np.bincount(ray[keep],w[keep],minlength=n).astype(float)


def replay(world,sample,folder,meta):
    bank={t:np.zeros((2,len(world['dyn'][t]['op'])),dtype=np.float64) for t in TAGS}
    errors={t:[] for t in TAGS}
    focus={}
    observations=0
    for v in b.idx['rows']:
        if v['usable']<30:continue
        t=v['tag']
        assert v['actor']=='a'+str(int(t)-1)
        for slot,cam in enumerate((1,v['side'])):
            filename=v['name']+f'_{cam}.npz'
            ref=r.R/'ref'/filename
            trial=folder/'rays'/filename
            assert sha(ref)==b.rays[filename] and sha(trial)==meta['rays'][filename]
            with np.load(ref) as raw,np.load(trial) as saved:
                valid=raw['valid']
                uv=raw['uv'][valid]
                target=saved['owner'][valid,0]
            assert np.isfinite(target).all() and len(target)==len(uv)==v['usable']
            ray,p,_,owner,idx=sample(world,uv,cam,v['raw'])
            rows,weights,alpha=integrate(ray,p,owner,idx,t,len(uv))
            errors[t].append(abs(target-alpha))
            mass=np.bincount(rows,weights,minlength=bank[t].shape[1])
            bank[t][slot]+=mass
            observations+=len(uv)
            if v['actor']=='a3' and v['raw']==79:
                assert b.CAM[cam-1] not in focus
                focus[b.CAM[cam-1]]=(t,len(uv),mass,float(target.mean()))
    err=np.concatenate([e for series in errors.values() for e in series])
    assert len(err)==observations==12718 and len(focus)==2
    assert np.isfinite(err).all() and err.mean()<.0002
    return bank,errors,focus,dict(observations=observations,owner_error_mean=float(err.mean()),
        owner_error_p99=float(np.quantile(err,.99)),owner_error_max=float(err.max()))


def stats(mask,birth,alpha,size,m,obs,whole):
    n=int(mask.sum())
    common=dict(n=n,above5=int(np.count_nonzero(alpha[mask]>.05)),
                median_cm=float(100*np.median(size[mask])) if n else None)
    if not obs:
        return dict(common,visible_rows=None,owner=None,mass_share=None,weighted_cm=None,mass_above5=None)
    w=m[mask]
    total=w.sum()
    return dict(common,visible_rows=int(np.count_nonzero(w)),owner=ratio(total,obs),
                mass_share=ratio(total,whole),weighted_cm=ratio(100*(w@size[mask]),total),
                mass_above5=ratio(w[alpha[mask]>.05].sum(),total))


def summarize(fields,front_side,obs,offered,accepted):
    birth,alpha,size=fields
    keep=alpha>=1./255
    assert front_side.shape==(2,int(keep.sum()))
    w=np.zeros((2,len(keep)))
    w[:,keep]=front_side
    m=w.sum(0)
    total=m.sum()
    assert np.isfinite(m).all() and (m>=0).all()
    status=('no_rows' if len(m)==0 else 'no_paired_beams' if not obs else
            'zero_owner' if total==0 else 'observed')
    actor=stats(np.ones(len(m),bool),birth,alpha,size,m,obs,total)
    actor.update(status=status,rays_both_views=obs,cohorts={},
                 mass_new=ratio(m[birth>0].sum(),total) if obs else None,
                 effective_rows=ratio(total**2,m@m) if obs else None,
                 cover90=(int(np.searchsorted(np.cumsum(np.sort(m)[::-1]),.9*total)+1)
                          if total else 0 if obs else None))
    for s,n in offered.items():
        mask=birth==s
        part=stats(mask,birth,alpha,size,m,obs,total)
        survivors=accepted.get(s)
        assert part['n']<=n and (survivors is None or part['n']<=survivors<=n)
        part.update(issued=n,kept_at_birth=survivors,retained_fraction=ratio(part['n'],survivors),
                    front_mass_share=ratio(w[0,mask].sum(),w[0].sum()),
                    side_mass_share=ratio(w[1,mask].sum(),w[1].sum()))
        actor['cohorts'][str(s)]=part
    if total:
        assert abs(sum(p['mass_share'] for p in actor['cohorts'].values())-1)<1.e-9
    assert sum(p['n'] for p in actor['cohorts'].values())==len(m)
    return actor


def focus_summary(focus,fields,events):
    out={}
    for camera,(t,n,w,ref) in focus.items():
        birth,alpha,size=fields[t]
        keep=alpha>=1./255
        assert len(w)==int(keep.sum()) and n==313
        birth,alpha,size=birth[keep],alpha[keep],size[keep]
        out[camera]=dict(beams=n,gpu_owner=ref,cpu_owner=float(w.sum()/n),cohorts={
            str(s):dict(owner=float(w[birth==s].sum()/n),mass_share=ratio(w[birth==s].sum(),w.sum()))
            for s in events})
    return out

def compare_history(label,result):
    step=result['step']
    hist=K/'usage_10000.json'
    assert sha(hist)=='16acc52f4a9d1b6b715c6dcb49a29c6a79354880d84e5fd7fe4e6af0853dd9fd'
    old=read(hist)[label[0]+'10']
    saved=old['start5k' if step==5000 else 'end10k']
    assert old['parent' if step==5000 else 'checkpoint']==result['checkpoint']
    for a,v in result['actors'].items():
        for k in ('n','above5'):
            assert v[k]==saved['actors'][a][k],(a,k)
    trace=K/f'scale_trace_{step}.json'
    assert sha(trace)=={5000:'5af7904a0e19328207cb69885f935ab3c61f9fa0e17edfccf949a52754dd7e2f',
                      10000:'8df335476dd2611a83c85daa0399128d39368a727a51e04549a94f2c9788c01e'}[step]
    prior=read(trace)[label]
    assert prior['checkpoint']==result['checkpoint'] and prior['manifest']==result['manifest']
    diffs=[]
    for a,x in prior['actors'].items():
        v=result['actors'][a]
        diffs.append(abs(v['weighted_cm']-x['all']['actual_cm']))
        assert abs(v['owner']-x['mean_owner'])<1.e-8
    if step==10000:
        for a,x in old['visible']['actors'].items():
            v=result['actors'][a]
            diffs.append(abs(v['weighted_cm']-x['weighted_cm']))
            for k in ('owner','mass_new','mass_above5','cover90','effective_rows'):
                assert np.isclose(v[k],x[k],rtol=1.e-8,atol=1.e-9),(a,k)
    assert max(diffs)<1.e-6
    return dict(checkpoint_rows_and_over5=len(ACTORS),weighted_actors=8 if step==10000 else 3,
                max_abs_scale_delta_cm=max(diffs),usage_sha256=sha(hist),trace_sha256=sha(trace))


def measure(label):
    assert label[0] in GROUPS and label[1:] in ('05','10')
    arm,name=GROUPS[label[0]]
    step=int(label[1:])*1000
    root=ROOT/name
    folder=root/'score'/label
    checkpoint=(root/label/'job/formal_SH' if step==5000 else root/'scale_z/10000/run')/f'complete_{step:06d}.pt'
    mf=folder/'manifest.json'
    meta=read(mf)
    assert meta['status']=='PASS' and meta['step']==step and meta.get('formal',True)
    assert Path(meta['checkpoint_path'])==checkpoint and Path(meta['runtime'])==seed.D
    assert meta['resolution']==[960,640] and meta['held']==list(range(4,199,5))
    assert meta['views']==117 and meta['optimizer_updates']==0 and meta['ray_index']==sha(b.REF)
    assert meta['cameras']==list(b.CAM) and set(meta['rays'])==set(b.rays)
    d,sha_ck,receipt=seed.load_state(checkpoint)
    assert sha_ck==meta['checkpoint']
    fields,summary=inspect_state(d,meta)
    events,accepted,sources=schedule(root,label,step,fields,summary)
    world,sample=unpack(d,meta)
    del d
    gc.collect()
    for t in TAGS:
        birth,op,size=fields[t]
        visible=op>=1./255
        assert np.array_equal(world['dyn'][t]['op'],op[visible])
        assert np.array_equal(world['dyn'][t]['size'],size[visible])
    bank,errors,focus,replay_stats=replay(world,sample,folder,meta)
    actors={}
    for a,t in zip(ACTORS,TAGS):
        stats=summarize(fields[t],bank[t],sum(len(e) for e in errors[t]),
                        {s:v[a] for s,v in events.items()},{s:v[a] for s,v in accepted.items()})
        stats['owner_error_mean']=float(np.concatenate(errors[t]).mean()) if errors[t] else None
        actors[a]=stats
    assert sum(v['n'] for v in actors.values())==meta['dynamic_points']
    assert sum(v['rays_both_views'] for v in actors.values())==12718
    out=dict(label=label,arm=arm,step=step,source=sha(__file__),manifest=sha(mf),checkpoint=sha_ck,
             receipt=receipt,ray_index=meta['ray_index'],engine=sha(r.__file__),topology=sources,
             dynamic_points=meta['dynamic_points'],actors=actors,events=list(events),
             a3_raw079=focus_summary(focus,fields,events),**summary,**replay_stats,
             notes=['Cohort 0 means initial rows, later keys denote absolute birth step.',
                    'Weighted size is maximum principal sigma in cm, weighted by full-scene T times pixel alpha on shared rays.',
                    'Owner is the mean mass per camera beam. Mass shares are conditional on the target actor.',
                    'Missing paired beams and undefined ratios use null. Zero mass with support means no contribution.',
                    'Issued counts clones and both split children before pruning. Kept at birth requires staged logs for non-seeds.',
                    'Retained fraction compares live rows to kept rows, excluding descendants with new IDs.'])
    if label[0] in ('L','K'):
        out['history_check']=compare_history(label,out)
    assert not torch.cuda.is_initialized()
    return out


def test_empty():
    for n,obs,expected in ((0,0,'no_rows'),(0,60,'no_rows'),(1,0,'no_paired_beams'),(1,60,'zero_owner')):
        x=summarize((np.zeros(n,int),np.ones(n),np.ones(n)),np.zeros((2,n)),obs,{0:1,600:0},{0:1,600:0})
        assert x['n']==n and x['status']==expected and x['weighted_cm'] is None
        assert x['owner']==(0 if obs else None) and x['mass_share'] is None
    x=summarize((np.array([0,600,5100]),np.array([.05,.1,.2]),np.array([.5,.1,.2])),
                np.array([[0,.1,.3],[0,.1,.1]]),4,{0:2,600:1,5100:2},{0:2,600:1,5100:1})
    assert x['above5']==2 and abs(x['cohorts']['5100']['mass_share']-2/3)<1.e-12
    assert x['cohorts']['5100']['retained_fraction']==1 and x['cohorts']['0']['retained_fraction']==.5


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('label',choices=[k+s for k in GROUPS for s in ('05','10')]+['test'])
    label=ap.parse_args().label
    test_empty()
    if label=='test':
        print('CPU_PASS empty support, zero ownership, cohorts and strict opacity threshold')
        return
    path=HERE/f'mass_{label}.json'
    out=measure(label)
    data=json.dumps(out,allow_nan=False,separators=(',',':'))+'\n'
    if path.exists():
        assert path.read_text()==data,'Preserving existing report with different bytes'
    else:
        with path.open('x') as f:f.write(data)
    print(label,'verified',sha(path),len(data),out['dynamic_points'],out['owner_error_mean'],out.get('history_check'))
    for a in ('a3','a7','a9','a17','a18'):
        v=out['actors'][a]
        print(a,v['n'],v['above5'],v['weighted_cm'],{s:part['mass_share'] for s,part in v['cohorts'].items()})

if __name__=='__main__':
    main()
