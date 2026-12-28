"""10K CPU resource and matched-support audit. Does not train or issue GPU calls.

Use drivingeditor/bin/python -Bu usage.py --check to validate the frozen B12 references.
Run drivingeditor/bin/python -Bu usage.py after the K10 export to compare L10 vs K10.
"""
import argparse
from collections import Counter
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
os.nice(15)
sys.dont_write_bytecode = True
import numpy as np
from scipy.special import expit
import torch
torch.set_num_threads(1)

B = Path(__file__).resolve().parent
D = B.parent/'s1_vehicle_density_20261228'
sys.path.insert(0,str(D))
import seed_lineage as seed
from contribution import r, b, sha, read
assert __debug__ and not torch.cuda.is_initialized()
assert sha(r.__file__) == 'd0ce4061e56966db15247e122e859157ba9ab96be646ec946b76342951c607de'
Z = seed.J.parent
J = Z.parent/B.name
B12 = B.parent/'s1_vehicle_lr_20261228'
J12 = J.parent/B12.name
HISTORY = B12/'usage_10000.json'
BASE_SHA = 'fb60555a635729309890ad26ea79b312b30302783c609fde58440c440d417b75'
assert B.name=='s1_vehicle_knn_20261229' and J.name==B.name
CFG = read(seed.D/'config_C.json')
START = read(D/'seed_lineage.json')['actors']
CAP = CFG['dynamic_densify_until_num_points'] - 2048
GATE = CFG['ablation_densify_confidence']
assert CAP == 997952 and GATE == .55
assert 'args.dynamic_densify_until_num_points=1000000-2048' in (seed.D/'code/train.py').read_text()
assert 'if step<until and len(model.get_xyz)<cap:' in (seed.D/'base_code/train_pair.py').read_text()
ACTORS = CFG['dynamic_actor_ids']
PINS = {p.name:sha(p) for p in [Path(__file__), Path(seed.__file__), D/'seed_lineage.json',
        Path(r.__file__), r.PROJECT, b.REF, seed.D/'config_C.json', seed.D/'code/train.py',
        seed.D/'base_code/train_pair.py', seed.D/'base_code/confidence.py']}
WINDOWS = [(1,2000),(2001,5000),(5001,10000),*[(j+1,j+1000) for j in range(5000,10000,1000)],(9901,10000)]
PROTOCOL = ('One formal trajectory per arm. 480 RGB through 10000. Gate opportunities are step-entry '
    'counts under the native budget condition. UID stability requires checked endpoints and the '
    'next UID counter. The screen-gradient accumulator only runs while the gate is open. Its zero '
    'values after saturation do not indicate invisible rows. Optimizer second moments and confidence '
    'are not visibility. Global gradient norms are from logged steps only. Alpha and scale are row '
    'statistics. Contribution is measured separately by depth-sorted full-scene T times per-pixel '
    'alpha on 6359 shared beams, two cameras each, validated against saved GPU owner layers. '
    'Only actors in those beams have visibility scores. No inference about unobserved parts. '
    'Triplets p10/p50/p90. Sizes in cm are maximum principal standard deviations.')


def name(t):
    return 'all' if t is None else 'a'+str(int(t)-1)


def count(x):
    return int(np.count_nonzero(x))


def values(x):
    return np.round(np.percentile(x,[10,50,90]),6).tolist() if len(x) else []


def quant(x):
    return dict(n=len(x),mean=float(np.mean(x)),p10_p50_p90=values(x))


def write(path,obj):
    text=json.dumps(obj,allow_nan=False,indent=1)+'\n'
    if path.exists():
        assert path.read_text()==text, f'Preserving different existing file {path}'
    else:
        temp=path.with_suffix('.pending')
        with temp.open('x') as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
    print('VERIFIED',path,sha(path),path.stat().st_size,flush=True)


def locations(key):
    assert key in ('Z10','L10','K10')
    if key=='Z10':
        return Z/'coord/trials/z1/job',Z/'scale_z/10000/run',Z/'scale_z/10000/eval'
    root=J12 if key=='L10' else J
    return root/(key[0]+'05/job'),root/'scale_z/10000/run',root/'score'/key


def scale_init(smoke=False):
    folder=J/('test/job/test_R' if smoke else 'K05/job/formal_R')
    rec=folder/'actor_scale.json'
    data=folder/'local_sigma.npy'
    event=read(rec)
    assert event['only_scaling'] and event['code']
    old,new=event['before'],event['after']
    assert old.keys()==new.keys() and {'_xyz','_actor_id','_scaling'}<=old.keys()
    assert {k for k in old if old[k]!=new[k]}=={'_scaling'}
    assert sha(data)==event['local_sigma_sha256']
    sigma=np.load(data,allow_pickle=False)
    assert sigma.dtype==np.float32 and sigma.shape==(START['all']['init'],)
    assert np.isfinite(sigma).all() and (sigma>0).all()
    result=dict(code=event['code'],receipt=sha(rec),local_sigma_sha256=sha(data),
        only_scaling=True,before=old['_scaling'],after=new['_scaling'],seed_xyz=old['_xyz'],
        seed_actor_id=old['_actor_id'],n=len(sigma),sigma_cm=values(100*sigma))
    return result,sigma



def logs(key):
    job,run,folder=locations(key)
    verify=read(run/'verified_z.json')
    assert (verify['first'],verify['last'],verify['kind'],verify['mode'])==(5001,10000,'formal','low')
    assert sha(run/'steps.jsonl')==verify['log']
    assert verify['parent']==read(job/'complete.json')['sha256']
    assert verify['sha256']==read(folder/'manifest.json')['checkpoint']
    seq=[]; losses=[]; changes=[]; slots=[]; gradients=[]; point_count=START['all']['init']
    first_cap=None
    sources={}
    for path in (job/'formal_R',job/'formal_SH',run):
        sources[path.name]=sha(path/'steps.jsonl')
        with (path/'steps.jsonl').open() as f:
            for line in f:
                x=json.loads(line)
                step=x['step']
                assert step==len(seq)+1 and x['raw']%5!=4 and np.isfinite(x['loss'])
                seq.append((step,x['raw'],x['camera_name'],x['time_shift'],x['pose_timestamp']))
                losses.append(x['loss'])
                if (CFG['densify_from_iter']<step<CFG['dynamic_densify_until_iter'] and
                    step%CFG['densification_interval']==0 and point_count<CAP):
                    slots.append(step)
                if point_count!=x['dynamic_points']:
                    assert slots and step==slots[-1],(key,step)
                    point_count=x['dynamic_points']
                    changes.append([step,point_count])
                assert point_count<=CAP
                if first_cap is None and point_count==CAP:
                    first_cap=step
        audit=path/'gradient_audit.jsonl'
        if audit.is_file():
            for line in audit.read_text().splitlines():
                row=json.loads(line)
                gradients.append(dict(step=row['step'],dynamic_norms={
                    k:v for k,v in row['gradients'].items() if k.startswith('dynamic.')}))
    assert len(seq)==10000
    costs=np.asarray(losses)
    cameras=np.array([x[2] for x in seq])
    photo_counts=Counter((x[1],x[2]) for x in seq)
    assert len(photo_counts)==480
    wins={}
    for left,right in WINDOWS:
        sl=slice(left-1,right)
        wins[f'{left}-{right}']=dict(total=quant(costs[sl]),camera={
            c:quant(costs[sl][cameras[sl]==c]) for c in sorted(set(cameras[sl]))})
    timeline=dict(dynamic_cap=CAP,initial=START['all']['init'],final=point_count,remaining=CAP-point_count,
        first_cap=first_cap,open_slots=slots,count_changes=changes,open_slots_after5k=sum(i>5000 for i in slots),
        gate_disabled_steps_after5k=0 if first_cap is None else 10000-max(5000,first_cap),
        count_changes_after5k=sum(i>5000 for i,c in changes))
    return dict(logs=sources,seed=read(job/'formal_R/init_applied.json')['before_parameters'],
                camera_draws=dict(views=len(photo_counts),counts=dict(Counter(cameras.tolist())),
                    min_per_view=min(photo_counts.values()),max_per_view=max(photo_counts.values()),
                    digest=hashlib.sha256(json.dumps(seq).encode()).hexdigest()),
                training_cuda_seconds_5k_to_10k=verify['cuda_s'],gradient_audit=gradients,
                timeline=timeline,loss=wins),seq,costs


def snapshot(d,step,key):
    dyn=d['dynamic']
    local=d['local']['dynamic']
    unique=d['unique_rows']['dynamic']
    assert d['step']==step and d['method']=='SH' and not d['counters']['smoke']
    opt=dyn[14]
    groups={g['name']:g for g in opt['param_groups']}
    coef=10 if key=='Z10' else 1
    x=step/CFG['position_lr_max_steps']
    lr=groups['xyz']['lr']
    expected=np.exp((1-x)*np.log(CFG['position_lr_init']*coef)+x*np.log(CFG['position_lr_final']))
    assert abs(lr-expected)<1.e-10
    tags=dyn[18].numpy().ravel()
    uid=unique['uid'].numpy().ravel()
    born=local['birth'].numpy().ravel()
    line=opt['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    assert len(np.unique(uid))==len(uid) and len(uid)==len(tags)
    assert np.array_equal(born==0,uid<START['all']['init'])
    otp=expit(dyn[6].detach().numpy().ravel())
    sig=100*np.exp(dyn[4].detach().numpy()).max(1)/r.fac
    conf=local['confidence'].numpy().ravel()
    denom=dyn[13].detach().numpy().ravel()
    grad=dyn[11].detach().numpy().ravel()
    def moment(group):
        i,=groups[group]['params']
        return opt['state'][i]['exp_avg_sq'].numpy().reshape(len(uid),-1).sum(1)
    xyz2,opacity2=moment('xyz'),moment('opacity')
    for a in (otp,sig,conf,denom,grad,xyz2,opacity2):
        assert np.isfinite(a).all() and len(a)==len(uid)
    idx=hashlib.sha256()
    for a in (uid,tags,line,born):
        idx.update(a.tobytes())
    detail={}
    for t in [*ACTORS,None]:
        m=tags==t if t else tags>0
        original=born[m]==0
        v=otp[m]
        k=name(t)
        detail[k]=dict(n=count(m),seed=START[k]['init'],original=count(original),new=count(~original),
            uid_roots=len(np.unique(line[m])),alpha=values(v),sigma_cm=values(sig[m]),conf=values(conf[m]),
            eligible=count(conf[m]>=GATE),above5=count(v>.05),belowHalf=count(v<.005),belowCut=count(v<1/255),
            near1=count(abs(v-.01)<.001),over10cm=count(sig[m]>10),sampled_for_growth=count(denom[m]>0),
            gradient_accumulator_nonzero=count(grad[m]>0),xyz_adam2_nonzero=count(xyz2[m]>0),
            opacity_adam2_nonzero=count(opacity2[m]>0))
    assert sum(detail[name(t)]['n'] for t in ACTORS)==len(uid)
    if key=='Z10':
        frozen=read(D/f'track_{step}.json')
        for k,v in detail.items():
            for field in ('n','above5','belowHalf','belowCut','eligible','over10cm','near1'):
                assert v[field]==frozen['actors'][k][field],(step,k,field)
    return dict(count=len(uid),uid_order=idx.hexdigest(),next_uid=int(unique['next_uid']),
                rejected=int(local['rejected_births']),actors=detail,lr=lr,lr_cm=lr*100/r.fac)


def contribution(folder,meta,d):
    # Apply the same pinned replay as the 5K diagnostics to the already verified CPU object.
    # The only adapter retains each contributing dynamic row index for accumulation.
    source=inspect.getsource(r.restore)
    tail=source[source.index("    assert state['step']==actual"):]
    code='def unpack(state,actual,expected,rt,cfg,s=1):\n'+tail
    sampler=inspect.getsource(r.samples)
    assert sampler.count('np.full(tile.sum(),-1)')==1
    ns=dict(vars(r))
    exec(code+'\n'+sampler.replace('np.full(tile.sum(),-1)','indices'),ns)
    a=ns['unpack'](d,10000,meta['checkpoint'],seed.D,CFG)
    fields={}
    tags=d['dynamic'][18].numpy().ravel()
    op=expit(d['dynamic'][6].detach().numpy().ravel())
    local=d['local']['dynamic']
    for t in ACTORS:
        sel=(tags==t)&(op>=1/255)
        assert np.array_equal(op[sel],a['dyn'][t]['op'])
        fields[t]=(local['birth'].numpy().ravel()[sel],local['confidence'].numpy().ravel()[sel])
    del local
    d.clear()
    gc.collect()
    sums={}; bank={}; error=[]
    for v in b.idx['rows']:
        if v['usable']<30:
            continue
        t=v['tag'];car=a['dyn'][t];num=len(car['op'])
        weights=bank.setdefault(t,np.zeros(num))
        for cam in (1,v['side']):
            f=v['name']+f'_{cam}.npz'
            ref=r.R/'ref'/f;trial=folder/'rays'/f
            assert sha(ref)==b.rays[f] and sha(trial)==meta['rays'][f]
            with np.load(ref) as raw,np.load(trial) as saved:
                sel=raw['valid'];uv=raw['uv'][sel];target=saved['owner'][sel,0]
            ray,p,_,owners,ii=ns['samples'](a,uv,cam,v['raw'])
            w=np.zeros(len(p))
            cuts=np.r_[0,np.bincount(ray,minlength=len(uv)).cumsum()]
            for lo,hi in zip(cuts,cuts[1:]):
                if hi<=lo:continue
                trans=np.cumprod(1.-p[lo:hi])
                k=count(trans>=1.e-4)
                if k:w[lo:lo+k]=p[lo:lo+k]*np.r_[1.,trans[:k-1]]
            own=(owners==t)&(w>0)
            expected=np.bincount(ray[own],w[own],minlength=len(uv))
            error.extend(np.abs(target-expected))
            weights+=np.bincount(ii[own],w[own],minlength=num)
            sums.setdefault(t,[]).append([len(uv),count(own)])
    assert len(error)==12718 and np.mean(error)<.0002
    out={}
    for t,m in bank.items():
        car=a['dyn'][t];n,terms=np.sum(sums[t],axis=0)
        born,conf=fields[t]
        mass=m.sum()
        assert mass>0
        cover=int(np.searchsorted(np.cumsum(np.sort(m)[::-1]),.9*mass)+1)
        def share(valid):
            return float(m[valid].sum()/mass)
        out[name(t)]=dict(rays_both_views=int(n),owner=float(mass/n),ever_nonzero=count(m>0),cover90=cover,
            effective_rows=float(mass**2/(m@m)),mean_terms=float(terms/n),mass_new=share(born>0),
            mass_above5=share(car['op']>.05),mass_eligible=share(conf>=GATE),
            mass_over10cm=share(car['size']>.10),weighted_cm=float(100*(m@car['size'])/mass))
    return dict(actors=out,observations=len(error),owner_error_mean=float(np.mean(error)),
                owner_error_max=float(np.max(error)),rays_sha256=sha(b.REF))


def run(key):
    job,run,folder=locations(key)
    summary,seq,loss=logs(key)
    info=read(run/'verified_z.json')
    meta=read(folder/'manifest.json')
    checkpoint=run/'complete_010000.pt'
    assert meta['step']==10000 and Path(meta['checkpoint_path'])==checkpoint
    assert meta['status']=='PASS' and meta['views']==117
    z,h5,_=seed.load_state(job/'formal_SH/complete_005000.pt')
    assert h5==info['parent']
    left=snapshot(z,5000,key)
    del z
    gc.collect()
    z,h,_=seed.load_state(checkpoint)
    assert h==info['sha256']==meta['checkpoint']
    right=snapshot(z,10000,key)
    assert right['count']==summary['timeline']['final']
    same=(left['uid_order']==right['uid_order'] and left['next_uid']==right['next_uid'])
    summary['timeline']['same_ids_and_no_new_uid_after5k']=same
    if summary['timeline']['first_cap'] and summary['timeline']['first_cap']<=5000:
        assert same
    print(key,'timeline',summary['timeline'],flush=True)
    visible=contribution(folder,meta,z)
    print(key,'T_alpha',visible['owner_error_mean'],visible['actors']['a17'],flush=True)
    return dict(label=key,source=PINS,protocol=PROTOCOL,checkpoint=h,parent=h5,manifest=sha(folder/'manifest.json'),
                start5k=left,end10k=right,visible=visible,**summary),seq,loss


def compare(old,base,before,new,trial,after):
    assert old['seed']==new['seed'] and len(base)==len(trial)==10000  # static initialization
    def mismatch(i):
        return sum(x[i]!=y[i] for x,y in zip(base,trial))
    diff={k:mismatch(i) for i,k in enumerate(['step','raw','camera','time_shift','pose_timestamp'])}
    matched=np.array([x==y for x,y in zip(base,trial)])
    compare_loss={}
    for left,right in WINDOWS:
        sl=slice(left-1,right);mask=matched[sl]
        delta=(after[sl]-before[sl])[mask]
        compare_loss[f'{left}-{right}']=dict(total=right-left+1,matched=len(delta),
           mean_delta=float(delta.mean()) if len(delta) else None,lower=count(delta<0),higher=count(delta>0))
    actors={}
    for k in old['end10k']['actors']:
        a,z=[x['end10k']['actors'][k] for x in (old,new)]
        row=dict(n=[a['n'],z['n']],eligible=[a['eligible'],z['eligible']],above5=[a['above5'],z['above5']],
                 p50_sigma_cm=[a['sigma_cm'][1],z['sigma_cm'][1]] if a['n'] and z['n'] else None)
        if k in old['visible']['actors']:
            v,w=[x['visible']['actors'][k] for x in (old,new)]
            row.update(cover90=[v['cover90'],w['cover90']],mean_terms=[v['mean_terms'],w['mean_terms']],
                owner=[v['owner'],w['owner']],effective_rows=[v['effective_rows'],w['effective_rows']])
        actors[k]=row
    return dict(order=[old['label'],new['label']],mismatches=diff,matched=count(matched),
                losses=compare_loss,actors=actors)


def historical():
    assert sha(HISTORY)==BASE_SHA
    hist=read(HISTORY)
    assert hist['paired']['matched']==10000
    for label in ('Z10','L10'):
        ref=hist[label]
        old_sources=ref['source']
        assert old_sources['usage.py']==sha(B12/'usage.py')
        assert all(v==old_sources[k] for k,v in PINS.items() if k!='usage.py')
        job,run,folder=locations(label)
        assert ref['manifest']==sha(folder/'manifest.json')
        assert ref['checkpoint']==read(folder/'manifest.json')['checkpoint']
        assert ref['parent']==read(job/'complete.json')['sha256']
    # Re-read L10 step identities and total losses for paired comparisons, not the full checkpoints.
    log,seq,loss=logs('L10')
    old=hist['L10']
    assert all(old[k]==v for k,v in log.items() if k!='timeline')
    assert all(old['timeline'][k]==v for k,v in log['timeline'].items())
    return hist,seq,loss


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    hist,seq,loss=historical()
    old=hist['L10']
    if a.check:
        self_pair=compare(old,seq,loss,old,seq,loss)
        assert self_pair['matched']==10000 and self_pair['losses']['5001-10000']['mean_delta']==0
        print('BASELINE_CHECK_OK',BASE_SHA,old['timeline']['first_cap'])
        return
    init,_=scale_init()
    new,draws,vals=run('K10')
    new['actor_scale']=init
    paired=compare(old,seq,loss,new,draws,vals)
    assert paired['matched']==10000 and not any(paired['mismatches'].values()),paired['mismatches']
    assert new['checkpoint']!=old['checkpoint'] and old['parent']!=new['parent']
    data=dict(Z10=hist['Z10'],L10=old,K10=new,paired=paired,baseline_sha256=BASE_SHA,
              protocol='Primary comparison L10 to K10. Z10 is a fixed historical reference. Seed is the static init receipt. Dynamic scaling checked separately.')
    write(B/'usage_10000.json',data)
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    main()
