"""Fixed-depth-channel probes on the original matched evaluation rays. No model loading.
Usage after the 5K capture: CUDA_VISIBLE_DEVICES='' <hyporender-cpu>/bin/python -Bu layers/readout.py A S1 S2 [S3]
"""
import os,sys,resource,hashlib,json
from pathlib import Path
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
resource.setrlimit(resource.RLIMIT_AS,(1400<<20,resource.getrlimit(resource.RLIMIT_AS)[1]))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'score'))
import bridge as b
from bridge import sha,read,k
R=b.z.R
PINS={'base_code/pair_render.py':'252ece576d1b3d8574ccdb780685fb904c801791d5827d512602e1669c8978cc',
 'engine/gaussian_renderer/__init__.py':'dd06498822187e428c7b5db15b80e93ca88a5bef1cf88ad0ed82bce8508f551a',
 'code/rendering.py':'ef666039431cf1a238acad2e4d85e92e5efb21e754386c668df70947a3728468',
 'base_code/pair_losses.py':'4eb6e773316c1f50f0ff559ee3616aacb48b337e863ff6c0d4ace00bd5635b6d',
 'engine/utils/paper_losses.py':'c56580cb502c8722c090dc8ae94b432f0ccd81d8811daa90f81b701a350053d8',
 'engine/utils/hybrid30k_losses.py':'f324f08662f02f7ee1e57e738c7cf3262e9c553f401fe6c06d0e9fa8cd15b837',
 'config_C.json':'d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578',
 'inputs/transform_matrix.txt':'0c4731e2d3b60d88570ec9e9744fa5b518654fc9afcfe3afa20d2c5e3d700ce6'}
assert all(sha(R/k)==v for k,v in PINS.items())
cfg=read(R/'config_C.json')
S=float(np.linalg.norm(np.loadtxt(R/'inputs/transform_matrix.txt')[:3,0]))
assert abs(S*cfg['editable_raster_unit_scale']-1)<1e-6 and cfg['depth_blend_mode']==0
assert cfg['paper_lambda_depth']==.1 and cfg['lidar_decay']==1.
assert 'depth=1/(alpha/depth.clamp_min(1e-5)+(1-alpha)/900).clamp_min(1e-5)' in (R/'base_code/pair_losses.py').read_text()
assert 'gate.sparse(cam.pts_depth.cuda(),labels)' in (H.parent/'supervision.py').read_text()
assert sha(H.parent/'supervision.py')=='2c8db55493c3d12c02d84a6280ef7e55a8e99661c7ac886ca21bd8e57624b62d'
ROWS=[r for r in k.INDEX['rows'] if r['usable']>=30]
assert len(ROWS)==48 and sum(r['usable'] for r in ROWS)==6359
EPS=1e-5
FLOW=('A','S1','S2','S3')
def load(t):
    arm=b.arm(t)
    rows=[]
    for r in ROWS:
        data=[]
        for j in [1,r['side']]:
            key=r['name']+f'_{j}.npz'
            ref=k.REF/key
            assert sha(ref)==k.RAYS[key]
            with np.load(ref,allow_pickle=False) as f:
                valid=f['valid']; n=int(valid.sum())
                assert n==r['usable']
                row=dict(gt=f['z'][valid],beam=f['beam'][valid],core=f['core'][valid])
            with np.load(arm.path(key),allow_pickle=False) as f:
                assert set(f.files)==set(k.KEYS)
                row.update({name:f[name][valid,0].astype('d') for name in k.KEYS})
            data.append(row)
        assert np.array_equal(data[0]['beam'],data[1]['beam'])
        rows.append(dict(name=np.repeat(r['name'],n),actor=np.repeat(r['actor'],n),pair=np.repeat(r['pair'],n),
                    **{name:np.stack([w[name] for w in data],1) for name in row}))
    x={n:np.concatenate([r[n] for r in rows]) for n in rows[0]}
    assert x['z'].shape==(6359,2)
    for field in k.KEYS:assert np.isfinite(x[field]).all()
    return x,arm.manifest,arm.checkpoint
def count(x):return int(np.count_nonzero(x))
def avg(x):
    return round(float(x.mean()),7) if x.size else None
def vect(x):return np.round(x,7).tolist()
def blend(z,a):return 1./(a/(S*z)+(1-a)/900)
def dist(z,a,y):return np.abs(1/(blend(z,a)+EPS)-1/(S*y+EPS))
def compute(x):
    z,a,own,sta,solo,sa,y=[x[k] for k in ('z','alpha','owner','static','solo_z','solo_alpha','gt')]
    assert (a>.01).all() and (a<1).all() and (z*S>1e-5).all() and (y>1).all()
    assert (own>=0).all() and (sta>=0).all()
    other=a-own-sta
    assert other.min()>-1e-5
    # The summed dynamic-other weight closes the three-way budget up to float32 roundoff.
    weights=np.stack([own,sta,np.maximum(0.,other)],2)
    D=blend(z,a)
    assert (1/D>1.e-5).all()
    B=D/S
    tol=.15+.025*y
    cov=a>=.5; sc=sa>=.5
    hit=cov&(abs(z-y)<=tol); sh=sc&(abs(solo-y)<=tol)
    far=cov&(z-y>tol); sf=sc&(solo-y>tol)
    near=cov&(y-z>tol); sn=sc&(y-solo>tol)
    assert np.all(hit|far|near|~cov) and np.all(sh|sf|sn|~sc)
    # Solve B = y holding alpha fixed. This is the conditional depth minimizing
    # a hypothetical per-pixel inverse-depth residual, not the actual trained optimum.
    goal=a/(1/y-(1-a)*S/900)
    assert np.max(abs(blend(goal,a)/S-y))<1e-10
    loss=dist(z,a,y)
    # Local directional derivative of the unweighted inverse-depth L1 term.
    # Shift *all* Z features within one owner by +1 m while weights remain fixed.
    # For group mass W, conditional depth changes by W/alpha. 1/D is affine in 1/Z.
    sens=np.sign(B-y)[:,:,None]*weights*((D/(D+EPS))**2/(S*z*z))[:,:,None]
    step=1e-5
    safe=abs(z-goal)>step*2
    err=0.
    for g in range(3):
        ds=step*weights[:,:,g]/a
        finite=(dist(z+ds,a,y)-dist(z-ds,a,y))/(2*step)
        err=max(err,float(abs(finite[safe]-sens[:,:,g][safe]).max()))
    assert err<1e-7
    x.update(goal=goal,blend=B,loss=loss,sens=np.abs(sens),weights=weights,
         covered=cov,sc=sc,ok=hit,sh=sh,far=far,sf=sf,near=near,sn=sn,blend_hit=cov&(abs(B-y)<=tol),
         blend_far=cov&(B-y>tol),opposed=sc&cov&((B-y)*(solo-y)<0))
    solo_opposed=(far&sn)|(near&sf)
    assert not (solo_opposed&~(sc&cov)).any()
    return dict(fd_m=step,fd_abs_max=err,fd_rays=count(safe),fd_skipped_at_kink=count(~safe),
           min_scene_alpha=float(a.min()),min_other_mass=float(other.min()),max_abs_proxy_reconstruction_m=float(abs(blend(goal,a)/S-y).max()))
def detail(x,take):
    if not take.any():return dict(n=0)
    def q(name):return x[name][take]
    y,z,a,solo,sc,weights,r=[q(k) for k in ('gt','z','alpha','solo_z','sc','weights','sens')]
    s=r.sum(0)
    return dict(n=len(z),mean_gt_m=avg(y),solo_covered=count(sc),solo_bias_m=avg((solo-y)[sc]),
        scene_bias_m=avg(z-y),blend_bias_m=avg(q('blend')-y),
        scene_minus_solo_m=avg((z-solo)[sc]),blend_minus_scene_m=avg(q('blend')-z),
        goal_minus_gt_m=avg(q('goal')-y),inverse_l1=avg(q('loss')),alpha=avg(a),
        mass=vect(weights.mean(0)),local_share=vect(s/s.sum()) if s.sum() else None,
        opposed=count(q('opposed')),owner_weight_lost=avg(q('solo_alpha')-q('owner')))
def table(x,m,rich=False):
    n=count(m); h=x['ok'];s=x['sh'];u=x['far'];v=x['sf']; sc=x['sc'];c=x['covered'];bm=x['blend_hit']
    mask=[u&v,u&s,u&x['sn'],u&~sc]
    assert np.array_equal(sum(q.astype('i') for q in mask),u.astype('i'))
    def w(a):return count(a&m)
    out=dict(n=n,solo_hit=w(s),scene_hit=w(h),blended_hit=w(bm),weak=w(~c),near=w(x['near']),far=w(u),
            far_also_solo=w(mask[0]),far_solo_good=w(mask[1]),far_solo_near=w(mask[2]),far_solo_weak=w(mask[3]),
            good_to_blend_far=w(h&x['blend_far']),blend_added=w(bm&~h),blend_lost=w(~bm&h),
            direction_flip=w(c&((x['z']-x['gt'])*(x['blend']-x['gt'])<0)),
            opposed_among_solo_hits_and_far=w(mask[1]&x['opposed']))
    if rich:
        out.update(covered=detail(x,m&c),scene_far_solo_far=detail(x,m&mask[0]),
           scene_far_solo_good=detail(x,m&mask[1]),scene_far_solo_weak=detail(x,m&mask[3]),
           scene_far_solo_near=detail(x,m&mask[2]))
    return out
def groups(x):
    n=x['name']; a=x['actor']; p=x['pair']
    g={'all':np.ones(len(a),bool),'both_core':x['core'].all(1),'FR':p=='FR','LF':p=='LF',
       'without_a3':a!='a3','without_a7':a!='a7','without_a11':a!='a11','without_a19':a!='a19'}
    g.update({key:a==key for key in np.unique(a)})
    g.update({key:n==key for key in np.unique(n)})
    return g
def report(x,row,name):
    both=np.repeat(row[:,None],2,axis=1);front=both.copy(); front[:,1]=False
    def hit(field):return count(row&x[field].all(1))
    details=(name in ('all','FR','LF','a3','a7','a17','079_FR_a3','094_FR_a3') or name.endswith('_a17'))
    far=row&x['far'].any(1)
    rr=dict(n=count(row),scene_hit=hit('ok'),solo_hit=hit('sh'),blended_hit=hit('blend_hit'),
         scene_far=count(far),scene_far_both_solo_good=count(far&x['sh'].all(1)),
         far_same_camera_solo_far=count(row&(x['far']&x['sf']).any(1)),
         far_same_camera_solo_weak=count(row&(x['far']&~x['sc']).any(1)),
         scene_only=count(row&x['ok'].all(1)&~x['sh'].all(1)),solo_only=count(row&~x['ok'].all(1)&x['sh'].all(1)))
    return dict(pairs=rr,front=table(x,front,details),side=table(x,both&~front,details),both_views=table(x,both,True) if details else None)
def changes(a,b,m):
    assert np.array_equal(a['name'],b['name']) and np.array_equal(a['beam'],b['beam']) and np.array_equal(a['gt'],b['gt'])
    def flip(field):
        u,v=a[field].all(1),b[field].all(1)
        return [count(m&~u&v),count(m&u&~v)]
    def side(mask):
        x,y=a['far'],b['far'];u,v=a['sf'],b['sf'];h,g=a['sh'],b['sh']
        return dict(far_fixed=count(mask&x&~y),far_new=count(mask&~x&y),
            solo_far_to_good=count(mask&u&g),solo_good_to_far=count(mask&h&v),
            still_far_despite_solo_fix=count(mask&x&y&u&g),
            scene_far_fixed_solo_stays_good=count(mask&x&~y&h&g),
            scene_far_added_solo_stays_good=count(mask&~x&y&h&g))
    front=np.column_stack([m,np.zeros_like(m)])
    return dict(scene=flip('ok'),solo=flip('sh'),blended=flip('blend_hit'),front=side(front),side=side(front[:,::-1]))
def write(name,data):
    out=H/name
    buf=(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n').encode()
    if out.exists():
        assert out.read_bytes()==buf
    else:
        tmp=H/(name+'.tmp.'+str(os.getpid()))
        with tmp.open('xb') as f:f.write(buf)
        os.replace(tmp,out)
    return sha(out)
def main(tags):
    assert tags and all(t in FLOW for t in tags)
    b.configure('S1')
    prior=None
    for t in tags:
        x,manifest,checkpoint=load(t)
        sanity=compute(x)
        g=groups(x)
        stats={n:report(x,m,n) for n,m in g.items()}
        score=b.HERE/'records'/(t+'.json')
        if score.exists():
            q=read(score)
            assert q['checkpoint']==checkpoint and q['manifest']==manifest
            for name,group in q['groups'].items():
                assert stats[name]['pairs']['scene_hit']==group['good'] and group['n']==stats[name]['pairs']['n']
                assert stats[name]['front']['scene_hit']==group['front']['good']
                assert stats[name]['side']['scene_hit']==group['side']['good']
        prev=FLOW[FLOW.index(t)-1] if t!='A' else None
        changeset=None
        if prev:
            if prior!=prev:
                old,_,old_ck=load(prev);compute(old)
            changeset=dict(reference=prev,checkpoint=old_ck,gain_loss={n:changes(old,x,m) for n,m in g.items()})
        out=dict(arm=t,source=sha(__file__),runtime=PINS,overlay=sha(H.parent/'supervision.py'),capture=sha(b.B/'eval/capture.py'),
             checkpoint=checkpoint,manifest=manifest,ray_index=k.PINS[k.REF/'index.json'],sanity=sanity,model_units_per_m=S,
             background_m=900/S,fields=['target_owner','static','other_dynamic'],groups=stats,change=changeset)
        pin=write(t+'.json',out)
        print(t,pin,'pairs',stats['all']['pairs'],'RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        for key in ['all','a3','a17','a7','079_FR_a3','094_FR_a3']:
            r=stats[key]['both_views']
            print(key,r['far'],r['far_also_solo'],r['far_solo_good'],r['far_solo_near'],r['far_solo_weak'],r['good_to_blend_far'])
        prior,old,old_ck=t,x,checkpoint
if __name__=='__main__':main(sys.argv[1:])

