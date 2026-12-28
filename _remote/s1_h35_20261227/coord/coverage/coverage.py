"""Read-only physical road coverage follow-up. Run with hyporender-cpu after scale_z/views/score.py road.
    python -Bu coverage.py 15000
    python -Bu coverage.py 20000 [25000 30000 35000]
Includes the original H15 and permanently freezes the Z15 undercovered samples.
No training, CUDA, model access, new image files or changes to previous experiments.
"""
import sys,os,json,hashlib,argparse
from pathlib import Path
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
BASE=Path(__file__).resolve().parent
B=BASE.parents[1]
sys.path.insert(0,str(B/'scale_z/views'))
import bindings as z
import numpy as np
import cv2
cv2.setNumThreads(1)
m=z.mod('road_legacy_read',z.EVAL/'road.py')
d=m.ds
read,sha=z.read,z.sha
K=(1,3)
C={1:'front',3:'right'}
PAIRS={}
GRIDS=d.grids(d.load_meta())
for i in d.FOUR:
    PAIRS[i]=np.intersect1d(*[GRIDS[i,k]['native']['beam'] for k in K],return_indices=True)
KEYS=np.array([(i,int(v)) for i in d.FOUR for v in PAIRS[i][0]],dtype=np.int32)
assert KEYS.shape==(890,2)
REF=read(z.B6/'records/rgb_check.json')
RGB=Path(REF['cache'])
assert sha(RGB/'manifest.json')==REF['manifest_sha256']
FILES=read(RGB/'manifest.json')
H_RGB={f"{r['raw']:03}_{r['camera']}":r['hashes']['H15'] for r in read(z.B6/'records/hires_color.json')['views']}
H_MAN=read(m.H15/'manifest.json')
assert H_MAN['checkpoint']==z.H15

def stepfiles(n):
    tag=str(n);root=z.J/'scale_z'/tag/'eval'
    rec=z.verify(root,tag,full=False)
    score=z.HERE/'records'/('road_'+tag+'.json')
    road=read(score)
    assert road['status']=='PASS' and road['step']==n and road['checkpoint']==rec['checkpoint']
    assert road['manifest_sha256']==sha(root/'manifest.json')
    assert road['baseline_checkpoint']==z.H15 and road['scorer']==sha(z.EVAL/'road.py')
    assert road['source']==sha(z.HERE/'score.py') and road['labels']==['H15','Z'+tag[:-3]]
    return root,rec,road,sha(score)

def gt(i,k):
    key='holdout/physical/'+m.stem(i,k)+'.u8'
    assert sha(RGB/key)==FILES[key]
    rgb=np.fromfile(RGB/key,'u1').reshape(640,960,3)
    ref=d.V[i,d.CAM[k]]['image']
    assert np.array_equal(rgb[::2,::2],cv2.imread(ref,1)[:,:,::-1])
    return rgb

def pic(root,i,k,rec,corrected):
    name=m.stem(i,k);f=name+'.png'
    if rec is None:
        path=root/('corrected' if corrected else 'pred')/f
        digest=H_RGB[name] if corrected else H_MAN['files'][name+'.npz']['prediction']
    else:
        path=root/('corrected' if corrected else '')/f
        digest=rec['files'][f]['corrected' if corrected else 'native']
    assert sha(path)==digest
    a=cv2.imread(str(path),1)[:,:,::-1]
    assert a.shape==(640,960,3)
    return a

def actor_core(i,k):
    key=f'{i:03}_{k}';p=d.H/'pre'/(key+'.npz')
    assert sha(p)==d.PRE['views'][key]['sha']
    with np.load(p) as a:
        vehicle=(a['o']==4)&np.isin(a['sem'],range(13,19))&a['valid']
    return cv2.erode(vehicle.astype('B'),np.ones((5,5),'B')).astype(bool)

def largest(mask):
    n,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('B'),connectivity=8)
    if n==1:return 0
    return int(stats[1:,4].max())

def quant(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    vals=np.percentile(x,[0,10,50,90,100])
    return dict(zip(('min','p10','median','p90','max','mean'),map(float,[*vals,x.mean()])))

def alpha(a):
    return dict(n=len(a),lt10=int((a<.1).sum()),lt25=int((a<.25).sum()),
                lt40=int((a<.4).sum()),lt50=int((a<.5).sum()),stats=quant(a))

def consensus(info):
    # Rows are 890 beam pairs, columns are front and front-right respectively.
    ok=(info['alpha']>=.5)
    legal=abs(info['dz'])<=.15+.025*info['target']
    return ok.all(1),(ok&legal).all(1)

def pair_fields(i,k,data,grid='native'):
    index=PAIRS[i][1 if k==1 else 2]
    v=GRIDS[i,k][grid];x,y,t=[v[q][index] for q in ('x','y','z')]
    assert np.array_equal(v['beam'][index], PAIRS[i][0])
    return {layer:dict(x=x,y=y,target=t,alpha=data[a][y,x],dz=data[depth][y,x]-t)
            for layer,(depth,a) in d.LAYERS.items()}

def allpairs(root,rec):
    data={domain:{name:[] for name in d.LAYERS} for domain in ('native','raster')}
    for i in d.FOUR:
        both=[]
        for k in K:
            v=m.maps(root,i,k,rec)
            both.append({domain:pair_fields(i,k,v,domain) for domain in data})
        for domain,ar in data.items():
            for name in ar:
                a,b=[r[domain][name] for r in both]
                ar[name].append({key:np.column_stack([a[key],b[key]]) for key in a})
    return {domain:{name:{key:np.concatenate([v[key] for v in blocks]) for key in blocks[0]}
             for name,blocks in ar.items()} for domain,ar in data.items()}

def stats(a,sel):
    state={}
    for name,v in a.items():
        mask,good=consensus(v)
        aa=v['alpha'][sel];dz=v['dz'][sel];z0=v['target'][sel]
        sides={}
        for j,k in enumerate(K):
            aa1,err,t=aa[:,j],dz[:,j],z0[:,j]
            sides[C[k]]=dict(alpha=alpha(aa1),signed_z_error_m=quant(err),
              target_m=quant(t),expected_z_m=quant(err+t),
              mae_m=float(np.mean(abs(err))),within_tol_no_alpha=int((abs(err)<=.15+.025*t).sum()))
        state[name]=dict(both_covered=int(mask[sel].sum()),both_ok=int(good[sel].sum()),
                       both_lt50=int((aa<.5).all(1).sum()),any_lt10=int((aa<.1).any(1).sum()),
                       both_tol_no_alpha=int((abs(dz)<=.15+.025*z0).all(1).sum()),sides=sides)
    return state

def rgb_score(pred,real):
    pred=pred.astype(float);real=real.astype(float)
    delta=pred-real
    y=np.array([.299,.587,.114])
    return dict(n=len(real),rgb_mean=pred.mean(axis=0).tolist(),mae_255=float(np.mean(abs(delta))),
                bias_Y=float((delta@y).mean()),p90_abs_Y=float(np.percentile(abs(delta@y),90)))

def local(root,rec,i,k,x,y):
    fields=m.maps(root,i,k,rec)
    q=fields['static_alpha'];qa=fields['alpha'];qd=fields['delete_alpha']
    real=gt(i,k)
    corr=pic(root,i,k,rec,True)
    native=pic(root,i,k,rec,False)
    near=np.zeros_like(q,dtype='B');near[y,x]=1
    core=np.repeat(np.repeat(actor_core(i,k),2,0),2,1)
    box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())]
    patch=near.copy()
    patch[y.min():y.max()+1,x.min():x.max()+1]=1
    area={}
    for label,w in [('exact',near>0),('box',patch>0),('union_7x7',cv2.dilate(near,np.ones((7,7),'B'))>0)]:
        area[label]=dict(n=int(w.sum()),core_overlap=int((w&core).sum()),
            static_alpha=alpha(q[w]),visible_lt50=int((qa[w]<.5).sum()),delete_lt50=int((qd[w]<.5).sum()),
            largest_lt50_8conn=largest(w&(q<.5)),largest_lt10_8conn=largest(w&(q<.1)),
            gt_rgb=real[w].mean(axis=0).tolist(),corrected=rgb_score(corr[w],real[w]),
            native=rgb_score(native[w],real[w]))
    viewed={}
    for w in (3,7,17):
        count=cv2.boxFilter((q<.5).astype('f'),-1,(w,w),normalize=False)[y,x]
        viewed[w]=dict(share_lt50=float(count.mean()/w**2),all_lt50=int((count==w*w).sum()))
    if rec is not None:
        with np.load(root/'depth'/(m.stem(i,k)+'.npz')) as f:deleted=f['delete_rgb']
        for label,w in [('exact',near>0),('box',patch>0)]:
            area[label]['a3_removal_vs_render']=rgb_score(deleted[w],corr[w])
    return dict(xyxy=box,per_window=viewed,domains=area),corr[y,x].astype(float),real[y,x].astype(float)

def local_pair(root,rec,i,x,y):
    details={};col=[];truth=[]
    for j,k in enumerate(K):
        a,p,r=local(root,rec,i,k,x[:,j],y[:,j])
        details[C[k]]=a
        col.append(p);truth.append(r)
    gap=col[1]-col[0];gtgap=truth[1]-truth[0]
    y601=np.array([.299,.587,.114])
    details['right_minus_front']=dict(real_Y=float((gtgap@y601).mean()),render_Y=float((gap@y601).mean()),
        signed_RGB_residual_mae=float(np.mean(abs(gap-gtgap))))
    return details

def deletion(root,rec,summary,label):
    bins={k:[] for k in m.GROUPS};worst={k:[] for k in bins}
    for i,k in d.PAIRS:
        core=actor_core(i,k)
        p=root/'depth'/(m.stem(i,k)+'.npz')
        assert sha(p)==(rec['depth'][p.name] if rec else m.ARCHIVE['files']['H15/'+p.stem])
        with np.load(p) as f:
            a=f['delete_alpha'].astype(float).reshape(320,2,480,2).mean((1,3))
        group=m.group(i,k)
        bins[group].append(a[core])
        worst[group].append([largest(core&(a<.1)),largest(core&(a<.5)),i])
    out={}
    for k,a in bins.items():
        val=np.concatenate(a);s=summary[k]
        item=s['by_method'][label]
        assert len(val)==s['core'] and (val<.1).sum()==item['weak']
        out[k]=dict(core=alpha(val),peak_hole_and_raw=max((r[0],r[2]) for r in worst[k]),
            peak_below50_and_raw=max((r[1],r[2]) for r in worst[k]),
            old_supported=s['supported'],old_ok=item['strong_supported'],old_covered=item['high_supported'])
    allval=np.concatenate([x for g in bins.values() for x in g])
    out['all']=alpha(allval)
    return out

def dual(results):
    out={}
    for label,groups in results.items():
        out[label]={}
        for name in ('old','new','old_common','new_common'):
            rows=[v[name] for v in groups.values()]
            n=sum(r['n'] for r in rows);a=sum(r['alpha50'] for r in rows);ok=sum(r['pass_count'] for r in rows)
            out[label][name]=dict(n=n,covered=a,passed=ok,
                mae_if_alpha50_m=sum(r['alpha50']*r['mae_if_alpha50'] for r in rows)/a)
    return out

def pack(i):
    root,rec,road,pin=stepfiles(i)
    base=m.H15
    old=allpairs(base,None)
    trial=allpairs(root,rec)
    first=trial if i==15000 else allpairs(*stepfiles(15000)[:2])
    anchor=first['native']['static']
    fixed=~consensus(anchor)[0]
    assert fixed.sum()==44 and np.all(KEYS[fixed,0]==69)
    lbl=road['labels'][1]
    methods=[('H15',old,base,None),(lbl,trial,root,rec)]
    ids={label:consensus(a['native']['static'])[0] for label,a,p,r in methods}
    newmiss=ids['H15']&~ids[lbl]; gain=~ids['H15']&ids[lbl]
    data={}
    for label,a,path,r in methods:
        checks={}
        for domain,key in [('native','primary'),('raster','sensitivity')]:
            checks[domain]={}
            for layer,v in a[domain].items():
                valid,ok=consensus(v)
                expected=road['visible'][key][layer]['inside_both']['by_method'][label]
                assert valid.sum()==expected['covered'] and ok.sum()==expected['both_ok']
                checks[domain][layer]=dict(covered=int(valid.sum()),both_ok=int(ok.sum()),
                  any_lt10=int((v['alpha']<.1).any(1).sum()),
                  undercoverage_by_raw={str(i):int((~valid&(KEYS[:,0]==i)).sum()) for i in d.FOUR},
                  fixed_undercoverage=int((~valid&fixed).sum()),fixed_ok=int((ok&fixed).sum()))
        patch=local_pair(path,r,69,anchor['x'][fixed],anchor['y'][fixed])
        data[label]=dict(all_pairs=checks,frozen=stats(a['native'],fixed),patch=patch,
              deletion_core=deletion(path,r,road['delete']['summary'],label))
    change=dict(old_cover_lost=int(newmiss.sum()),old_cover_gained=int(gain.sum()),
       shared_low=int((~ids['H15']&~ids[lbl]).sum()),z15_low_now_covered=int((fixed&ids[lbl]).sum()),
       outside_frozen_now_low=int((~fixed&~ids[lbl]).sum()))
    result=dict(step=i,labels=road['labels'],status='CPU_PASS',method_sha=sha(__file__),
      trial_manifest=road['manifest_sha256'],trial_checkpoint=rec['checkpoint'],H15=z.H15,
      scores_sha=pin,frozen_Z15_road_sha=sha(z.HERE/'records/road_15000.json'),
      frozen=dict(n=44,raw=69,ids=KEYS[fixed,1].tolist(),
          signature=hashlib.sha256(np.column_stack([KEYS[fixed],anchor['x'][fixed],anchor['y'][fixed]]).astype('<i4').tobytes()).hexdigest()),
      transitions=change,results=data,deletion_depth=dual(road['dual_reference']['results']),
      notes=['Fixed cohort selected by Z15 static coverage failure in either camera among 890 returns. Frozen pixel coordinates are evaluated unchanged, alongside all 890 pairs at every step.',
             'Static, visible and a3-deleted optical expected depth: primary floor(uv+0.5), alternate floor(uv). Both alpha >=0.5 and both errors <=0.15+0.025Z metres for a hit. Fixed-depth errors include low alpha and are diagnostic only.',
             'All patch RGB is the actual full unedited composite against rectified real RGB. Corrected applies the same frozen H15 response to both. Native has no response. Y weights 0.299/0.587/0.114. H15 has no archived deleted RGB.',
             'Box and union_7x7 each use distinct image pixels once. Neighborhood fractions average per beam, hence can count overlapping pixels. Largest uses 8-connectivity within its stated domain.',
             'Deleted a3 core = original 480 eroded vehicle, 2x2 mean alpha per cell. Weak <.1, low <.5. Comparisons use the same old and new repeated-road proxies for both models. No post-removal RGB or dense depth truth.'])
    dest=BASE/f'coverage_{i}.json'
    z.save(dest,result)
    print(dest,sha(dest),change,flush=True)
    for label,q in data.items():
        print(label,'deletion',q['deletion_core']['all'],'patch',q['patch']['right_minus_front'])
        for name in C.values():
            print(label,name,q['patch'][name]['domains']['box']['static_alpha'],q['frozen']['static']['sides'][name]['mae_m'])
    print(result['deletion_depth'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('steps',type=int,nargs='+',choices=z.FORMAL[1:])
    for i in p.parse_args().steps:pack(i)

