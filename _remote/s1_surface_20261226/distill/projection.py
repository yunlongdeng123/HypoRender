"""Training-only static detail transfer. Each candidate uses six other spatial queries.
Physical depth in metres, intrinsics already use integer pixel centres. No RGB supervision from photos.
"""
import os,sys,json,time,hashlib,io
from pathlib import Path
import numpy as np,cv2
from PIL import Image
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
C=HERE.parent.parent
DATA=W/HERE.parent.name/'distill'
ARCHIVE=W/'s1_visibility_loss_20261225'
T=C/ARCHIVE.name/'teacher'
sys.path[:0]=[str(T),str(T/'online')]
import online_cache as oc
from online_cache import sha,encode,fingerprint
import preview as pv
assert sha(T/'preview.py')=='bae5e4df8bce6a6b8614ffe71a6e15687d270d6d15e7ec55d74cf9b49854e310'
assert sha(T/'online/online_cache.py')=='333a0676154ae3a8f52ee3f0d4728137e1b55e3d41f8113da823ac64a03b79dc'
RUNNER=T/'viewcrafter/run.py'
ADAPTER=T/'query/view_query.py'
assert sha(RUNNER)=='168a9a073ce6623fc21af75bd0a24bfc40ed5a2158068e45878176670a23764e'
assert sha(ADAPTER)=='8b080f1a1babf0c17494f4de9b0e22b0640e4299b4f2bb04b15545b611336efe'
FIXED='d6f46e70d0297e510352d899a280dd7d805261dd6fdd5305306dec2149a76753'
A_SHA='8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
OLD_SHA='5b0c048f77b0839af5e077f98a45aa9a0271b382baced24013c1b68cd7f28fa6'
GUIDES=(0,3,6,9,12,15)
NAMES=('student','teacher','native_highpass','projected_full','projected_highpass')
def read(f):return json.loads(f.read_bytes())
def save(f,v):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
    os.replace(tmp,f)
def valuecheck(receipt,i,p,q):
    name=f'{i:03}.png'
    assert receipt['status']=='inference_complete' and receipt['ddim_steps']==50 and receipt['seed']==123
    assert receipt['gpu_forward'] and receipt['strict_load'] and receipt['checkpoint_sha256']==FIXED
    assert receipt['runner_sha256']==sha(RUNNER)
    assert receipt['input_png_sha256'][name]==sha(p/name)
    assert receipt['output_png_sha256'][name]==sha(q/name)
    im=Image.open(q/name)
    assert im.mode=='RGB' and im.size==(1024,576) and im.format=='PNG'
    tgt=np.zeros((320,480,3),'B')
    tgt[50:]=np.array(im.resize((480,270),Image.Resampling.LANCZOS))
    return tgt
def enrich(v,raw):
    # First use the preceding student's geometric/photometric eligibility verbatim.
    v['eligible'][:50]=False
    s=np.zeros((320,480),'f')
    s[50:]=pv.agreement(v['rgb'][50:],raw[50:])
    v['admit']=v['eligible']&v['seen']&(s>=.65)
    # Full high-pass filter footprint away from vehicles, empty directions and crop boundaries.
    v['context']=cv2.erode(v['eligible'].astype('B'),np.ones((11,11),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    v['guide']=v['admit'] & v['context']
    v['teacher']=raw
    r=raw.astype('f')-v['rgb']
    v['raw_delta']=r
    v['detail']=r-cv2.GaussianBlur(r,(11,11),1.5)
    return v
def archive():
    q=ARCHIVE/'road/query';out=ARCHIVE/'vc01'
    assert sha(q/'manifest.json')=='a65dfc0edef2cb048fc4796bf7a019946db67ecab4b0301987d612bee0217d5b'
    assert sha(out/'preview.json')=='4d93d2869cb365f5091d477cb26201307b600382e20c67bf3920dee6724a29d4'
    assert sha(out/'output/receipt.json')=='35ef102637a9e0842da5aa37aaf6034737906e13a1961a56b2673717406ea151'
    m=read(q/'manifest.json');pre=read(out/'preview.json');rc=read(out/'output/receipt.json')
    assert m['checkpoint_sha256']==OLD_SHA and pre['raws']==[77,78]
    ref=oc.restore(out/'cache',pre['cache'],5000,dry_run=True)
    views=[]
    for i,f in enumerate(m['frames']):
        d=f['views'];front=pv.view(q,d['front'])
        assert all(t%5!=4 for x in d.values() for t in x['trajectory_raws'])
        front['seen']=pv.project(front,pv.view(q,d['front_left']))|pv.project(front,pv.view(q,d['front_right']))
        v=enrich(front,valuecheck(rc,i,q/'teacher',out/'output'))
        with np.load(out/'target'/f'{i:03}.npz') as masks:
            assert np.array_equal(v['admit'],oc._eligible(masks))
        assert int(v['admit'].sum())==ref['samples'][i]['count']
        assert np.array_equal(v['teacher'],np.asarray(Image.open(out/'target'/f'{i:03}.png')))
        views.append(v)
    return views,m,rc
def project(a,b,src,dst):
    y,x=np.where(src);z=a['depth_m'][y,x]
    M=np.linalg.solve(b['T_source_world_from_camera'],a['T_source_world_from_camera'])
    v=M[:3,:3]@np.linalg.solve(a['K'],np.stack([x,y,np.ones_like(x)]))*z+M[:3,3,None]
    p=b['K']@v;u,w=p[:2]/np.maximum(p[2],1e-6)
    xx=u.astype(int).clip(0,478);yy=w.astype(int).clip(0,318)
    good=(u>0)&(u<479)&(w>50)&(w<319)&(p[2]>1)
    coords=[]
    for i,j in [(0,0),(0,1),(1,0),(1,1)]:
        xi=xx+i;yj=yy+j
        good&=dst[yj,xi]&(np.abs(b['depth_m'][yj,xi]-p[2])<.15+.025*p[2])
        coords.append((yj,xi,(1-np.abs(w-yj))*(1-np.abs(u-xi))))
    def interp(m):
        return sum(m[yy[good],xx[good]]*weight[good,None] for yy,xx,weight in coords)
    return y[good],x[good],interp
def compose(views,i):
    a=views[i]
    # The guide set is fixed before reading scores. Exclude self, even at an anchor.
    uses=np.zeros((320,480),'i');pool=np.zeros((320,480,6),'d')
    for j in GUIDES:
        if i==j:continue
        b=views[j]
        y,x,interp=project(a,b,a['guide'],b['guide'])
        d=np.concatenate([interp(b['raw_delta']),interp(b['detail'])],axis=-1)
        pool[y,x]+=d;uses[y,x]+=1
    ok=uses>=3
    assert not (ok&~a['admit']).any() and not (ok&a['vehicle']).any() and ok.any()
    def corrected(d):
        t=a['rgb'].copy()
        t[ok]=np.rint((t[ok]+d).clip(0.,255.)).astype('B')
        return t
    mean=pool[ok]/uses[ok,None]
    a['accept']=ok
    a['candidates']=[a['rgb'],a['teacher'],corrected(a['detail'][ok]),corrected(mean[:,:3]),corrected(mean[:,3:])]
    a['output']=a['candidates'][-1]
    assert np.array_equal(a['output'][~ok],a['rgb'][~ok])
def compare(views,mask):
    pairs=[]
    for i in range(15):
        metrics=[];counts=[]
        for j,k in [(i,i+1),(i+1,i)]:
            a,b=views[j],views[k]
            y,x,interp=project(a,b,a[mask],b[mask])
            assert len(y)>0
            counts.append(len(y))
            metrics.append(np.stack([abs(img[y,x]-interp(dst)).mean(1) for img,dst in zip(a['candidates'],b['candidates'])]).mean(1))
        pairs.append(dict(index=i,pixels=counts,mae=np.mean(metrics,0).tolist()))
    def stats(rows):
        m=np.asarray([r['mae'] for r in rows]);v=m.mean(0)
        return dict(n=len(rows),mean=v.tolist(),ratio=(v/v[0]).tolist(),improved=(m<m[:,:1]).sum(0).tolist(),wins_vs_raw=(m<m[:,1:2]).sum(0).tolist())
    return dict(pairs=pairs,all=stats(pairs),crossfit=stats([p for p in pairs if p['index'] not in GUIDES and p['index']+1 not in GUIDES]))
def detail_energy(a):
    def hp(x):return x-cv2.GaussianBlur(x,(11,11),1.5)
    ok=cv2.erode(a['accept'].astype('B'),np.ones((3,3),'B'))>0
    assert ok.any()
    return [float(np.abs(hp(img.astype('f'))[ok]).mean()) for img in a['candidates']]
def assess(views):
    assert len(views)==16
    for i in range(16):compose(views,i)
    results={k:compare(views,k) for k in ('eligible','admit','accept')}
    total=lambda key:sum(int(a[key].sum()) for a in views)
    dc=[];changes=[]
    for a in views:
        d=a['output'].astype('d')-a['rgb'];ok=a['accept']
        dc.append(d[ok].mean(0))
        changes.append([np.abs(d[ok]).mean(),np.any(d[ok]!=0,axis=1).mean()])
    costs=results['accept']
    changes=np.array(changes).mean(0)
    # 10% is an exploratory diagnostic, not permission to commit a model update.
    checks=dict(overlap=bool(total('accept')>0),vehicle_and_unselected_unchanged=True,
        adjacent_within_10pct=bool(costs['all']['ratio'][-1]<=1.1),
        non_guide_pairs_within_10pct=bool(costs['crossfit']['ratio'][-1]<=1.1),
        nonzero=bool(changes[0]>0))
    return dict(routes=NAMES,diagnostic=checks,diagnostic_pass=all(checks.values()),
        fit_positions=GUIDES,non_guide_pairs=[[i,i+1] for i in range(1,15,3)],
        sample_counts={k:total(k) for k in ('eligible','admit','guide','accept')},
        admitted_delta_mae=changes[0],fraction_active=changes[1],rgb_mean_delta=np.mean(dc,0).tolist(),
        highpass_energy=np.mean([detail_energy(a) for a in views],axis=0).tolist(),
        correspondence=results,teacher_cameras=1,teacher_times=1,teacher_positions=16,
        production_eligible=False,optimizer_steps=0)
if __name__=='__main__':
    start=time.monotonic();views,meta,receipt=archive()
    summary=assess(views)
    for k,name in [('eligible','sweep'),('admit','admitted')]:
        ref=read(T.parent/'records'/(name+'.json'))
        np.testing.assert_allclose(summary['correspondence'][k]['all']['mean'][:2],ref['mean'],atol=1e-8,rtol=0)
    summary.update(code=sha(__file__),query=sha(ARCHIVE/'road/query/manifest.json'),teacher=sha(ARCHIVE/'vc01/output/receipt.json'),
       student=meta['checkpoint_sha256'],raw=meta['raw'],cpu_seconds=time.monotonic()-start)
    save(HERE/'records/archive.json',summary)
    print(summary['sample_counts'],summary['diagnostic'])
    print('changes',summary['admitted_delta_mae'],summary['fraction_active'],summary['highpass_energy'])
    for k,v in summary['correspondence'].items():
        print(k,np.round(v['all']['mean'],4),np.round(v['crossfit']['mean'],4))

