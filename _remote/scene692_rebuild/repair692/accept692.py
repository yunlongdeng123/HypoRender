"""Predeclared acceptance of native -> Qwen -> ReCam for Waymo 692.
The three real-image streams are read only here for scoring, never for diffusion.
"""
import argparse,hashlib,json,math,sys
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import cv2
import numpy as np
from matched692 import INDEX, HERE, HI, matches, packet, sha, write

ARMS=('native','qwen','recam')
DENSE='77235fc9a48599c3686f8d3eb419332bf300a66df710a458d2080b4c21b3ca63'
RULES=dict(min_delta_psnr=.05,min_delta_ssim=.001,max_psnr_drop=.35,max_ssim_drop=.005,
    max_camera_psnr_drop=.65,max_camera_ssim_drop=.012,min_improved_views=59,
    person_mae_allowance=.005,person_roi_allowance=.006,person_structural_drop=.06,
    individual_roi_allowance=.055,cross_mae_allowance=.008,
    temporal_mae_allowance=.004,temporal_p95_allowance=.010,seam_excess=.012,
    handoff_roi_allowance=.010,missing_or_duplicate=0)
HANDOFF=set(range(114,131))


def read(p):
    return json.loads(p.read_bytes())


def verify():
    manifests={}
    paths={}
    for arm in ARMS:
        m=HERE/arm/'manifest.json'
        book=read(m)
        if arm=='native':
            assert book['checkpoint']==DENSE and book['step']==40000 and not book['rgb_reference']
        data={(r['raw'],r['camera']):r for r in book['rows']}
        assert len(book['rows'])==594 and set(data)=={(i,c) for i in range(198) for c in range(3)}
        assert len({r['rgb_sha256'] for r in data.values()})==594
        for (i,c),r in data.items():
            assert r['path']==str(HERE/arm/str(c)/f'{i:03}.png')
            if arm!='native':
                assert r['native_sha256']==paths['native'][i,c]['sha256']
                assert r['rgb_sha256']!=paths['native'][i,c]['rgb_sha256']
            else:
                assert r['packet']==INDEX[i]['packet']
            if arm=='recam':
                assert r['qwen_sha256']==paths['qwen'][i,c]['sha256']
                assert r['rgb_sha256']!=paths['qwen'][i,c]['rgb_sha256']
                assert r['window_start']==(0 if i<99 else 77)
        paths[arm]=data
        manifests[arm+'_manifest_sha256']=sha(m)
    overlap=read(HERE/'recam/overlap.json')
    assert sorted(c['camera'] for c in overlap['cameras'])==[0,1,2]
    for c in overlap['cameras']:
        assert [x['raw'] for x in c['rows']]==list(range(77,121))
    manifests['overlap_sha256']=sha(HERE/'recam/overlap.json')
    return paths,manifests


def image(r):
    path=r['path']
    assert sha(path)==r['sha256'],path
    rgb=cv2.imread(path,cv2.IMREAD_UNCHANGED)
    assert rgb is not None and rgb.shape==(640,960,3) and rgb.dtype==np.uint8
    rgb=rgb[:,:,::-1].copy()
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==r['rgb_sha256'] and rgb.std()>5
    return rgb


def ssim(a,b,valid):
    def gray(img):
        r,g,b=cv2.split(img.astype(np.float32))
        return (r*.299+g*.587+b*.114)/255.
    def blur(x):
        return cv2.GaussianBlur(x,(11,11),1.5)
    x,y=gray(a),gray(b)
    u,v=blur(x),blur(y)
    s=(2*u*v+.0001)*(2*(blur(x*y)-u*v)+.0009)
    d=(u*u+v*v+.0001)*(blur(x*x)+blur(y*y)-u*u-v*v+.0009)
    mask=cv2.erode(valid.astype(np.uint8),np.ones((11,11),np.uint8))>0
    return float(np.mean((s/d)[mask]))


def metrics(n,c,rgb,z):
    target,valid=z['rgb'][c],z['valid'][c]
    delta=rgb.astype(np.int16)-target
    err=cv2.absdiff(rgb,target).mean(axis=2,dtype=np.float32)/255.
    row=dict(raw=n,camera=c,mae=float(err[valid].mean()))
    if n%5==4:
        mse=(delta.astype(np.float32)**2).sum(axis=2)[valid].mean()/3
        row.update(psnr=float(10*math.log10(255**2/max(1e-7,mse))),ssim=ssim(target,rgb,valid))
    mask=z['mask'][c].astype(bool)&valid
    count=int(mask.sum())
    if count:
        roi=z['guard'][c].astype(bool)&valid
        a=rgb[roi].astype(np.float64)
        b=target[roi].astype(np.float64)
        a-=a.mean(0);b-=b.mean(0)
        corr=(a*b).sum()/max(float(np.sqrt((a*a).sum()*(b*b).sum())),1.e-6)
        row.update(hits=count,person=float(err[mask].mean()),roi=float(err[roi].mean()),corr=float(corr))
    return row,delta


def summarize(rows):
    def avg(rr,k):
        return mean(x[k] for x in rr)
    def weighted(rr,k):
        return sum(x['hits']*x[k] for x in rr)/sum(x['hits'] for x in rr)
    val=[x for x in rows if x['raw']%5==4]
    ped=[x for x in rows if 'hits' in x]
    cross=[x for x in rows if 'pairs' in x]
    seq=[x for x in rows if 'dt' in x]
    assert (len(rows),len(val),len(seq),len(cross))==(594,117,591,396)
    assert sum(x['hits'] for x in ped)==67447
    return dict(views=len(rows),holdout=len(val),psnr=avg(val,'psnr'),ssim=avg(val,'ssim'),
       cameras=[{k:avg([r for r in val if r['camera']==c],k) for k in ('psnr','ssim')} for c in range(3)],
       person=weighted(ped,'person'),guard=weighted(ped,'roi'),corr=weighted(ped,'corr'),
       holdout_person=weighted([x for x in ped if x['raw']%5==4],'person'),
       handoff=weighted([x for x in ped if x['raw'] in HANDOFF],'roi'),
       paired=[avg([r for r in cross if r['camera']==c],'cross_error') for c in (1,2)],
       temporal=avg(seq,'dt'),temporal95=float(np.percentile([x['dt'] for x in seq],95)),
       joins=[x['dt'] for x in seq if x['raw']==99])


def judge(rows,summary):
    n,r=summary['native'],summary['recam']
    a,b=rows['native'],rows['recam']
    v=[(x,y) for x,y in zip(a,b) if x['raw']%5==4]
    good={k:sum(y[k]>x[k] for x,y in v) for k in ('ssim','psnr')}
    outliers=[(x['raw'],x['camera']) for x,y in zip(a,b)
              if x.get('hits',0)>=40 and y['roi']-x['roi']>RULES['individual_roi_allowance']]
    p=RULES
    checks=dict(quality=((r['ssim']>=n['ssim']+p['min_delta_ssim'] and good['ssim']>=p['min_improved_views'])
                       or (r['psnr']>=n['psnr']+p['min_delta_psnr'] and good['psnr']>=p['min_improved_views'])),
       fidelity=r['psnr']>=n['psnr']-p['max_psnr_drop'] and r['ssim']>=n['ssim']-p['max_ssim_drop'],
       cameras=all(y['psnr']>=x['psnr']-p['max_camera_psnr_drop'] and y['ssim']>=x['ssim']-p['max_camera_ssim_drop']
                   for x,y in zip(n['cameras'],r['cameras'])),
       person=all(r[k]<=n[k]+p['person_mae_allowance'] for k in ('person','holdout_person')),
       guard=r['guard']<=n['guard']+p['person_roi_allowance'],
       structure=r['corr']>=n['corr']-p['person_structural_drop'] and not outliers,
       handoff=r['handoff']<=n['handoff']+p['handoff_roi_allowance'],
       multiview=all(y<=x+p['cross_mae_allowance'] for x,y in zip(n['paired'],r['paired'])),
       temporal=r['temporal']<=n['temporal']+p['temporal_mae_allowance']
                and r['temporal95']<=n['temporal95']+p['temporal_p95_allowance'],
       seam=all(y<=x+p['seam_excess'] for x,y in zip(n['joins'],r['joins'])))
    return dict(checks=checks,passed=all(checks.values()),failed=[k for k,v in checks.items() if not v],
                person_outliers=outliers,improved_views=good)


def assess():
    paths,provenance=verify()
    geo=read(HERE/'geometry692.json')
    assert geo['script']==sha(HERE/'matched692.py') and geo['source']==sha(HI/'data.json')
    last={}
    prev_valid=None
    scores={arm:[] for arm in ARMS}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in range(198):
            z=packet(i)
            pairs=[matches(z,c) for c in (1,2)]
            assert [len(x[0][0]) for x in pairs]==geo['rows'][i]['matches']
            def job(key):
                arm,c=key
                return metrics(i,c,image(paths[arm][i,c]),z)
            keys=[(arm,c) for arm in ARMS for c in range(3)]
            current=dict(zip(keys,pool.map(job,keys)))
            for arm,c in keys:
                row,d=current[arm,c]
                if i:
                    ok=z['valid'][c]&prev_valid[c]
                    # Compare the actual inter-frame change with the measured camera
                    # change, using signed RGB residuals without optical-flow labels.
                    row['dt']=float(cv2.absdiff(last[arm,c],d)[ok].mean()/255.)
                if c:
                    f,s=pairs[c-1]
                    row.update(pairs=len(f[0]),
                         cross_error=float(np.abs(current[arm,0][1][f]-d[s]).mean()/255.))
                scores[arm].append(row)
                last[arm,c]=d
            prev_valid=z['valid']
            if i%10==9 or i==197:
                print('scored',i+1,flush=True)
    summary={a:summarize(scores[a]) for a in ARMS}
    result=judge(scores,summary)
    write(HERE/'metrics.json',scores)
    out=dict(**result,**provenance,source=DENSE,thresholds=RULES,
             script=sha(__file__),geometry_sha256=sha(HERE/'geometry692.json'),metrics_sha256=sha(HERE/'metrics.json'),
             cameras=['front','front_left','front_right'],matched=geo['pairs'],summary=summary,
             evaluated_on='original trajectory; validation every fifth timestamp; reference pixels evaluation only')
    write(HERE/'acceptance.json',out)
    print(json.dumps(out),flush=True)


def check():
    # Full coverage check and known-good/known-bad statistical fixtures. No model
    # inference. No admission or image files are created by this entry point.
    import copy
    geo=read(HERE/'geometry692.json')
    assert geo['script']==sha(HERE/'matched692.py') and geo['source']==sha(HI/'data.json')
    assert min(geo['min_pairs'])>100 and geo['timestamps']==[198,198]
    rows=[]
    for i in range(198):
        for c in range(3):
            row=dict(raw=i,camera=c,mae=.04,psnr=23.,ssim=.83)
            if i:row['dt']=.02
            if c:row.update(pairs=geo['rows'][i]['matches'][c-1],cross_error=.02)
            hits=INDEX[i]['hits'][c]
            if hits:row.update(hits=hits,roi=.06,person=.06,corr=.8)
            rows.append(row)
    groups={k:copy.deepcopy(rows) for k in ARMS}
    def run(key):
        sm={k:summarize(r) for k,r in groups.items()}
        r=judge(groups,sm)
        if key is None: assert r['passed']
        else: assert not r['passed'] and key in r['failed']
    run('quality')
    for x in groups['recam']:x.update(psnr=23.4,ssim=.84)
    run(None)
    for field,bad,key in [('cross_error',.09,'multiview'),('person',.12,'person'),
                           ('corr',.3,'structure'),('roi',.13,'handoff'),('dt',.13,'temporal')]:
        old=copy.deepcopy(groups['recam'])
        for x in groups['recam']:
            if field in x:x[field]=bad
        run(key)
        groups['recam']=old
    groups['recam'][99*3]['dt']=.12
    run('seam')
    # Recompute PSNR and SSIM from all archived comparison panels against
    # their calibrated clean references, with only the stored 8-bit rounding.
    demo=[]
    for stage in ('four','handoff'):
        for r in read(HI/'output/dense'/(stage+'.json')):
            i,c=r['raw'],r['camera']
            z=packet(i)
            panel=HI/'output/dense'/r['comparison']
            assert sha(panel)==r['sha256']
            gt,pred,_=np.split(cv2.imread(str(panel))[:,:,::-1].copy(),3,axis=1)
            assert np.array_equal(z['rgb'][c],gt)
            row,d=metrics(i,c,pred,z)
            assert abs(row['mae']-r['mae'])<.0021
            score=ssim(pred,gt,z['valid'][c])
            assert abs(score-r['ssim'])<.003
            if c:
                f,s=matches(z,c)
                assert len(f[0])==geo['rows'][i]['matches'][c-1]
                assert np.isfinite(np.abs(front[f]-d[s]).mean())
            else:
                front=d
            demo.append(score)
    out=dict(verified=True,script=sha(__file__),geometry=sha(HERE/'geometry692.json'),
        tests=['pass','no_gain','camera_overlap','person_mae','structure','handoff','temporal','seam'],
        thresholds=RULES,reference_panels=len(demo),mode='CPU score integrity only')
    write(HERE/'accept_check.json',out)
    print(out)


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['check','formal'])
    args=p.parse_args()
    if args.stage=='check':check()
    else:assess()
