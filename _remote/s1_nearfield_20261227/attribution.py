"""Accounting at fixed probe rays, geometric depth support and consecutive-view RGB residuals."""
from score_case import *
from trace import cfg
def run():
    f=np.load(job/'H15.npz');h=np.load(job/'rays/044_LF_a11_2.npz')
    q=np.searchsorted(f['uid'],h['uid']);assert np.array_equal(f['uid'][q],h['uid'])
    b=f['birth'][q];line=f['lineage'][q]
    x=np.load(job/'mask.npz')['uid'];mute=np.isin(h['uid'],x)
    foc=line==394304
    est={}
    for lab,use in [('unchanged',foc),('pre10',foc&(b<=10000)),('pre12',foc&(b<=12000)),('pre14',foc&(b<=14000)),('post12',foc&(b>12000)),('remaining',~mute)]:
        actual=h['w'][use].astype(float)
        est[lab]=dict(count=int(use.sum()),occlusion=float((1-np.prod(1-actual,0)).mean()),credited=float(h['mass'][use].sum()))
    poledata=[]
    for i,rx,ry in [(44,446,175),(45,221,171)]:
        v=next(t for t in read(cfg['front3_views']) if t['raw']==i and t['camera']==CAMS[1])
        z=np.load(v['depth'])['depth'];s=np.load(v['semantic'])
        yy,xx=np.indices(s.shape)
        # Restrict to the tall foreground stem at 044, and to the tall structure left of the loss at 045.
        use=(s==5)&(abs(yy-ry)<16)&(abs(xx-rx)<5)&(z>0)
        if i==44:use&=z<20
        y,x0=np.nonzero(use)
        with get(i,CAMS[1],'clip') as a:
            a0=a['alpha'][:,y*2,x0*2];pred=a['z'][:,y*2,x0*2]
            poledata.append(dict(raw=i,n=len(y),center_480=[rx,ry],alpha=a0.mean(1).tolist(),gt=float(z[use].mean()),z=pred.mean(1).tolist(),
                mae=abs(pred-z[use]).mean(1).tolist(),covered=(a0>=.5).sum(1).tolist()))
    series=[]
    for c in CAMS:
        v=get_physical_valid(c);prev=None
        for i in range(39,55):
            with get(i,c,'clip') as a:
                err=a['rgb'].astype('f')-gt(i,c)
                if prev is not None:
                    d=abs(err-prev)
                    series.append(dict(raw=i,cam=c,error=d[:,v].mean((1,2)).tolist()))
                prev=err
    results=read(res/'comparison.json')
    a11=[v for v in results['pairs'] if v['actor']=='a11']
    means={}
    for lab,rows0 in [('four',[v for v in a11 if v['raw']%5==4]),('clip',a11)]:
        xy=np.array([v['px'] for v in rows0 if v['px'] is not None],float);joint=np.isfinite(xy).all(1)
        means[lab]=dict(rows=len(rows0),search=len(xy),success=np.isfinite(xy).sum(0).tolist(),intersection=int(joint.sum()),offset=xy[joint].mean(0).tolist(),
                        residual=np.mean([v['residual'] for v in rows0],0).tolist())
    means['temporal']={c:np.mean([r['error'] for r in series if r['cam']==c],0).tolist() for c in CAMS}
    print(est,poledata,means)
    save(res/'attribution.json',dict(est=est,poles=poledata,summary=means,temporal=series,source=sha(__file__),
        detail='Sparse 10 m foreground extinction within live H15 only. Temporal error uses adjacent same-pixel RGB changes minus real changes, no optical flow. a11 success uses legacy ZNCC, residual averages all shared RGB points per eligible frame.'))
if __name__=='__main__':run()
