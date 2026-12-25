from anchor import *
import numpy as np,cv2
cv2.setNumThreads(1)
def summary(x):
    x=x.astype(float)
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95))) if len(x) else None
def load(i,k,prep,logs):
    key=f'{i:03}_{k}'
    log=next(r for r in logs if key in r['views'])
    v=log['views'][key]
    fn=H/log['tag']/(key+'.npz')
    base=H/'pre'/(key+'.npz')
    assert sha(base)==prep['views'][key]['sha'] and sha(fn)==v['sha']
    with np.load(base) as a,np.load(fn) as b:
        return {**dict(a),**dict(b)}
def view(i,k,d):
    a=d['a3']
    m=d['mute'].astype('f')
    keep=d['keep'].astype('f')
    edit=d['delete'].astype('f')
    gt=d['gt'].astype('f')
    valid=d['valid']
    car=np.isin(d['sem'],np.arange(13,19))&valid
    target=car&(d['o']==4)
    inner=cv2.erode(target.astype('B'),np.ones((5,5),'B'))>0
    outer=cv2.dilate((d['o']==4).astype('B'),np.ones((15,15),'B'))>0
    other=car&np.isin(d['o'],[2,3,8,10,11,12,13,14,18,19,20,21,23,24,26])
    def abs3(x):return np.abs(x).mean(2)
    total=abs3(keep-edit)
    sh=abs3(keep-m)
    body=abs3(m-edit)
    def region(mask):
        if not mask.any():return dict(n=0)
        def avg(x):return float(x[mask].mean(dtype=float))
        return dict(n=int(mask.sum()),mae=[avg(abs3(x-gt)) for x in (keep,m,edit)],
              change=avg(total),shadow=avg(sh),body=avg(body),alpha=avg(a),
              changed_gt5=int((total[mask]>5).sum()),alpha_gt50=int((a[mask]>=.5).sum()),
              delta_other=avg(d['other_delta']),deleted_dynamic=avg(d['delete_vehicles']),
              keep_z=avg(d['depth']),deleted_z=avg(d['delete_z']),
              holes=int((d['delete_alpha'][mask]<.5).sum()))
    out=dict(raw=i,k=k,held=i%5==4,peak_a3=float(a.max()),
        vehicle=region(target),core=region(inner),road=region(d['added']),other=region(other),outside=region(valid&~outer),
        all=region(valid))
    x,y,z,o,beam=d['rays'].T
    x=x.astype(int);y=y.astype(int)
    def ray_test(mask):
        if not mask.any():return dict(n=0)
        rr,cc=y[mask],x[mask]
        z0=z[mask]
        tr=.15+.025*z0
        al=a[rr,cc]
        def error(k):
            e=d[k][rr,cc]-z0
            return dict(mae=float(abs(e).mean()),early=int((e < -tr).sum()),late=int((e>tr).sum()),close=int((abs(e)<=tr).sum()))
        return dict(n=len(rr),depth=float(z0.mean()),a3_mean=float(al.mean()),
            active=int((al>=.5).sum()),actor_at_least_10pct=int((al>=.1).sum()),
            front_mass=float(d['front_lower'][mask].mean()),strong=[int((d[n][mask]>=.5).sum()) for n in ('front_lower','front_upper')],
            strict=int((d['front_strict'][mask]>=.5).sum()),
            weak=int((d['front_lower'][mask]>=.1).sum()),
            early_corrected=int(((d['front_lower'][mask]>=.5)&(abs(d['delete_z'][rr,cc]-z0)<=tr)).sum()),
            keep=error('depth'),delete=error('delete_z'),static=error('static_z'))
    out['road_lidar']=ray_test(d['added'][y,x]&(o==0))
    out['road_elsewhere']=ray_test(d['safe'][y,x]&(o==0)&~outer[y,x])
    out['other_lidar']=ray_test(other[y,x]&(o==d['o'][y,x]))
    return out
def match(i,pair):
    def each(d):
        x,y,z,beam=d['common'].T
        x=x.astype(int);y=y.astype(int)
        a=d['a3'][y,x];hit=a>=.5
        tr=.15+.025*z
        dz=d['a3z'][y,x]-z
        delta=d['depth'][y,x]-z
        return dict(n=len(z),matched=int(hit.sum()),mean=float(a.mean()),pose_z=summary(abs(dz[hit])),
            z_bias=summary(dz[hit]),close=int((hit&(abs(dz)<=tr)).sum()),within1m=int((hit&(abs(dz)<=1)).sum()),
            composite_mae=float(abs(delta).mean()),deleted_behind=int((d['delete_z'][y,x]>z+tr).sum()),
            deleted_opaque=int((d['delete_alpha'][y,x]>=.5).sum())),hit,dz,beam,tr
    (p,h,r,u,t),(q,j,s,v,w)=map(each,pair)
    assert np.array_equal(u,v)
    ok=h&j
    return dict(raw=i,n=len(h),front=p,right=q,both=int(ok.sum()),one=int((h^j).sum()),neither=int((~(h|j)).sum()),
        close_both=int((ok&(abs(r)<=t)&(abs(s)<=w)).sum()),agreement=summary(abs(r[ok]-s[ok])))
def run(stage,ids):
    prep=read(REC/'pre.json')
    logs=[read(REC/(k+'.json')) for k in ids]
    for log in logs:
        assert log['checkpoint']==PIN and log['inputs']==sha(REC/'pre.json')
    rows=[];matches=[]
    for i in FOUR+LATE if stage=='probe' else CLIP:
        d={k:load(i,k,prep,logs) for k in ([3] if i in LATE else CAM)}
        if i not in LATE:matches.append(match(i,[d[1],d[3]]))
        for k,q in d.items():
            r=view(i,k,q);rows.append(r)
            print(i,k,'road',r['road_lidar']['n'],r['road_lidar'].get('strong'),*[round(r['road'].get(x,0),3) for x in ['alpha','shadow','body']], 'other',r['other'].get('changed_gt5'),'out',r['outside'].get('changed_gt5'))
    for r in matches:
        print('pair',r['raw'],r['n'],r['both'],r['close_both'],*[round(r[k]['pose_z']['mean'],3) if r[k]['pose_z'] else None for k in ('front','right')])
    save(REC/(stage+'_scores.json'),dict(stage=stage,views=rows,matches=matches,logs=ids,scorer=sha(Path(__file__))))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])

