"""Split a3 deletion holes by independent time-separated road returns; unobserved is unknown."""
from evaluate_road import *
def run(names,write=True):
    prep,ll=logs(names)
    path=m.H/'world_support.npz';pin=m.read(m.REC/'reveal.json')
    assert sha(path)==pin['source']
    rows=[];figs=G/'figures'
    if write:figs.mkdir(parents=True,exist_ok=True)
    for i in m.FOUR+m.LATE:
        for k in ([1,3] if i in m.FOUR else [3]):
            d=[m.load(i,k,prep,[log]) for log in ll]
            u=d[0];obs,z,_,_=witnesses()[i,k]
            core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
            cohort=('front' if k==1 else 'right') if i in m.FOUR else 'late'
            pc=core&obs
            out=dict(raw=i,group=cohort,core=int(core.sum()),supported=int(pc.sum()),by_method={})
            pics=[]
            for j,(n,r) in enumerate(zip(names,d)):
                a=r['delete_alpha']
                weak=core&(a<.1);old=core&(u['delete_alpha']<.1)
                new=weak&~old
                hit=(a>=.5)&(abs(r['delete_z']-z)<=sp.tol(z))
                visible=r['delete_vehicles']>=.1
                count,lab,stats,_=cv2.connectedComponentsWithStats(weak.astype('B'),8)
                out['by_method'][n]=dict(weak=int(weak.sum()),weak_supported=int((weak&pc).sum()),strong_supported=int((pc&hit).sum()),
                    high_supported=int((pc&(a>=.5)).sum()),early_supported=int((pc&(a>=.5)&(r['delete_z']<z-sp.tol(z))).sum()),
                    other=int((pc&visible).sum()),strong_static=int((pc&hit&~visible).sum()),
                    new=int(new.sum()),new_supported=int((new&obs).sum()),restored=int((old&~weak).sum()),
                    largest=int(stats[1:,4].max()) if count>1 else 0)
                if write and k==3 and i in (69,79,84,94,194):
                    x=np.repeat(np.rint(255*np.clip(a,0,1)).astype('B')[:,:,None],3,axis=2)
                    x[weak]=[255,98,105];x[pc&weak]=[255,205,61]
                    pics.append(np.hstack([r['keep'],r['delete'],x]))
            # Same independently supported semantic core across all runs.
            a=np.stack([r['delete_alpha'][pc] for r in d])
            error=np.stack([r['delete_z'][pc]-z[pc] for r in d])
            weak=a<.1
            good=(a>=.5)&(abs(error)<=sp.tol(z[pc]))
            out['paired']={}
            for j,n in enumerate(names):
                assert int(good[j].sum())==out['by_method'][n]['strong_supported']
                for h in range(j):
                    out['paired'][names[h]+n]=dict(lost=int((good[h]&~good[j]).sum()),
                        gain=int((~good[h]&good[j]).sum()),retained=int((good[h]&good[j]).sum()),
                        new_weak=int((~weak[h]&weak[j]).sum()),restored=int((weak[h]&~weak[j]).sum()))
            out['all_high']=int((a>=.5).all(0).sum())
            rows.append(out)
            if pics:
                p=figs/f'road{i:03}.png'
                assert cv2.imwrite(str(p),np.vstack(pics)[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,5])
    summary={}
    for tag in ('front','right','late'):
        v=[q for q in rows if q['group']==tag]
        s=summary[tag]=dict(core=sum(x['core'] for x in v),supported=sum(x['supported'] for x in v),by_method={})
        for k in names:
            r=s['by_method'][k]={key:int((max if key=='largest' else sum)(x['by_method'][k][key] for x in v)) for key in v[0]['by_method'][k]}
            assert r['new']-r['restored']==r['weak']-s['by_method']['A']['weak']
        s['all_high']=sum(x['all_high'] for x in v)
        s['paired']={}
        for pair in v[0]['paired']:
            s['paired'][pair]={metric:sum(x['paired'][pair][metric] for x in v) for metric in v[0]['paired'][pair]}
    assert summary['right']['core']==39920
    for k in names:print(k,summary['right']['supported'],summary['right']['by_method'][k])
    return dict(source=sha(__file__),support=pin['source'],labels=list(names),summary=summary,by_raw=rows,
            definition='Real semantic vehicle core after erosion within the a3 box, all pixels. Supported means repeat reprojected training road with no prediction-based selection. It does not guarantee road visibility. The stricter separate behind mask also requires held-out a3 LiDAR and depth separation. Weak if delete alpha < .1. Largest component per frame, maximum over frames.')
