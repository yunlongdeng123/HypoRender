"""Test whether attenuation is explained by a wider stripe.
Profiles are direct luma differences to real at fixed sky samples. No control subtraction.
"""
from angular import *
sys.path.insert(0,str(K/'seam'))
import seam as sm
names=['real','road','affine','tied','supported','gradient']
def profile(i,k,other,gt,a):
    edge,ok,sign=sm.edge(i,k,other)
    m=(gt['seg']==10)&gt['valid']
    valid=cv2.erode(m.astype('B'),np.ones((3,3),'B'),borderValue=0,borderType=cv2.BORDER_CONSTANT)>0
    y=np.arange(320);u=np.rint(edge).astype(int)
    x=u[:,None]+sign*np.arange(-26,27)
    sel=y[:,None],x.clip(0,479)
    ok&=(x>=0).all(1)&(x<480).all(1)&valid[sel].all(1)&(np.ptp(gt['gt'][sel],axis=1)<=16)
    if ok.sum()<3:return None
    values=np.stack([b[sel][ok] for b in [gt['gt']]+a])
    p=values-values[:1]
    result=dict(raw=i,rows=int(ok.sum()),profile=values.mean(1).round(4).tolist(),
                shared=np.abs(p[:,:,:26]).mean((1,2)).tolist(),exclusive=np.abs(p[:,:,27:]).mean((1,2)).tolist())
    for h in (6,12,22):
        right=values[:,:,26+h-3:26+h+3].mean(2)
        left=values[:,:,26-h-2:26-h+4].mean(2)
        raw=right-left
        result['span'+str(h)]=np.abs(raw-raw[0]).mean(1).tolist()
    return result
def aggregate(rows):
    labels=[v['raw'] for v in rows]
    assert len(labels)==39
    blocks=np.asarray(labels)//20
    rng=np.random.default_rng(651)
    idx=np.unique(blocks)
    draw=rng.choice(idx,size=(3000,len(idx)),replace=True)
    w=(draw[:,:,None]==blocks[None,None,:]).sum(1)
    stats={}
    for key in ('span6','span12','span22','shared','exclusive'):
        x=np.asarray([v[key] for v in rows])
        d=x[:,4]-x[:,1]
        stats[key]=dict(mean=x.mean(0).tolist(),better=int((d<0).sum()),
               delta_ci=np.percentile((w@d)/w.sum(1),[2.5,97.5]).tolist())
    return stats
def run():
    src,_=sm.holdout(sm.BASE,True);out={}
    pins={(r['raw'],r['camera'],r['model']):r['sha'] for a in ('restrict','control') for r in read(D/f'manifest_{a}.json')['views']}
    for tag,k,j in [('R_to_F',3,1),('F_to_R',1,3)]:
        c=cam[k-1];rows=[]
        for i in sm.HELD:
            gt=sm.source(sm.V[i,k])
            imgs=[sm.luma(cv2.imread(str(src[i,c])))]
            for n in names[2:]:
                q=D/n/f'{i:03}_{c}.png'
                assert sha(q)==pins[i,c,n]
                imgs.append(sm.luma(cv2.imread(str(q))))
            r=profile(i,k,j,gt,imgs)
            assert r and r['rows']==next(x['rows'] for x in read(K/'seam/baseline.json')['rows'][tag+'_sky'] if x['raw']==i)
            rows.append(r)
        a=aggregate(rows)
        np.testing.assert_allclose(a['span6']['mean'][1],read(K/'seam/summary.json')['stats'][tag+'_sky']['abs_boundary'][1],rtol=0,atol=1e-8)
        print(tag,[(key,np.round(r['mean'],2).tolist(),r['better']) for key,r in a.items()])
        out[tag]=dict(stats=a,means=np.asarray([r['profile'] for r in rows]).mean(0).round(4).tolist(),rows=[{k:v for k,v in r.items() if k!='profile' or r['raw'] in [4,69,94,194]} for r in rows])
    save(K/'records/wide.json',dict(names=names,source=sha(Path(__file__)),results=out))
def temporal():
    # Short contiguous engineering sequence, its in-sample frames stay separate from the 39 held frames.
    rows=[]
    with np.load(D/'supported.npz') as p:g,h=p['grid'],p['heads']
    for i in range(183,199):
        gt={k:sm.source(sm.V[i,k]) for k in [1,3]}
        images=[{},{}];row=dict(raw=i,held=i in sm.HELD)
        for k in [1,3]:
            c=cam[k-1]
            layer=H/'native/layers'/f'{i:03}_{c}.npz'
            assert sha(layer)==frozen[i,c]['layers']
            with np.load(layer) as f:
                e=f['env'];t=1-f['alpha'];x=f['rgb']+t[:,:,None]*e
            y=apply(i,c,x,t*(e!=.5).any(2),g,h)
            for q,z in enumerate((x,y)):
                pix=np.rint(z.clip(0,1)*255).astype('B')
                images[q][k]=sm.luma(pix[:,:,::-1])
                if i in sm.HELD and q==1:assert np.array_equal(pix,cv2.imread(str(D/'supported'/f'{i:03}_{c}.png'))[:,:,::-1])
        for k,j,tag in [(1,3,'front'),(3,1,'right')]:
            a=sm.strips(i,k,j,gt,'sky',[q[k] for q in images])
            row[tag]=dict(boundary=a['boundary'],abs_effect=a['abs_effect'],signed_effect=a['signed_effect'])
        row['sky']=sm.sky_pairs(i,gt,images)
        rows.append(row)
    results={}
    for tag in ('front','right'):
        x=np.array([r[tag]['signed_effect'][1:] for r in rows])
        a=np.array([r[tag]['abs_effect'][1:] for r in rows])
        results[tag]=dict(mean_abs=a.mean(0).tolist(),step=np.abs(np.diff(x,axis=0)).mean(0).tolist(),max_step=np.abs(np.diff(x,axis=0)).max(0).tolist())
    out=dict(source=sha(Path(__file__)),description='183..198 contiguous engineering only. Includes 13 train + 3 held times.',summary=results,rows=rows)
    assert sum(r['held'] for r in rows)==3
    save(K/'records/temporal.json',out)
    print(results)
if __name__=='__main__':run();temporal()
