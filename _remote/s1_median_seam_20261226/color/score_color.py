"""Apply camera responses to archived canonical renders before benchmark resampling."""
from fit_color import *
def summarize(rows,key):
    x=np.asarray([v[key] for v in rows])
    d=x[:,1:]-x[:,:1]
    return dict(n=len(x),mean=x.mean(0).tolist(),p95=np.percentile(x,95,axis=0).tolist(),lower=(d<0).sum(0).tolist(),
        change=d.mean(0).tolist(),paired_ci95=[m.interval(rows,di) for di in d.T])
def score(name):
    assert name in ('gt','native')
    f=K/('fit_'+name+'.json')
    fitdata=read(f)
    assert fitdata['code']==sha(K/'fit_color.py') and fitdata['fit_raw']==list(train)
    assert fitdata['fit_gt_only']==(name=='gt')
    models={'baseline':np.zeros((3,3)),**{tag:np.asarray(w) for tag,w in fitdata['models'].items()}}
    images=[];rows=[];temporal=[];last={}
    ref={(r['raw'],r['camera']):r for r in read(ROAD/'native.json')}
    prev={(r['raw'],r['pair'],r['actor']):r for r in read(ROAD/'rows.json')}
    quality={(r['raw'],r['camera']):r for r in read(ROAD/'quality.json')}
    for i in test:
        ims={}
        for k,c in m.CAM.items():
            r=ref[i,c]
            assert sha(r['path'])==r['sha256']
            raw=bench.png(r['path'])
            if name=='native':
                diff=abs(raw.astype(int)-bench.png(HOME/'native/pred'/f'{i:03}_{c}.png'))
                assert diff.max()<=1 and diff.mean()<.0001
            gt=real(i,c)
            valid=g.support(g.V[i,c],'valid')>0
            native=[raw]+[apply(raw,w[k-1]) for key,w in models.items() if key!='baseline']
            q=ims[k]=[canvas(gt)]+[canvas(x) for x in native]
            mean_y=np.asarray([x.mean((0,1))@LUMA for x in q])
            delta_y=mean_y[1:]-mean_y[0]
            psnr=[float(-10*np.log10(np.mean((x.astype(float)-q[0])**2)/255**2)) for x in q[1:]]
            psnr_native=[bench.psnr(x,gt,valid) for x in native]
            assert abs(psnr[0]-quality[i,c]['psnr'][1])<1.e-5
            assert abs(psnr_native[0]-quality[i,c]['valid_psnr'][1])<1.e-5
            clip=[float(np.mean((x==0)|(x==255))) for x in native]
            images.append(dict(raw=i,camera=c,psnr=psnr,native_valid=psnr_native,luma_bias=delta_y.tolist(),
                luma_abs=abs(delta_y).tolist(),endpoint_fraction=clip))
            if k in last:
                step=delta_y-last[k]
                temporal.append(dict(raw=i,camera=c,luma_drift=abs(step).tolist()))
            last[k]=delta_y
        for side,pair,p in beams(i):
            x,y=p[:,:2],p[:,2:4]
            both=list(zip(ims[1],ims[side]))
            mae=np.stack([abs(m.sample(a,x)-m.sample(b,y)).mean(1) for a,b in both],1)
            diff=np.stack([m.interp(a,x)-m.interp(b,y) for a,b in both],1)
            for owner in np.unique(p[:,4]):
                sel=p[:,4]==owner
                if sel.sum()<30:continue
                actor=m.aliases.get(int(owner),'static')
                v=prev[i,pair,actor]
                assert int(sel.sum())==v['n']
                delta=diff[sel]
                signed=delta@LUMA
                raw_rgb=mae[sel].mean(0,dtype='d')
                err=abs(delta[:,1:]-delta[:,:1]).mean((0,2))
                assert abs(v['mae'][0]-raw_rgb[0])<1.e-6 and abs(v['mae'][-1]-raw_rgb[1])<1.e-6
                assert abs(v['residual'][-1]-err[0])<1.e-6
                rows.append(dict(raw=i,pair=pair,actor=actor,n=int(sel.sum()),mae=raw_rgb[1:].tolist(),
                    signed_luma=signed[:,1:].mean(0).tolist(),real_luma=float(signed[:,0].mean()),real_mae=float(raw_rgb[0]),
                    residual=err.tolist(),luma_residual=abs(signed[:,1:]-signed[:,:1]).mean(0).tolist()))
        if i%50==4:print('measured',i,flush=True)
    assert len(images)==117 and len(rows)==127 and len(temporal)==114
    control={}
    for c in ('all',*CAMS):
        pool=[v for v in images if c=='all' or v['camera']==c]
        block=control[c]={key:summarize(pool,key) for key in ('psnr','native_valid','luma_bias','luma_abs','endpoint_fraction')}
        block['luma_drift']=summarize([v for v in temporal if c=='all' or v['camera']==c],'luma_drift')
    groups={}
    pools={}
    for v in rows:
        a=v['actor'];kind='static' if a=='static' else 'vehicle'
        labels={a,kind,kind+'_'+v['pair']}
        if kind=='vehicle' and a!='a19':labels.add('without_a19')
        for k in labels:pools.setdefault(k,[]).append(v)
    for key,pool in sorted(pools.items()):
        groups[key]=dict(real_mae=float(np.mean([v['real_mae'] for v in pool])),real_luma=float(np.mean([v['real_luma'] for v in pool])),
            **{tag:summarize(pool,tag) for tag in ('mae','residual','signed_luma','luma_residual')})
    result=dict(source=sha(Path(__file__)),fit=sha(f),baseline=sha(ROAD/'summary.json'),
        cameras=CAMS,models=list(models),images=images,temporal=temporal,rows=rows,quality=control,groups=groups,
        definitions=dict(canvas='RGB8 480x320 per-channel camera response before original PIL resize and crop to 832x480. Baseline metrics verified for every image and every measured unit.',
            sample='one timestamp, camera pair and actor (or static), >=30 common beams. Equal units.',
            signed_luma='front minus side, Y=0.2126 R+0.7152 G+0.0722 B in 8-bit code values, not calibrated luminance.',
            residual='mean absolute per-channel difference between signed RGB differences in prediction and in real images on same common LiDAR points',
            temporal='Mean absolute error in 0.5-second change of whole-frame mean Y relative to real sequence, 38 intervals per camera, no motion compensation.',
            bounds='Spatially uniform, constant in time, zero and white fixed. Endpoint fraction counts exact zeros and 255s. LUT rounded to nearest RGB8.',
            ci='paired 10-raw block bootstrap, percentile 95%, 5000 samples, seed 65021. Descriptive within this scene.'))
    save(K/('result_'+name+'.json'),result)
    print('MODELS',list(models))
    for k in ('static_FR','static_LF','vehicle_FR','vehicle_LF','a3','without_a19'):
        d=groups[k]
        print(k,'RGB',d['real_mae'],d['mae']['mean'],'residual',d['residual']['mean'],d['residual']['paired_ci95'],'signed',d['real_luma'],d['signed_luma']['mean'])
    for c,d in control.items():print(c,'PSNR',d['psnr']['mean'],d['psnr']['paired_ci95'],'drift',d['luma_drift']['mean'])
if __name__=='__main__': score(sys.argv[1])
