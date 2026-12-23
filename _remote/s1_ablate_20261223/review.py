"""Post-run audit. Evaluate color bias and localization using identical point identities."""
from score import *
from milestone import out as prior_run
D=W/A.name
ARMS=['fov','camera','clock','prior']
PANEL=['real','legacy']+ARMS+['combined','swap']
DIRS={**{name:D/name/'score_pred' for name in ARMS},'combined':prior_run/'score','swap':D/'fov/score_swap'}
FILE=D/'review'
def images(d):
    data=read(d/'inputs.json')
    z={(q['raw'],q['camera']):q['images'] for q in data['rows'] if q['raw'] in HELD}
    assert set(z)==set(KEYS)
    return z

def inputs(selected):
    ref=images(PAIRED)
    for k in selected[2:]:
        z=images(DIRS[k])
        for q in ref:
            assert ref[q]['real']==z[q]['real']
            if k!='combined':assert ref[q]['legacy']==z[q]['legacy']
            ref[q][k]=z[q]['updated' if k=='combined' else 'trial']
    return ref

def assemble_rows(selected):
    data=read(PAIRED/'rows.json')
    rows=[{**v,**{k:v[k][:2] if v[k] else None for k in ['mae','residual','px']}} for v in data]
    for key in selected[2:]:
        test=[r for r in read(DIRS[key]/'rows.json') if r['raw'] in HELD]
        assert len(test)==len(rows)
        for a,b in zip(rows,test):
            assert all(a[k]==b[k] for k in ['actor','raw','pair','n'])
            for k in ['mae','residual','px']:
                if a[k] is None:
                    assert b[k] is None
                    continue
                assert a[k][0]==b[k][0]
                a[k].append(b[k][-1])
    return rows

def common(rows,keys):
    pool=[v for v in rows if v['px'] is not None]
    selected=[v for v in pool if all(v['px'][k] is not None for k in keys)]
    x=np.array([[v['px'][k] for k in keys] for v in selected],float)
    counts=[sum(v['px'][k] is not None for v in pool) for k in keys]
    assert len(pool)==48
    return dict(eligible=len(pool),matched=counts,n=len(selected),
         mean=x.mean(0).tolist() if len(x) else [],p95=np.percentile(x,95,axis=0).tolist() if len(x) else [],
         groups=[[r['raw'],r['actor'],r['pair']] for r in selected])

def audit(names,folder):
    folder.mkdir(parents=True,exist_ok=True)
    ref=inputs(names)
    samples=read(PAIRED.parent/'figures/crops.json')
    rows=assemble_rows(names)
    iterator=iter(rows)
    idx=read(m.Z/'motion/index.json')
    groups={}
    for raw in HELD:
        views={}
        for j,c in m.CAM.items():
            rr=[ref[raw,c][k] for k in names]
            rgb=[cv2.imdecode(np.frombuffer(m.check(r['path'],r['sha256']),np.uint8),1)[:,:,::-1] for r in rr]
            for sample in samples:
                if raw!=sample['raw'] or c not in sample['crops']:continue
                if 'sheet' not in sample:sample['sheet']=Image.new('RGB',(584,192*len(names)),(14,20,30))
                x=296*list(sample['crops']).index(c)
                for t,im in enumerate(rgb):
                    crop=Image.fromarray(im).crop(sample['crops'][c])
                    assert crop.size==(288,192)
                    sample['sheet'].paste(crop,(x,192*t))
            views[j]=rgb
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{raw:03d}.npz',idx['rows'][raw]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                a=np.stack([m.interp(img,p[:,:2]) for img in views[1]],axis=1)
                b=np.stack([m.interp(img,p[:,2:4]) for img in views[side]],axis=1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30:continue
                    label=m.aliases.get(int(owner),'static')
                    r=next(iterator)
                    assert (raw,pair,label,sel.sum())==tuple(r[k] for k in ['raw','pair','actor','n'])
                    d=(a-b)[sel]
                    err=d-d[:,:1]
                    stats=dict(residual=np.abs(err).mean((0,2)),bias=np.abs(err.mean(0)).mean(1),
                        centered=np.abs(err-err.mean(0,keepdims=True)).mean((0,2)),
                        front=(a[sel]-a[sel,:1]).mean((0,2)),side=(b[sel]-b[sel,:1]).mean((0,2)))
                    np.testing.assert_allclose(stats['residual'],r['residual'],rtol=0,atol=1.e-6)
                    kind='static' if label=='static' else 'vehicle'
                    for key in [kind,kind+'_'+pair]:groups.setdefault(key,[]).append(stats)
    assert next(iterator,None) is None
    for s in samples:
        p=folder/s['file']
        s.pop('sheet').save(p)
        s.update(rows=names,sha256=sha(p),bytes=p.stat().st_size)
        s['residual']=next(r['residual'] for r in rows if all(s[k]==r[k] for k in ['raw','pair','actor']))
    stats={z:dict(n=len(a),**{k:np.mean([b[k] for b in a],axis=0).tolist() for k in a[0]}) for z,a in groups.items()}
    nbase=names.index('combined')
    visual=[v['scores']['updated'] for v in read(DIRS['combined']/'visual.json')['rows'] if v['raw'] in HELD]
    assert len(visual)==117
    summary={k:np.mean([v[k] for v in visual]) for k in ('lpips','psnr','ssim')}
    result=dict(routes=names,groups=stats,source=sha(Path(__file__)),samples=samples,combined=summary,
        inputs={k:sha(DIRS[k]/'inputs.json') for k in names[2:]},rows=len(rows),
        main=common(rows,range(nbase)),including_combined=common(rows,range(nbase+1)),all=common(rows,range(len(names))))
    save(folder/'review.json',result)
    print('rows',len(rows),'common',result['main']['n'],'offset',result['main']['mean'])
    print('static',np.round([stats['static'][k] for k in ('residual','bias','centered')],3))
    print('static_FR',np.round([stats['static_FR'][k] for k in ('front','side')],3))
    print('combined',summary,'sheets',sum(v['bytes'] for v in samples))

if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if sys.argv[1:]==['--check']:audit(['real','legacy','fov','combined','swap'],D/'review_check')
    else:
        assert len(sys.argv)==1 and not Path('/dev/nvidia0').exists()
        for arm in ARMS:assert read(D/arm/'result.json')['scores']['pred']==sha(DIRS[arm]/'summary.json')
        audit(PANEL,FILE)
