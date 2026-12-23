"""Fixed 117-view panel, align identities before aggregating any statistic."""
from score import *
D=W/A.name
OMNI=m.Z/'omni/all'
BASE=W/'s1_ablate_20261223'
ARMS=sys.argv[1:]
DIRS={**{name:D/name/'score_pred' for name in ARMS}, 'fov':BASE/'fov/score_pred','omni':OMNI,'native':OMNI}
PANEL=['real','legacy','native','omni','fov']+ARMS
FILE=D/('review_'+('_'.join(ARMS)))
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
            if k not in ('native','omni'):assert ref[q]['legacy']==z[q]['legacy']
            ref[q][k]=z[q][k if k in ('native','omni') else 'trial']
    return ref

def assemble_rows(selected):
    data=read(PAIRED/'rows.json')
    rows=[{**v,**{k:v[k][:4] if v[k] else None for k in ['mae','residual','px']}} for v in data]
    for key in selected[4:]:
        test=[r for r in read(DIRS[key]/'rows.json') if r['raw'] in HELD]
        assert len(test)==len(rows)
        for a,b in zip(rows,test):
            assert all(a[k]==b[k] for k in ['actor','raw','pair','n'])
            for k in ['mae','residual','px']:
                if a[k] is None:
                    assert b[k] is None
                    continue
                assert a[k][:2]==b[k][:2]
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
    raw_groups=[]
    # Two more anchors fixed by the median raw of each high-support FR track (lower median on even counts).
    for actor in ['a7','a19']:
        rs=[r for r in rows if r['actor']==actor and r['pair']=='FR']
        r=rs[(len(rs)-1)//2]
        raw=r['raw']
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{raw:03d}.npz',idx['rows'][raw]['sha256']))) as pack:
            p=pack['FR']
        xy=p[p[:,4]==next(k for k,v in m.aliases.items() if v==actor),:4]
        assert len(xy)==r['n']
        crops={}
        for j,k in enumerate([1,3]):
            x,y=np.rint(np.median(xy[:,2*j:2*j+2],axis=0)).astype(int)
            x,y=int(np.clip(x-144,0,832-288)),int(np.clip(y-96,0,480-192))
            crops[m.CAM[k]]=[x,y,x+288,y+192]
        samples.append(dict(raw=raw,actor=actor,pair='FR',crops=crops,file=f'{raw:03}_{actor}.png',samples=len(xy)))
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
                    if kind=='vehicle':
                        stats.update(front_mae=abs(a[sel]-a[sel,:1]).mean((0,2)),side_mae=abs(b[sel]-b[sel,:1]).mean((0,2)))
                        raw_groups.append(dict(actor=label,pair=pair,raw=raw,n=int(sel.sum()),**{k:v.tolist() for k,v in stats.items()}))
                    keys=[kind,kind+'_'+pair]+([label+'_'+pair] if kind=='vehicle' else [])
                    for key in keys:groups.setdefault(key,[]).append(stats)
    assert next(iterator,None) is None
    for s in samples:
        p=folder/s['file']
        s.pop('sheet').save(p)
        s.update(rows=names,sha256=sha(p),bytes=p.stat().st_size)
        s['residual']=next(r['residual'] for r in rows if all(s[k]==r[k] for k in ['raw','pair','actor']))
    stats={z:dict(n=len(a),**{k:np.mean([b[k] for b in a],axis=0).tolist() for k in a[0]}) for z,a in groups.items()}
    veh=[r for r in rows if r['actor']!='static']
    def unit(pool):
        vals=np.array([r['residual'] for r in pool])
        mae=np.array([r['mae'] for r in pool])
        return dict(n=len(pool),times=len({r['raw'] for r in pool}),mae=mae.mean(0).tolist(),mean=vals.mean(0).tolist(),
            delta_ci={t:{names[j]:m.interval(pool,vals[:,names.index(t)]-vals[:,j]) for j in (1,3)} for t in ARMS}
            if len({r['raw']//10 for r in pool})>=4 else {})
    actors={z:unit([r for r in veh if r['actor']==z]) for z in sorted({r['actor'] for r in veh})}
    equal=np.array([x['mean'] for x in actors.values()]).mean(0)
    extra={f'omit_{a}':unit([r for r in veh if r['actor']!=a]) for a in ['a7','a19']}
    for z in ('vehicle','static'):
        pool=[r for r in rows if (r['actor']=='static')==(z=='static')]
        for pair in ('LF','FR','all'):
            sub=[r for r in pool if pair=='all' or r['pair']==pair]
            u=unit(sub)
            key=z if pair=='all' else z+'_'+pair
            np.testing.assert_allclose(stats[key]['residual'],u['mean'],atol=1e-6)
            stats[key].update(u)
    # Fixed blocks separating early moving ego from the slow section, for descriptive comparisons only.
    for start,stop in [(0,100),(100,199)]:
        for tag in ('static','vehicle'):
            subset=[r for r in rows if (r['actor']=='static')==(tag=='static') and start<=r['raw']<stop]
            if subset:extra[f'{tag}_{start}_{stop}']=unit(subset)
    sigs={}
    quality={}
    for name in names[1:]:
        src=PAIRED if name=='legacy' else DIRS[name]
        q=read(src/'visual.json')
        assert q['signature']['inputs_sha256']==sha(src/'inputs.json')
        sigs[name]=sha(src/'visual.json')
        if name=='legacy':signature=q['signature']
        for key in ['weights','script_sha256','lpips','torch']:assert q['signature'][key]==signature[key]
        data={(z['raw'],z['camera']):z['scores'][name if name in ('native','omni','legacy') else 'trial'] for z in q['rows'] if z['raw'] in HELD}
        assert set(data)==set(KEYS)
        quality[name]={k:float(np.mean([data[t][k] for t in KEYS])) for k in ['lpips','psnr','ssim']}
    subsets={}
    for method in ARMS:
        keys=[0,1,3,names.index(method)]
        subsets[method]=dict(routes=[names[i] for i in keys],**common(rows,keys))
    assert len(rows)==127 and len(veh)==54 and len(actors)==8
    result=dict(routes=names,groups=stats,source=sha(Path(__file__)),samples=samples,quality=quality,
        inputs={k:sha(DIRS[k]/'inputs.json') for k in names[2:]},rows=len(rows),visual_hash=sigs,actors=actors,
        actor_equal=equal.tolist(),extra=extra,common=common(rows,range(len(names))),pairwise=subsets,
        shared_5k_omni=common(rows,[0,1,3]+[names.index(t) for t in ARMS]),legacy=sha(PAIRED/'rows.json'))
    save(folder/'vehicle.json',dict(routes=names,groups=raw_groups))
    save(folder/'review.json',result)
    save(folder/'joint.json',dict(routes=names,rows=rows))
    print(names,'common',result['common']['n'],'matches',result['common']['matched'],flush=True)
    print('vehicle',stats['vehicle']['mean'],'actors',equal,'static',stats['static']['mean'])
if __name__=='__main__':
    assert __debug__ and not Path('/dev/nvidia0').exists() and ARMS in [['readout'],['readout','pose']]
    assert sha(OMNI/'inputs.json')=='1801587487162d395d599f9e64a679d8ab8c4d533b252395763dceac85d8c4d0'
    assert sha(OMNI/'visual.json')=='f53e511070772e99fa5be5f10773958c6a5cafe9eeae4173a0f6ccecf87baebc'
    for p,h in PINS.items():assert sha(p)==h
    for arm in ARMS+['fov']:assert read(DIRS[arm].parent/'result.json')['scores']['pred']==sha(DIRS[arm]/'summary.json')
    audit(PANEL,FILE)

