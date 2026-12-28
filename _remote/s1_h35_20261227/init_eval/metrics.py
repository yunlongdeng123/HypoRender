"""Compare raw 5K RGB, vehicle alignment, physical depth and ownership on frozen supports."""
import contract5 as k
k.single()
import sys,io
sys.path[:0]=[str(k.B6),str(k.B7)]
import cv2,numpy as np
import registration as reg
import depth as zscore
import native_eval as n
cv2.setNumThreads(1)
m=reg.m
HIST=k.read(k.B7/'records/registration.json')
assert HIST['source']==k.sha(reg.__file__) and HIST['input']==k.sha(k.REF/'index.json')
assert HIST['alignment']==k.sha(m.V/'alignment.py')
assert k.sha(m.Z/'motion/index.json')==k.INDEX['motion']
assert k.sha(k.G/'rgb/manifest.json')==k.read(k.B6/'records/rgb_check.json')['manifest_sha256']
VIEWS=n.cap.views()
RGB=k.read(k.G/'rgb/manifest.json')
FIXED={r['name']:r for r in HIST['rows']}
DEPTH=k.read(k.B7/'records/depth.json')['units']
ORIGINAL={(r['raw'],r['pair'],r['actor']):r for r in k.read(k.B6/'records/readout.json')['units']}
def mean(x):return np.asarray(x,dtype='d').mean(0).tolist() if len(x) else None
def tally(ok):
    a,b=ok.T
    return dict(gain=int((~a&b).sum()),lost=int((a&~b).sum()),retained=int((a&b).sum()))
def sample(j,row,arms):
    key=row['name']+f'_{j}.npz'
    assert k.sha(k.REF/key)==k.RAYS[key]
    with np.load(k.REF/key,allow_pickle=False) as ref:
        valid=ref['valid']
        gt=ref['z'][valid]
        core=ref['core'][valid]
        assert valid.sum()==row['usable'] and len(valid)==row['n']
    values=[]
    for arm in arms:
        with np.load(arm.path(key),allow_pickle=False) as f:
            assert set(f.files)==set(k.KEYS)
            entry={name:f[name][valid] for name in k.KEYS}
            assert all(a.shape==(len(gt),2) and np.isfinite(a).all() for a in entry.values())
        values.append(entry)
    result={name:np.stack([item[name] for item in values],-1) for name in k.KEYS}
    return dict(result,ref=gt,core=core)
def rays(row,arms):
    halves=[sample(cam,row,arms) for cam in (1,row['side'])]
    return {name:np.stack([x[name] for x in halves],1) for name in halves[0]}
def stats(fields,convention=0):
    # [beam,camera,pixel convention,model]. No filtering by registration success.
    result=zscore.stats(fields,convention)
    def a(key):return fields[key][:,:,convention,:]
    ref=fields['ref'][:,:,None]
    dz=a('z')-ref
    coverage=a('alpha')>=.5
    tol=.15+.025*ref
    ok=coverage&(abs(dz)<=tol)
    result['paired']=tally(ok.all(1))
    result['camera']=[]
    for j in range(2):
        valid=coverage[:,j].all(1)
        solo=(a('solo_alpha')[:,j]>=.5).all(1)
        actor=(a('owner')[:,j]>=.5)
        result['camera'].append(dict(n=len(valid),joint=int(valid.sum()),solo_n=int(solo.sum()),
            mae=mean(abs(dz[valid,j])),solo_mae=mean(abs(a('solo_z')[solo,j]-ref[solo,j])),
            signed=mean(dz[valid,j]),covered=coverage[:,j].sum(0).tolist(),good=ok[:,j].sum(0).tolist(),
            owner_dominant=actor.sum(0).tolist(),static_dominant=(a('static')[:,j]>=.5).sum(0).tolist(),
            early=(coverage[:,j]&(dz[:,j]<-tol[:,j])).sum(0).tolist(),
            late=(coverage[:,j]&(dz[:,j]>tol[:,j])).sum(0).tolist(),
            weak=(a('alpha')[:,j]<.1).sum(0).tolist(),
            owner_change=tally(actor),hit_change=tally(ok[:,j])))
    return result
def extra_body(i,c,images,arms):
    row=VIEWS[i,c]
    for name in ('valid','semantic','instance'):assert k.sha(row[name])==row['input_sha256'][name]
    labels=cv2.imread(row['instance'],-1)
    sem=np.load(row['semantic'],allow_pickle=False)
    valid=cv2.imread(row['valid'],0)>0
    mask=(labels==12)&(sem>=13)&(sem<=18)&valid
    y,x=np.where(mask)
    core=(cv2.erode(mask.astype('B'),np.ones((3,3),'B'))>0)[mask]
    assert len(x)>0 and core.any()
    pixels=np.stack([u[2*y,2*x] for u in images],1).astype(float)
    err=abs(pixels[:,1:]-pixels[:,:1]).mean(2)
    result=dict(raw=i,camera=c,pixels=len(x),core=int(core.sum()),xyxy_480=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                mae=mean(err),core_mae=mean(err[core]))
    if arms[0].history:return result
    measures=[]
    for arm in arms:
        key=k.stem(i,c)+'.npz'
        path=arm.root/'body'/key
        assert k.sha(path)==arm.info['body'][key]
        with np.load(path,allow_pickle=False) as f:
            assert np.array_equal(f['x'],x) and np.array_equal(f['y'],y) and np.array_equal(f['core'],core)
            measures.append(np.stack([f[k] for k in ('alpha','owner','static')],1))
    fields=np.stack(measures,2)
    def summary(arr):
        a,o,s=arr.transpose(1,0,2)
        return dict(coverage=mean(a>=.5),owner=mean(o),static=mean(s),dominant=mean(o>=.5),weak=mean(a<.1),
                    delta=tally(o>=.5))
    result.update(body=summary(fields),inner=summary(fields[core]))
    return result
def images(i,arms,body):
    result={}
    for j,c in enumerate(k.CAMS,1):
        key='holdout/physical/'+k.stem(i,c)+'.u8'
        src=k.G/'rgb'/key
        assert k.sha(src)==RGB[key]
        real=np.fromfile(src,dtype='B').reshape(640,960,3)[:,:,::-1].copy()
        pics=[real]+[arm.rgb(i,c) for arm in arms]
        result[j]=[reg.canvas(pic) for pic in pics]
        if (i,c) in k.BODY:body.append(extra_body(i,c,pics,arms))
    return result
def measurements(arms):
    rows=[];body=[];bank={}
    motion=k.read(m.Z/'motion/index.json')['rows']
    for i in k.HELD:
        pics=images(i,arms,body)
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256'])),allow_pickle=False) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                channels=list(zip(pics[1],pics[side]))
                err=np.stack([abs(m.sample(u,x)-m.sample(v,y)).mean(1) for u,v in channels],1)
                diff=np.stack([m.interp(u,x)-m.interp(v,y) for u,v in channels],1)
                for t in np.unique(p[:,4]):
                    sel=p[:,4]==t
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(t),'static')
                    name=f'{i:03}_{pair}_{actor}'
                    prior=ORIGINAL[i,pair,actor]
                    assert prior['n']==sel.sum()
                    row=dict(raw=i,pair=pair,actor=actor,name=name,n=int(sel.sum()),px=None,
                        mae=mean(err[sel]),residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist())
                    assert abs(row['mae'][0]-prior['mae'][0])<1.e-6
                    if actor!='static':
                        old=FIXED[name]
                        fields=rays(old,arms)
                        outcome=m.shifts(pics,side,p,sel)
                        row['usable']=outcome['samples']
                        assert row['usable']==old['usable']==len(fields['ref'])
                        if row['usable']>=30:
                            align=outcome['estimates']
                            row['px']=[r['px'] if r['ok'] else None for r in align]
                            row['failure']=[dict(f=reg.info(q['forward'])['why'],r=reg.info(q['reverse'])['why']) for q in align]
                            for j,label in enumerate(['real','D15Raw','H15Raw'] if arms[0].history else ['real']):
                                ref=old['metrics'][label]
                                assert ref['ok']==align[j]['ok'] and abs(ref['px']-align[j]['px'])<1.e-6
                            row['omni_px']=old['metrics']['Omni']['px'] if old['metrics']['Omni']['ok'] else None
                            bank[name]=fields
                            row['depth']=stats(fields)
                            if arms[0].history:
                                for key in ('covered','good','id_ok'):
                                    assert row['depth'][key]==DEPTH[name][key][:2],(name,key)
                            if actor=='a11':
                                row['zncc']=align
                                row['sensitivity']=stats(fields,1)
                    rows.append(row)
        if len(body)==8 and i==54:print('a11 ownership samples complete',flush=True)
    assert len(rows)==len(ORIGINAL) and len(body)==8 and len(bank)==48
    return rows,body,bank
def appearance(rows):
    return dict(n=len(rows),mae=mean([v['mae'] for v in rows]),residual=mean([v['residual'] for v in rows]))
def group(rows,bank):
    out=appearance(rows)
    valid=[r for r in rows if r['px'] is not None]
    out.update(eligible=len(valid),rays=sum(r['usable'] for r in valid))
    if not valid:return out
    px=np.array([r['px']+[r['omni_px']] for r in valid],float)
    success=np.isfinite(px)
    def reduce(p):
        ok=p[np.isfinite(p).all(1)]
        return dict(n=len(ok),mean=mean(ok),p95=np.percentile(ok,95,axis=0).tolist() if len(ok) else None)
    pooled=zscore.join([bank[r['name']] for r in valid])
    core=pooled['core'].all(1)
    depth=stats(pooled)
    equal={key:mean([r['depth'][key] for r in valid if r['depth'][key] is not None]) for key in ('mae','rate','owner','background','solo','gap','by_cam')}
    out.update(success=success.sum(0).tolist(),under2=(px<=2).sum(0).tolist(),intersection=reduce(px),
        two=reduce(px[:,1:3]),registration_change=tally(success[:,1:3]),pooled=depth,equal=equal,
        sensitivity=stats(pooled,1),core=stats({k:v[core] for k,v in pooled.items()}) if core.any() else None)
    return out
def main(a):
    arms=k.arms(a)
    rows,body,bank=measurements(arms)
    cars=[v for v in rows if v['actor']!='static']
    bg=[v for v in rows if v['actor']=='static']
    assert len(cars)==54
    groups={}
    for name in ['all','LF','FR','without_a19','without_a11',*sorted({r['actor'] for r in cars})]:
        members=[r for r in cars if name in ('all',r['actor'],r['pair']) or name.startswith('without_') and name!='without_'+r['actor']]
        groups[name]=group(members,bank)
    assert groups['all']['rays']==6359
    if a.mode=='check':
        assert groups['all']['success']==[47,28,32,41]
        assert groups['all']['pooled']['good'][1]==3751
    rec=k.header(a,arms,__file__)
    rec.update(rows=rows,groups=groups,body=body,registration_order=['real',*rec['order'],'Omni40K'],
        appearance_order=['real',*rec['order']],camera_order=['front','paired side'],static={pair:appearance([r for r in bg if pair in ('all',r['pair'])]) for pair in ('all','LF','FR')},
        dependencies={'metric':k.sha(m.__file__),'registration':k.sha(reg.__file__),'depth':k.sha(zscore.__file__),'prior':k.sha(k.B7/'records/registration.json')},
        protocol=['Physical raw RGB, old 832x480 canvas and motion-compensated samples. Residual subtracts the real signed inter-camera difference before absolute reduction.',
          '54 vehicle units for appearance, 48 with >=30 supported patches for geometry and alignment. Includes registration failures in the depth and coverage denominators.',
          'Registration success and <=2 px count use all eligible units. Two-method intersection is independent of the real and Omni match outcome. Omni is the old fully fitted 40K reference.',
          'Depth hit requires alpha >= .5 and |Z error| <= .15 + .025 Z m in both cameras. MAE uses joint coverage. Independent actor MAE requires both solo maps to cover both cameras.',
          'Mean owner and static values are composited contributions. Body masks are a11 projected boxes intersected with semantic vehicle labels, with even 960 subpixels and a 3x3 erosion for inner coverage. These are diagnostic masks, not independent instance labels.',
          'Equal means are per timestamp, camera pair and actor. Pooled and core use point weighting. Alternate pixel uses floor(uv), primary floor(uv+0.5).'])
    main=groups['all'];focus=next(r for r in rows if r['name']=='044_LF_a11')
    print(rec['order'],main['rays'],main['success'],main['pooled']['good'],focus['depth']['by_cam'],flush=True)
    k.output(a,'metrics',rec)
if __name__=='__main__':main(k.cli())

