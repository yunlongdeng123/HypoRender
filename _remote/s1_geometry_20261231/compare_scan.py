#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Summarize verified, complete score_scan.py blocks with paired time resampling."""
import sys,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
if 'score_scan' not in sys.modules:
    sys.path.insert(0,str(HERE))
import score_scan as sc
assert Path(sc.__file__).resolve()==HERE/'score_scan.py'
from score_scan import e,common,stats,photo,np,CAMS,FROZEN
WHOLE=photo.FIELDS
OBJ=photo.MEASURES
GROUPS=('common14','main15')
ZONES={'outside':[0,1,2,3],'near':[1,3],'far':[0,2],'static':[0,1],'unknown':[2,3]}
A7=(154,CAMS[0],'a7')
def key(r):
    return r['raw'],r['camera'],r.get('actor')
def sub(left,right,fields):
    assert key(left)==key(right)
    row=dict(raw=left['raw'],camera=left['camera'])
    if 'actor' in left:
        assert sc.metadata(left)==sc.metadata(right)
        row['actor']=left['actor']
    for field in fields:
        a,b=left[field],right[field]
        assert (a is None)==(b is None)
        if a is None:assert field.startswith('core_')
        else:assert math.isfinite(a) and math.isfinite(b)
        row[field]=None if a is None else a-b
    return row


def join_s10(ctx,docs,obs,align,hashes):
    if ctx['test']:return
    root=e.W/'s1_scan_20261230/score'
    assert e.sha(root/'summary.json')=='7948b7750384478d5e93a6a3a32ae4eee1e97ee28494d00c114ffbdeaae8d652'
    prov=e.read(root/'summary.json')['provenance']
    assert prov['contract']['checkpoint']=='492dc9c7179f37bcf5378b7df3de55ec7c2b498f0eee3484b4788696c135ebad'
    assert prov['contract']['manifests']['S10']==e.sha(root.parent/'F10/manifest.json')
    frames=[];old=[];pairs=[]
    for path,raws in sc.groups(ctx):
        p=root/path.name
        assert e.sha(p)==prov['blocks'][path.name]
        h=sc.read_block(dict(ctx,id=prov['fingerprint']),p,raws)
        frames+=h['frames'];old+=h['objects'];pairs+=h['registration']
    cur=docs['G10']
    assert len(frames)==len(cur['images']) and len(old)==len(obs) and len(pairs)==len(align)
    for a,b in zip(cur['images'],frames):
        assert key(a)==key(b) and a['gt_rgb']==b['gt_rgb'] and a['ssim_centers']==b['ssim_centers']
        for k in ['pixels',*FROZEN]:assert a['background'][k]==b['background'][k]
        a['background']['S10']=b['background']['S10']
    for a,b in zip(obs,old):
        assert a['index']==b['index'] and sc.metadata(a['scores'])==sc.metadata(b['scores'])
        if 'outside' in a:
            assert a['outside']['pixels']==b['outside']['pixels']
            a['outside']['S10']=b['outside']['S10']
    for a,b in zip(align,pairs):
        for k in ['raw','actor','beam_sha','pair','beams']:assert a[k]==b[k]
        for grid in sc.GRIDS:
            assert a[grid]['real']==b[grid]['real']
            a[grid]['S10']=b[grid]['S10']
    docs['S10']=dict(images=frames,objects=[r['scores'] for r in old])
    hashes['prior_summary']=e.sha(root/'summary.json')

def collect(ctx):
    frames=[];obs=[];align=[];hashes={}
    for path,raws in sc.groups(ctx):
        doc=sc.read_block(ctx,path,raws)
        hashes[path.name]=e.sha(path)
        frames+=doc['frames'];obs+=doc['objects'];align+=doc['registration']
    model=ctx['tag']
    docs={model:dict(images=frames,objects=[r['scores'] for r in obs])}
    for tag,h in ctx['historical'].items():
        docs[tag]=dict(images=[h['images'][r['raw']*3+CAMS.index(r['camera'])] for r in frames],
                       objects=[h['objects'][r['index']] for r in obs])
        for x,y in zip(frames,docs[tag]['images']):
            assert key(x)==key(y) and x['ssim_centers']==y['ssim_centers']
        for x,y in zip(docs[model]['objects'],docs[tag]['objects']):
            assert sc.metadata(x)==sc.metadata(y)
    assert len({key(r) for r in docs[model]['objects']})==len(obs)
    if not ctx['test']:
        assert (len(frames),len(obs),len(align))==(597,2517,606)
    else:
        for entry in frames:
            assert entry['background']['I10']==entry['background'][model]
        for entry in align:
            for grid in sc.GRIDS:assert entry[grid]['I10']==entry[grid][model]
    join_s10(ctx,docs,obs,align,hashes)
    return docs,obs,align,hashes

def selected(rows,tags):
    return [r for r in rows if r['actor'] in tags and r['pixels_480']>=128]

def coverage(ctx,doc):
    image=doc['images']
    out=dict(whole=e.avg(image,WHOLE),whole_camera={c:e.avg([r for r in image if r['camera']==c],WHOLE)
               for c in CAMS},a18=e.avg([r for r in doc['objects'] if r['actor']=='a18'],OBJ))
    for cohort in GROUPS:
        tags=ctx[cohort]
        rows=selected(doc['objects'],tags)
        view=out[cohort]=common.summary(rows,tags,OBJ)
        view['core_observations']=sum(r['core_lpips'] is not None for r in rows)
        view['actors_equal_by_camera']={c:common.summary([r for r in rows if r['camera']==c],tags,OBJ)['actors_equal']
                                       for c in CAMS}
        if not ctx['test']:
            assert view['views_equal']['n']==(2079 if cohort=='common14' else 2220)
            assert view['actors_equal']['n']==len(tags)
    return out

def paired(rows,fields,tags,test):
    result={}
    for metric in fields:
        obs=[v for v in rows if v[metric] is not None]
        active=[a for a in tags if any(r.get('actor','whole')==a for r in obs)]
        if not active:
            assert test
            result[metric]=dict(pairs=0,delta=None)
            continue
        d=np.array([r[metric] for r in obs],float)
        t=np.array([r['raw'] for r in obs],int)
        g=np.array([active.index(r.get('actor','whole')) for r in obs],int)
        means=np.bincount(g,weights=d)/np.bincount(g)
        cell=result[metric]=dict(pairs=len(obs),matched_raws=len(set(t)),delta=float(means.mean()),
                                 by_camera={})
        for cam in CAMS:
            choose=np.array([r['camera']==cam for r in obs])
            if not choose.any():continue
            n=np.bincount(g[choose],minlength=len(active))
            total=np.bincount(g[choose],weights=d[choose],minlength=len(active))
            cell['by_camera'][cam]=dict(n=int(n.sum()),actors=int((n>0).sum()),
                observations_equal=float(d[choose].mean()),actors_equal=float((total[n>0]/n[n>0]).mean()))
        if tags!=['whole']:
            cell['per_actor']=dict(zip(active,means.tolist()))
            gain=means*(-1 if metric.endswith('lpips') else 1)
            cell['actor_count']=dict(wins=int((gain>0).sum()),ties=int((gain==0).sum()),losses=int((gain<0).sum()))
        if not test:
            assert active==tags
            cell['blocks']={}
            for w in stats.SIZES:
                q=stats.sample(d,t,g,tags,w,False)
                cell['blocks'][str(w)]=q['equal']
                if w==10 and metric in ('target_lpips','core_lpips','context_lpips'):
                    cell['by_actor_intervals']=q['by_actor']
    return result

def contrast(ctx,trial,ref):
    def diffs(items,base,fields):
        assert len(items)==len(base)
        return [sub(a,b,fields) for a,b in zip(items,base)]
    out=dict(whole=paired(diffs(trial['images'],ref['images'],WHOLE),WHOLE,['whole'],ctx['test']))
    for name in GROUPS:
        tags=ctx[name]
        rows=diffs(selected(trial['objects'],tags),selected(ref['objects'],tags),OBJ)
        out[name]=paired(rows,OBJ,tags,ctx['test'])
    sparse=lambda d:[r for r in d['objects'] if r['actor']=='a18']
    out['a18']=e.avg(diffs(sparse(trial),sparse(ref),OBJ),OBJ)
    return out

def bmetric(n,s,g):
    return dict(pixels=int(n),gray=int(g),psnr=10*math.log10(3*255**2*n/s) if n and s else None,
                gray_pct=100.*g/n if n else None)
def strata(frames,tag):
    # Per-image sufficient statistics in 64-bit integers. Pool before taking the log.
    return np.array([[r['background']['pixels'],r['background'][tag]['sse'],r['background'][tag]['gray']]
            for r in frames],np.int64)
def bsummary(data,masks):
    def zones(table):
        return {z:bmetric(*table[:,cols].sum(1)) for z,cols in ZONES.items()}
    return dict(**zones(data.sum(0)),by_camera={c:zones(data[m].sum(0)) for c,m in masks.items()})
def back_delta(one,two,raw,masks,test):
    assert np.array_equal(one[:,0],two[:,0])
    def evaluate(a,b,t):
        result={}
        for label,cols in ZONES.items():
            x,y=a[:,:,cols].sum(2),b[:,:,cols].sum(2)
            data=np.stack((x[:,0],x[:,1],y[:,1],x[:,2]-y[:,2]),1)
            def compute(rows):
                n,u,v,g=rows.T
                with np.errstate(divide='ignore',invalid='ignore'):
                    return {'psnr':10*np.log10(v/u),'gray_pp':100*g/n}
            score=compute(data.sum(0))
            cell=result[label]={k:(float(v) if np.isfinite(v) else None) for k,v in score.items()}
            if test:continue
            totals=np.zeros((20,4))
            np.add.at(totals,t//10,data)
            reps=compute(stats.multiplicities(10)@totals)
            loo=compute(totals.sum(0)-totals)
            cell['block10']={k:stats.interval(reps[k],loo[k],np.count_nonzero(totals[:,0])) for k in score}
        return result
    return dict(**evaluate(one,two,raw),by_camera={c:evaluate(one[m],two[m],raw[m]) for c,m in masks.items()})
def fixed(ctx,docs,obs):
    rows=[]
    wanted={k for k in ctx['anchors'] if k[0] in ctx['contract']['raws']}
    for j,o in enumerate(obs):
        r=o['scores']
        if key(r) not in wanted:continue
        z=o['outside']
        entry=dict(**sc.metadata(r),models={})
        for tag,d in docs.items():
            scores=d['objects'][j]
            assert sc.metadata(r)==sc.metadata(scores)
            entry['models'][tag]=dict(**{f:scores[f] for f in OBJ},outside=bmetric(z['pixels'],*z[tag]))
        rows.append(entry)
    assert {key(r) for r in rows}==wanted and len(rows)==len(wanted)
    return rows
def alignments(ctx,records,models):
    names=['real',*models]
    tag=ctx['tag']
    actors=sorted({r['actor'] for r in records if r['actor']!='static'},key=lambda a:int(a[1:]))
    cars=[r for r in records if r['actor']!='static']
    if not ctx['test']:assert len(cars)==242 and len(records)-len(cars)==364 and len(actors)==8
    result=dict(actors=actors,pairs={'LF':'front and front-left','FR':'front and front-right'},
            unit='832 canvas pixels',definition='Groups of >=30 common beams. Bidirectional patch displacement. '
            'Success = accepted and displacement <=2 px. Denominator includes rejected groups.',
            beam_threshold=30,grid_offsets={sc.GRID:[0,0],sc.GRIDS[1]:ctx['contract']['grid_offset']})
    for grid in sc.GRIDS:
        def group(rows,interval=False):
            if not rows:return dict(n=0)
            xy=np.array([[r[grid][k][1] if r[grid][k][0] else np.nan for k in names] for r in rows],float)
            ok=np.isfinite(xy);mutual=ok.all(1)
            success=ok&(xy<=2)
            avg=lambda a:float(a.mean()) if len(a) else None
            cell=dict(n=len(rows),shared_valid=int(mutual.sum()),beams=sum(r['beams'] for r in rows),
                      models={},paired={})
            for j,k in enumerate(names):
                cell['models'][k]=dict(valid=int(ok[:,j].sum()),le2=int(success[:,j].sum()),
                    le2_pct_all=float(100*success[:,j].mean()),mean_valid_px=avg(xy[ok[:,j],j]),
                    mean_shared_px=avg(xy[mutual,j]))
            j=names.index(tag)
            for ref in [k for k in models if k!=tag]:
                b=names.index(ref);both=ok[:,j]&ok[:,b]
                change=100*(success[:,j].astype(float)-success[:,b])
                delta=cell['paired'][tag+'_minus_'+ref]=dict(valid_both=int(both.sum()),
                    delta_px=avg(xy[both,j]-xy[both,b]),le2_pp=float(change.mean()),
                    gained=int((change>0).sum()),lost=int((change<0).sum()))
                if interval and not ctx['test']:
                    t=np.array([r['raw'] for r in rows])
                    delta['le2_pp_block10']=stats.sample(change,t,np.zeros_like(t),['all'],10,False)['equal']
            return cell
        def split(rows):
            return dict(all=group(rows,True),
                       by_pair={p:group([r for r in rows if r['pair']==p],True) for p in ('LF','FR')})
        result[grid]=dict(vehicles=split(cars),static=split([r for r in records if r['actor']=='static']),
                  by_actor={a:group([r for r in cars if r['actor']==a]) for a in actors})
    return result

def protocol_check(ctx,models,fixed_rows):
    stats.self_check()
    tags=ctx['common14'];history=ctx['historical'];prior=ctx['protocol']
    for name in FROZEN:
        ref=prior['models'][name]
        score=coverage(dict(ctx,test=False),history[name]) if ctx['test'] else models[name]
        for f in common.FIELDS:
            assert abs(score['common14']['actors_equal'][f]-ref['actors_equal'][f])<1e-12
        for f in WHOLE:
            assert abs(score['whole'][f]-ref['whole'][f])<1e-12
            for cam in CAMS:
                assert abs(score['whole_camera'][cam][f]-ref['whole_camera'][cam][f])<1e-12
        b=models[name]['background']
        frame=next(r['models'][name]['outside'] for r in fixed_rows if key(r)==A7)
        for k,expected in prior['background'][name].items():
            if k=='a7_raw154':actual=frame
            elif ctx['test']:continue
            elif k=='front':actual=b['by_camera'][CAMS[0]]['outside']
            else:actual=b[k]
            for f,v in expected.items():
                assert abs(actual[f]-v)<1.e-7,(name,k,f,v,actual[f])
    rows=[sub(x,y,['target_lpips']) for x,y in zip(selected(history['I10']['objects'],tags),
                                                   selected(history['Omni40']['objects'],tags))]
    lock=prior['paired']['I10_minus_Omni40']['vehicles']['target_lpips']
    test=paired(rows,['target_lpips'],tags,False)['target_lpips']
    assert abs(test['delta']-lock['delta'])<1.e-12
    assert test['blocks']==lock['blocks'] and test['pairs']==lock['pairs']
    for c in CAMS:
        assert abs(test['by_camera'][c]['actors_equal']-lock['by_camera'][c]['actors_equal'])<1.e-12
    # Verify that a replay can never be counted as a new experiment.
    replay=e.read(photo.N/'F10/manifest.json')
    replay['checkpoint_path']=str(sc.ROOT/'replay.pt')
    try:sc.bindings('G10',replay,history)
    except AssertionError:pass
    else:raise AssertionError('Historical checkpoint accepted as a new model')
    try:sub(rows[0],dict(rows[0],camera='wrong'),['target_lpips'])
    except AssertionError:pass
    else:raise AssertionError('Unpaired camera accepted')
    return dict(locked_photo_scores=True,locked_background='a7_raw154' if ctx['test'] else 'all_locked_regions',
          missing_actor_resample_excluded=True,replay_rejected=True,unpaired_camera_rejected=True,
          I10_minus_Omni40_common14=dict(target_lpips=test['delta'],actor_count=test['actor_count'],
                block10=test['blocks']['10'],pairs=test['pairs']))

def assemble(ctx,docs,obs,align,blocks):
    tag=ctx['tag'];frames=docs[tag]['images']
    raws=np.array([r['raw'] for r in frames])
    masks={c:np.array([r['camera']==c for r in frames]) for c in CAMS}
    tables={k:strata(frames,k) for k in docs}
    anchors=fixed(ctx,docs,obs)
    models={}
    for k,d in docs.items():
        models[k]=dict(**coverage(ctx,d),background=bsummary(tables[k],masks))
    checks=protocol_check(ctx,models,anchors)
    pairs={}
    for base in [k for k in docs if k!=tag]:
        delta=pairs[tag+'_minus_'+base]=contrast(ctx,docs[tag],docs[base])
        delta['background']=back_delta(tables[tag],tables[base],raws,masks,ctx['test'])
        for name in GROUPS:
            for f in OBJ:
                v=delta[name][f]['delta']
                if v is None:continue
                left=models[tag][name]['actors_equal'][f]
                right=models[base][name]['actors_equal'][f]
                assert abs(left-right-v)<1e-10
    if ctx['test']:
        for r in frames:
            sc.same_scores(r,ctx['historical']['I10']['images'][r['raw']*3+CAMS.index(r['camera'])],WHOLE)
        for name in GROUPS+('whole',):
            for v in pairs[tag+'_minus_I10'][name].values():
                assert v['delta'] is None or abs(v['delta'])<2.e-5
    settings=dict(raw_times=len(set(raws)),images=len(frames),all_object_views=len(obs),registration_groups=len(align),
        fixed_observations=len(anchors),common14=ctx['common14'],main15=ctx['main15'],sparse='a18',
        cameras=list(CAMS),split='Training views, 199 times x 3 cameras' if not ctx['test'] else 'I10 replay subset only',
        mask='Frozen physical 480 x 320 labels on valid 960 x 640 images. 5x5 erosion, minimum 8 core pixels.',
        region='At least 128 target pixels at 480 for aggregate metrics. Fixed samples and sparse a18 retain all sizes.',
        target='Identical crop and identity per observation. Neutral fill outside target or core. Context uses the unmasked crop.',
        averages='Primary actors_equal averages over observations of each car, then over represented cars. '
           'views_equal and by_camera are observation means. Whole frames are image means.',
        background='Pooled 8-bit RGB PSNR and gray percentage. Outside excludes all 16 vehicles, static=0, unknown=255. '
           'Near means <=6 pixels from an identity at 480. Gray requires range<=10, luma 64-192, 7x7 SD<=3, RGB MAE>=20.',
        pair_direction=tag+' minus baseline. Higher PSNR/SSIM and lower LPIPS/gray percentage are better.',
        intervals='No inference on replay subset' if ctx['test'] else
            'Paired time-block bootstrap, non-overlapping 10 timestamps (last 9), all cameras and cars together. '
            '5 and 20 sensitivity for photo scores. Missing-car replicates excluded. Percentile 95% intervals within this scene.',
        draws=stats.DRAWS,seed=stats.SEED,weights=ctx['historical']['I10']['weights'])
    return dict(status=ctx['contract']['status'],production=not ctx['test'],model=tag,
        protocol=settings,checks=checks,models=models,pairs=pairs,
        registration=alignments(ctx,align,docs),fixed_observations=anchors,
        provenance=dict(contract=ctx['contract'],fingerprint=ctx['id'],blocks=blocks,comparison=e.sha(__file__)))

def finish(ctx):
    summary=assemble(ctx,*collect(ctx))
    path=ctx['out']/'summary.json'
    digest=sc.write(ctx,path,summary)
    if ctx['test']:
        rows=summary['pairs'][ctx['tag']+'_minus_I10']
        receipt=dict(status='TEST_I10_REPLAY',production=False,checks=summary['checks'],
          protocol=summary['protocol'],summary_sha256=digest,asset=str(path),provenance=summary['provenance'],
          replay_delta={k:{metric:row['delta'] for metric,row in rows[k].items()} for k in ('whole',*GROUPS)},
          note='Only checks the scoring protocol on historical I10. No G10 result.')
        sc.write(ctx,HERE/'score_test.json',receipt)
    print('VERIFIED' if ctx['verify'] else 'SCORED',summary['status'],path,digest,path.stat().st_size,photo.resources(),flush=True)

if __name__=='__main__':
    ctx=sc.context(sc.args())
    for path,raws in sc.groups(ctx):sc.verify_frames(ctx,sc.read_block(ctx,path,raws))
    finish(ctx)

