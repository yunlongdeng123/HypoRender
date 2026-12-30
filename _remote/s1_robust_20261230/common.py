"""Audit scene065 common targets and native backgrounds. Single CPU, no network.
Run: /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB common.py [--verify]
"""
import os,sys,hashlib,json,math,zipfile,pickletools,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'s1_identity_20261230'
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.path.insert(0,str(SOURCE))
import score_uncertainty as stats
import background_review as bg
from score_photo import e,cv2,np,N,OUT,MASK,MASKS,resources
assert e.sha(bg.__file__)=='8d32b18aec2e8af2002de51b78f87f476119755d4370f139c07917a16a0d37f9'
assert e.sha(stats.__file__)=='ef6778de1141ad6e478c129914211381f2dada5c0619512043a41fa94f1f68a0'
assert len(os.sched_getaffinity(0))==cv2.getNumThreads()==1 and not os.environ['CUDA_VISIBLE_DEVICES']
W=e.W
TAGS=('F10','I10','Omni40')
OUTPUT=HERE/'common.json'
SCORES={'F10':'45ca0ccce11df5830b9cb08bc5a0a29e8d09f364791ebd888292d10558462fb2',
        'I10':'96b4d6441b775e240e2132641b9490816062746b0f5a1bb625cdeaf981d5c665',
        'Omni40':'cb6b4bfe4dec76015ee10c43297d1ca1b1438ae308ee5c49f43daac11cc8331c'}
FIELDS=('target_psnr','target_ssim_y','target_lpips','context_lpips','core_lpips')
def metadata(doc):
    # Read only a 45 KB pickle opcode stream. Do not unpickle the checkpoint or read tensors.
    ck=W/'s1_registration_20261227/omni/cache/full_040000.pt'
    assert doc['evidence']['checkpoint']==e.OMNI==ck.resolve().stem
    with zipfile.ZipFile(ck) as f:
        index,=[a for a in f.infolist() if a.filename.endswith('/data.pkl')]
        assert index.file_size==45498
        data=f.read(index)
    h=e.digest(data)
    assert h=='049b8b6670bf47756ddaaf9e1f9356a562da333c9e1555bf01050337cede491d'
    ops=list(pickletools.genops(data))
    j=next(i for i,(_,s,_) in enumerate(ops) if s=='roster')
    assert ops[j+5][1]=='RigidNodes'
    first=next(i for i,(_,s,_) in enumerate(ops) if s=='model_instance')
    assert first==j+13
    values=[];memo={};keys=[]
    for op,s,_ in ops[first:]:
        if op.name=='APPENDS':break
        if op.name=='BINUNICODE':keys.append(s)
        if op.name=='LONG_BINPUT' and len(keys)==len(values)+1:memo[s]=keys[-1]
        if op.name=='LONG_BINGET':keys.append(memo[s])
        if op.name.startswith('BININT'):values.append(s)
    assert keys==['model_instance','dataset_instance','true_instance']*16 and len(values)==len(keys)
    orig=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065/instances/instances_info.json'
    roster=N/'runtime/evidence/actor_roster.json';cross=W/'hugsim_alignment_20261206/data/actor_mapping.json'
    assert e.sha(orig)=='e362703d1d320557e9283c60454149fe5cfd35f28a9989414f446447820393f5'
    assert e.sha(roster)=='f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db'
    assert e.sha(cross)=='5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1'
    truth=e.read(orig);ours=e.read(roster);owners=e.read(cross)['owner_to_track']
    assert all(owners[k]==ours[k] for k in owners)
    active={tid:f'a{int(k)-1}' for k,tid in owners.items()}
    assert len(active)==16 and set(active.values())==set(doc['actors'])
    nodes=[]
    for model,dataset,true in zip(values[::3],values[1::3],values[2::3]):
        row=truth[str(true)]
        assert model==len(nodes) and dataset==true and row['class_name']=='Vehicle'
        nodes.append(dict(model=model,raw_id=true,track=row['id'],actor=active.get(row['id'])))
    assert len(set(x['track'] for x in nodes))==16
    same=sorted([x['actor'] for x in nodes if x['actor']],key=lambda s:int(s[1:]))
    extra={tag:t for t,tag in active.items() if tag not in same}
    assert len(same)==14 and set(extra)=={'a13','a18'}
    return dict(roster=nodes,common=same,ours_only=extra,omni_only=[n for n in nodes if not n['actor']],
        pins={str(f):e.sha(f) for f in (orig,roster,cross)},checkpoint=e.OMNI,data_pkl=h)
def background(docs):
    scene=bg.check_inputs()
    roots=[*bg.ROOTS,e.WORK/'Omni40']
    logs=[e.read(r/'manifest.json') for r in roots]
    for root,m,tag in zip(roots,logs,TAGS):
        assert e.sha(root/'manifest.json')==docs[tag]['evidence']['source_manifest']
        e.validate_rows(m,e.ALL,scene)
    # For the background complement remove ALL active vehicles, not just the 14 paired ones.
    panel,=[t for t in e.read(bg.PANEL)['rows'] if t['file']=='a7.webp']
    sizes=np.zeros((3,6,3),dtype=np.float64)
    labels=['outside','front','near','a7_raw154','static','unknown']
    for seq,key in enumerate(e.ALL):
        i,c=key
        ref=scene['index'][key]
        p=MASK/ref['file']
        assert e.sha(p)==ref['sha256']
        with np.load(p,allow_pickle=False) as z:phy=z['physical']
        outside=(phy==0)|(phy==255)
        near=cv2.distanceTransform(outside.astype('u1'),cv2.DIST_L2,5)<=6
        # 4 groups ordered by static/unknown and proximity. Keep optical validity at 960.
        code=cv2.resize((2*(phy==255)+near.astype(int)).astype('u1'),(960,640),interpolation=cv2.INTER_NEAREST)
        code[(~scene['valid'][c])|(cv2.resize(outside.astype('u1'),(960,640),interpolation=cv2.INTER_NEAREST)==0)]=4
        idx=code.ravel();cnt=np.bincount(idx,minlength=5)[:4]
        gt=e.gt_at(scene,key)
        for j,(root,m) in enumerate(zip(roots,logs)):
            pred=bg.render(root,m,key)
            sq,_,gray,_=bg.error(gt,pred)
            vals=np.stack([cnt,np.bincount(idx,sq.ravel(),minlength=5)[:4],
                           np.bincount(idx,gray.ravel(),minlength=5)[:4]],axis=1)
            ref_psnr=docs[TAGS[j]]['images'][seq]['psnr']
            valid=scene['valid'][c]
            assert abs(10*math.log10(3*255**2*valid.sum()/sq[valid].sum(dtype=float))-ref_psnr)<1e-7
            sizes[j,0]+=vals.sum(0)
            if c==e.CAMS[0]:sizes[j,1]+=vals.sum(0)
            sizes[j,2]+=vals[[1,3]].sum(0)
            sizes[j,4]+=vals[:2].sum(0);sizes[j,5]+=vals[2:].sum(0)
            if key==(panel['raw'],panel['camera']):
                x,y,u,v=panel['xyxy'];a=np.s_[y:v,x:u]
                keep=code[a]!=4
                sizes[j,3]=[keep.sum(),sq[a][keep].sum(dtype=float),gray[a][keep].sum()]
        if seq%150==0:print('views',seq,resources(),flush=True)
    assert np.all(sizes[:,:,0]==sizes[0,:,0])
    results={}
    for tag,row in zip(TAGS,sizes):
        results[tag]={k:dict(pixels=int(n),psnr=round(10*math.log10(3*255**2*n/s),7),gray=int(g),
                     gray_pct=round(100*g/n,7)) for k,(n,s,g) in zip(labels,row)}
        print('BACKGROUND',tag,results[tag],flush=True)
    ref=e.read(SOURCE/'background_review.json')
    for tag in TAGS[:2]:
        for name,cell in zip(labels,[ref['summary']['outside'],ref['by_camera'][e.CAMS[0]]['outside'],
               ref['summary']['near_outside'],ref['examples']['a7']['stats']['outside'],
               ref['summary']['static'],ref['summary']['unknown']]):
            x=results[tag][name]
            assert (x['pixels'],x['gray'])==(cell['n'],cell[tag]['gray'])
            assert abs(x['psnr']-cell[tag]['psnr'])<.000051
    return results


def summary(rows,tags,fields=FIELDS):
    by={a:e.avg([r for r in rows if r['actor']==a],fields) for a in tags}
    active=[v for v in by.values() if v['n']]
    return dict(by_actor=by,actors_equal=e.avg(active,fields),views_equal=e.avg(rows,fields),
        by_camera={cam:e.avg([r for r in rows if r['camera']==cam],fields) for cam in e.CAMS})
def sampled(rows,field,tags):
    rows=[r for r in rows if r[field] is not None]
    raw=np.array([r['raw'] for r in rows])
    group=np.array([tags.index(r.get('actor','whole')) for r in rows])
    d=np.array([r[field] for r in rows],float)
    assert set(group)==set(range(len(tags))) and np.isfinite(d).all()
    means=np.bincount(group,weights=d)/np.bincount(group)
    rec=dict(pairs=len(rows),matched_raws=len(set(raw)),delta=means.mean(),
       per_actor={a:float(x) for a,x in zip(tags,means)},by_camera={})
    for cam in e.CAMS:
        selected=np.array([r['camera']==cam for r in rows])
        totals=np.bincount(group[selected],minlength=len(tags))
        valid=totals>0
        if not valid.any():continue
        x=np.bincount(group[selected],weights=d[selected],minlength=len(tags))
        rec['by_camera'][cam]=dict(n=int(selected.sum()),actors=int(valid.sum()),
            observations_equal=d[selected].mean(),actors_equal=(x[valid]/totals[valid]).mean(),
            by_actor={tags[j]:dict(n=int(totals[j]),delta=x[j]/totals[j]) for j in np.flatnonzero(valid)})
    blocks={}
    for width in stats.SIZES:
        scores=stats.sample(d,raw,group,tags,width,False)
        blocks[str(width)]=scores['equal']
        if width==10:rec['by_actor_intervals']=scores['by_actor']
    rec['blocks']=blocks
    rec['windows10']=[]
    for i in range(0,199,10):
        select=(raw>=i)&(raw<i+10)
        contribution=(d[select]/np.bincount(group)[group[select]]).sum()/len(tags)
        rec['windows10'].append(dict(raw=[i,min(198,i+9)],n=int(select.sum()),contribution=contribution))
    assert abs(sum(x['contribution'] for x in rec['windows10'])-rec['delta'])<1e-12
    return rec
def compare(docs,tags):
    def chosen(objects,n=128):return [r for r in objects if r['actor'] in tags and r['pixels_480']>=n]
    scores={}
    for label,doc in docs.items():
        rows=chosen(doc['objects'])
        assert len(rows)==2079
        main=summary(rows,tags)
        main.update(all_sizes=summary(chosen(doc['objects'],1),tags)['actors_equal'],
            whole=e.avg(doc['images']),whole_camera={c:e.avg([r for r in doc['images'] if r['camera']==c]) for c in e.CAMS})
        scores[label]=main
        print(label,main['actors_equal'],flush=True)
    pairs={}
    for x,y in [('I10','Omni40'),('I10','F10'),('F10','Omni40')]:
        images,objects=stats.compare.paired(docs[x],docs[y])
        target=chosen(objects)
        assert len(set((r['actor'],r['raw'],r['camera']) for r in target))==len(target)==2079
        result=dict(whole={},vehicles={},ordering={})
        for f in e.METRICS:result['whole'][f]=sampled(images,f,['whole'])
        for f in FIELDS:
            m=sampled(target,f,tags)
            assert abs(m['delta']-(scores[x]['actors_equal'][f]-scores[y]['actors_equal'][f]))<1e-9
            sign=-1 if f.endswith('lpips') else 1
            order=sorted(tags,key=lambda a:sign*m['per_actor'][a],reverse=True)
            result['ordering'][f]=dict(best_to_worst=order,
                wins=[a for a in order if sign*m['per_actor'][a]>0],
                losses=[a for a in order if sign*m['per_actor'][a]<0])
            result['vehicles'][f]=m
        pairs[x+'_minus_'+y]=result
    return scores,pairs
def table_checks(scores,pairs,bg_scores):
    matches={}
    for k,expected in [('I10',[22.96,.744,.0889,.2694]),('Omni40',[22.19,.695,.0653,.1301])]:
        values=[round(scores[k]['actors_equal'][f],digits) for f,digits in zip(FIELDS,[2,3,4,4])]
        matches[k]=dict(reported=expected,measured=values,match=values==expected)
    for k,expected in zip(TAGS,([26.14,.556,.449,2.563,0],[25.22,1.578,3.077,3.443,14.35],[28.07,.034,.019,.046,0])):
        row=bg_scores[k]
        values=[round(row['outside']['psnr'],2)]+[round(row[n]['gray_pct'],digits)
            for n,digits in zip(('outside','front','near','a7_raw154'),(3,3,3,2))]
        matches['bg_'+k]=dict(reported=expected,measured=values,match=values==expected)
    wins=pairs['I10_minus_Omni40']['ordering']['target_lpips']
    a,b=len(wins['wins']),len(wins['losses'])
    matches['actor_wins']=dict(reported=[6,8],measured=[a,b],match=[a,b]==[6,8])
    return matches
def report(background_result=None):
    docs,files=stats.inputs(TAGS)
    assert files==SCORES
    ids=metadata(docs['Omni40'])
    scores,pairs=compare(docs,ids['common'])
    bg_scores=background(docs) if background_result is None else background_result
    checks=table_checks(scores,pairs,bg_scores)
    print('CHECKS',checks,flush=True)
    print('LPIPS',pairs['I10_minus_Omni40']['ordering']['target_lpips'],flush=True)
    output=dict(schema='scene065.common14.v1',source=e.sha(__file__),files=files,
        mapping=ids,models=scores,paired=pairs,background=bg_scores,checks=checks,
        camera_order=e.CAMS,vehicle_fields=FIELDS,protocol=[
        'Frozen 960x640 physical views. Three models, 597 identical camera/time keys each. Image scores averaged equally over views. Identity scores use the same mask fingerprints and identical crops at each actor/time/camera key.',
        'Exact Omni40 roster from the pinned checkpoint metadata only. Match 16 RigidNodes to Waymo vehicle track UUIDs, intersect with 16 active scene actors. Use the resulting 14 common actors and at least 128 low-resolution identity pixels for main metrics. Average observations per car then weight cars equally. Context includes surroundings.',
        'Deltas use first minus second. Negative LPIPS is better. Paired actor ranks sort the unrounded mean deltas best to worst. Camera breakdowns use only represented actors and report their counts.',
        'Non-overlapping blocks starting at raw 0. Shared draws across cameras and actors. Equal-actor bootstrap estimates require all actors represented in a draw. Each actor interval requires that actor. Percentile 95% sensitivity for this scene only.',
        'Background pools all optically valid pixels outside all 16 active IDs including unknown. PSNR uses pooled RGB squared errors. Gray columns are percentages for outside, front, near and panel a7 raw154. Gray uses a 7x7 luma SD at most 3, RGB range at most 10, luma 64..192 and RGB MAE at least 20. Near means at most 6 low-resolution pixels from a vehicle.'],
        seed=stats.SEED,draws=stats.DRAWS,mask_manifest=MASKS,support=docs['I10']['support'],
        code_pins={str(p):e.sha(p) for p in [bg.__file__,stats.__file__,stats.compare.__file__,e.SRC]})
    data=(json.dumps(output,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    assert len(data)<500000 and not OUTPUT.is_symlink()
    if '--verify' in sys.argv:assert OUTPUT.read_bytes()==data
    else:OUTPUT.write_bytes(data)
    print('OK',len(data),e.digest(data),resources(),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    report()

