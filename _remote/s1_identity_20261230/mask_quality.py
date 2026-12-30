"""CPU regression, target return pairs, 2D camera anchors and support. No GPU."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_build as mb
from mask_fields import *
import validate as val
from confusion import ingest,paired,summarize,alias
def anchors():
    details=read(BASE/'train_labels.json')['camera_tracks']['matched']
    frozen={tid:int(v['actor'][1:])+1 for tid,v in details.items() if v['actor'] is not None}
    boxes=tl._camera_boxes()
    maps=tl.calibration()
    def at(i,k,valid,sem):
        lens=boxes[i,k]
        xy=maps[k]
        anchor=tl.independent(lens,k,sem,valid,xy)
        if k==0:anchor[remap(np.zeros(SHAPE,'B'))!=0]=0
        sizes=np.bincount(anchor.ravel(),minlength=len(lens)+1)
        ids=np.array([0]+[frozen.get(uid,0) for uid,_ in lens],'B')
        ids[sizes<8]=0
        return ids[anchor]
    return at
def count(m):return int(np.count_nonzero(m))
def brief(d):
    return {a:sum(d[alias(x)][a] for x in ACT) for a in ('hit','n','fp','ignored','bg','empty_views','low_views')}
def run(preview=False,write=False):
    h=hashlib.sha256();legacy=hashlib.sha256()
    at=anchors()
    resources()
    cases=['train','physical']
    keys=cases+[a+'_core' for a in cases]
    states={s:val.new() for s in keys}
    hist={g:{cam:Counter() for cam in CAMS} for g in cases}
    details={g:{alias(a):Counter() for a in ACT} for g in cases}
    matrices={g:{cam:np.zeros((256,256),'i8') for cam in CAMS} for g in cases}
    patch=Counter();rows={}
    file=DEST/'manifest.json'
    if not preview:
        manifest=read(file)
        assert manifest['source']==sha(HERE/'mask_build.py')
        assert manifest['fields']==sha(E/'index.json') and len(manifest['rows'])==597
    for i in range(199):
        native,dynamic=tl.front(i,tl.FULL,h)
        old,_=tl.front(i,tl.OLD,legacy)
        changed=native!=old
        pairs={s:[] for s in states}
        for k,cam in enumerate(CAMS):
            if preview:
                arrays,prev,valid,sem=mb.scene(i,k,native,dynamic)
            else:
                _,sem,valid,_,prev=tl.read_masks(V[i,cam])
                f=DEST/name(i,k)
                r=manifest['rows'][i*3+k]
                assert r==dict(raw=i,camera=cam,index=k,file=f.name,sha256=sha(f))
                with np.load(f,allow_pickle=False) as z:arrays=dict(z.items())
                mb.sanity(arrays)
                if k:assert np.array_equal(arrays['train'],arrays['physical'])
            if not k and changed.any():
                assert np.all(old[changed]==0) and np.all(native[changed]==4)
                y=arrays['train'][changed]
                patch.update(frames=1,pixels=y.size,retained=count(y==4),other=count(OK[y]&(y!=4)),static=count(y==0),ignored=count(y==255))
            assert not np.any((arrays['physical']==0)&(prev!=0))
            if not k:assert not np.any((arrays['train']==0)&((native!=0)|dynamic))
            ref=at(i,k,valid,sem)
            sel=ref>0
            p=la.path(i,k)
            assert sha(p)==IDX['files'][p.name]
            with np.load(p,allow_pickle=False) as f:lidar=dict(f.items())
            for g in cases:
                image=arrays[g]
                pred=remap(image) if g=='train' and not k else image
                np.add.at(matrices[g][cam],(ref[sel],pred[sel]),1)
                q='ev' if g=='physical' else 'tr'
                core=tl.positive_core(image)
                for key,v in ((g,image),(g+'_core',core)):
                    pairs[key].append(ingest(states[key],key,i,k,v,lidar,q))
                oldgrid=native if not k and g=='train' else (remap(native) if not k else prev)
                a,b,c=[np.bincount(w.ravel(),minlength=256) for w in (image,oldgrid,core)]
                hist[g][cam].update(accepted=int(a[ACT].sum()),ignored=int(a[255]),static=int(a[0]),core=int(c[ACT].sum()),
                                    historical_positive=int(b[ACT].sum()),historical_static=int(b[0]),historical_ignored=int(b[255]),
                                    non_semantic=count(arrays['reason_'+g]==4),seed=count(arrays['static_ok']) if g=='train' else int(a[0]),
                                    road=count(arrays['road_ok']),road_historical=count(mb.road(i,k)) if k else 0)
                rows.setdefault(name(i,k),{})[g]=dict(positive=[int(z) for z in a[ACT]],core=[int(z) for z in c[ACT]],
                                      decisions=dict(zip(map(str,np.unique(arrays['reason_'+g])),map(int,np.unique(arrays['reason_'+g],return_counts=True)[1]))))
                for j in ACT:
                    details[g][alias(j)].update(positive=int(a[j]),core=int(c[j]),historic=int(b[j]),views=int(a[j]>0),core_views=int(c[j]>0))
        for s in states:paired(states[s],pairs[s])
        if i%70==0:print('SCORE',i,resources(),flush=True)
    assert h.hexdigest()==mb.INDEX['front']
    assert patch['frames']==29 and patch['retained']==patch['pixels']==22453
    print('PATCH',patch)
    strict={alias(a):[a] for a in ACT}
    grouped={**{alias(a):[a] for a in ACT if a not in (20,24)},'a19+a23':[20,24]}
    out={};findings=[]
    for g in cases:
        scores=summarize(states[g])
        cores=summarize(states[g+'_core'])
        risk=iq.observation_findings(scores['all'],states[g]['views'],states[g+'_core']['views'])
        findings.extend([dict(f,grid=g) for f in risk])
        a=sum(matrices[g].values())
        anchored=dict(strict=tl._score(a,strict),grouped=tl._score(a,grouped),
                      by_camera={cam:tl._score(m,grouped)['total'] for cam,m in matrices[g].items()})
        assert anchored['strict']['total']['support']==4750435
        print(g,risk,brief(scores['all']),brief(cores['all']))
        print('ANCHOR',anchored['strict']['total'],anchored['grouped']['total'])
        print('CAMERA',hist[g])
        print('CROSS',[(x,m['pairs']['conflict'],m['pairs']['both']) for x,m in scores['all'].items() if m['pairs']['n']])
        print('ACTOR',[(x,m['hit'],m['fp'],cores['all'][x]['fp'],details[g][x]['positive'],details[g][x]['historic']) for x,m in scores['all'].items()])
        print('WRONG',sorted(anchored['grouped']['pairs'].items(),key=lambda x:-x[1])[:8])
        out[g]=dict(actors=details[g],cameras=hist[g],anchors=anchored,visible=scores['all'],core=cores['all'],
                    visible_totals=brief(scores['all']),core_totals=brief(cores['all']))
    # Compare count as well as precision. Ignoring more cannot increase correct/support.
    refs={'quality/train_anchors.json':'58e7e11fdf7f331779ca43e7a423bb08be374762db12d0a7dc13c9d42d1895aa',
          'observed/confusion.json':'ab5de658013d6988cb598749697823ebd27690d9c0dd25a1bef4481efc278afb',
          'quality/return_scores.json':'73e7455ace47263439fe39248fcdd24442913214ea3f67e63708b11709643c24'}
    for key,digest in refs.items():assert sha(M/key)==digest
    ref=read(M/'quality/train_anchors.json')
    training=read(M/'observed/confusion.json')['summary']['train']['all']
    scores=read(M/'quality/return_scores.json')['summary']
    def regression(g,history):
        row=out[g]
        base=row['history']=dict(visible=brief(history),
                     anchors={k:ref[k]['total'] for k in ['strict','grouped']})
        a=base['visible'];b=row['visible_totals']
        if a['n']!=b['n'] or b['hit']<=a['hit'] or b['fp']>=a['fp']:
            findings.append(iq.issue('RETURN_REGRESSION','block','Visible hit count and foreign return guard failed.',grid=g))
        for group in ['strict','grouped']:
            a=base['anchors'][group];b=row['anchors'][group]['total']
            if a['support']!=b['support'] or b['correct']<=a['correct']:
                findings.append(iq.issue('CAMERA_REGRESSION','block','Independent anchor support or correct count regressed.',grid=g,group=group))
            if b['wrong']>a['wrong']:
                findings.append(iq.issue('ANCHOR_CONFLICT','review','Independent wrong-ID count higher than original. Inspect pair breakdown.',grid=g,group=group,prior=a['wrong'],count=b['wrong']))
        if sum(v['accepted'] for v in row['cameras'].values())<sum(v['historical_positive'] for v in row['cameras'].values()):
            findings.append(iq.issue('POSITIVE_COVERAGE','block','Fewer total positive pixels than historical labels.',grid=g))
        if any(r['positive']==0 for r in row['actors'].values()):findings.append(iq.issue('MISSING_ACTOR','block','Missing actor.',grid=g))
    regression('train',training)
    regression('physical',scores['aligned']['all'])
    out['train']['history']['core']=brief(scores['train_core']['all'])
    if not preview:
        bindings={'history':refs,'mask':sha(file),'script':sha(Path(__file__)),'policy':iq.digest(iq.DEFAULTS),
                  'audit':{x.name:sha(x) for x in (Path(iq.__file__),BASE/'laser.py',BASE/'train_labels.py',BASE/'validate.py',BASE/'confusion.py',
                      BASE/'train_labels.json',M/'laser/index.json')}}
        doc=dict(status='BLOCK' if any(d['severity']=='block' for d in findings) else 'PASS',findings=findings,
                 grids=out,patch=patch,bindings=bindings,views=597)
        for f,d in [(DEST/'coverage.json',rows)]+[(DEST/f'{s}_views.json',states[s]['views']) for s in keys]:
            if write:report(f,d)
            assert read(f)==d
            bindings[f.name]=sha(f)
        f=HERE/'mask_quality.json'
        if write:report(f,doc)
        assert read(f)==doc
        print('RECEIPT',doc['status'],sha(f))
        if doc['status']=='BLOCK':raise SystemExit(2)
if __name__=='__main__':
    assert sys.argv[1:] in (['--preview'],['--write'],['--verify'])
    run('--preview' in sys.argv,'--write' in sys.argv)
