#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Independent candidate-mask sensitivity tests. No training, GPU or writes to source data.

taskset -c 0 ./rerank.py --plan
taskset -c 0 ./rerank.py --score U10
taskset -c 2 ./rerank.py --score F10
taskset -c 6 ./rerank.py --score Omni40
taskset -c 0 ./rerank.py --collect

The three --score processes may run in parallel after --plan. --collect also uses
the three existing eval_overlap.py result files for matched old geometry.
"""
from pathlib import Path
import sys,os,resource,hashlib,argparse,json,io,tempfile,time,shutil
if not __debug__:
    raise RuntimeError('Assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
SRC=Path(__file__).resolve()
HERE=SRC.parent
sys.path.insert(0,str(HERE))
OLD=HERE/'eval_overlap.py'
assert hashlib.sha256(OLD.read_bytes()).hexdigest()=='1a58dddc9c94e7ff791386fd5757c791e6b248f3b8771de4295d8232e4003868'
import eval_overlap as o
from eval_overlap import e,cv2,np,read,sha
assert Path(o.__file__)==OLD
OUT=HERE/'rerank'
M=e.W/HERE.name
D=M/'fusion'
MP=D/'manifest.json'
CP=o.OUT/'coverage.json'
PINS={MP:'f199aa990fe9519cb4309b93710ce9c84860d6ebdd7a20e50b1328378a9ef436',
      CP:'e06c74371391ce9a9574656162d57cea60ec5ef1a86b85611c803aaefdf21ea0'}
ARMS=('U10','F10','Omni40')
METHODS=('context','target_only','target_only_in_old_box')
PROTOCOL=[
    'Exploratory candidate sensitivity only. The original training and scoring records are unchanged.',
    'Eligibility: optical-valid 480x320 fusion identity equal to actor ID and >=128 low-grid pixels. Zero and 255 are never target. No second semantic filtering. Repeat twice per axis and intersect 960x640 physical validity.',
    'Frozen native RGB predictions and GT. Each candidate box is determined once from the candidate target using the original 12 px context and 96 px minimum. All models use identical xyxy.',
    'context: full box LPIPS Alex v0.1 with only native optical invalid pixels set to 128. This deliberately preserves the original RGB context even at 255 label locations.',
    'target_only: only candidate target pixels survive, all non-target pixels are set to 128 in both images. target_only_in_old_box holds old geometry fixed on the intersection. A missing old box or zero remaining support gives null.',
    'Common, added and lost are exact (raw, camera, actor) set operations. Each window is scored once, then averaged per actor and equally over represented actors. Never assign a missing actor a zero.',
    'Raw differences use first minus second. Negative favors the first model. U10 trained on 480 views, F10 and Omni40 on all 597.']
def guard():
    assert o.check_disk()>10_000_000_000
    stat={k:int(v) for k,v in (line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())}
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert stat['anon']<6_000_000_000 and peak<1_480_000_000,(stat['anon'],peak)
    return dict(anon=stat['anon'],file_cache=stat['file'],peak=peak)
def drop_after_read(p):
    # Hint only for read-only files consumed by this scoring worker.
    with p.open('rb') as f:
        try:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
def save(name,d):
    guard()
    assert OUT.resolve()==OUT
    OUT.mkdir(exist_ok=True)
    p=OUT/(name+'.json')
    assert p.parent==OUT and p.resolve()==p
    blob=(json.dumps(d,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    if p.exists():
        assert p.read_bytes()==blob,('Preserve earlier file',p)
    else:
        with tempfile.NamedTemporaryFile(dir=OUT) as t:
            t.write(blob);t.flush()
            os.fsync(t.fileno())
            os.link(t.name,p)
    assert p.read_bytes()==blob
    print('SAVED',p,len(blob),sha(p),flush=True)
def scene():
    assert all(sha(p)==h for p,h in PINS.items())
    d=read(MP)
    assert d['method']==sha(HERE/'fusion.py') and d['laser']==sha(M/'laser/index.json')
    assert d['boxes']==sha(M/'zbuffer/manifest.json') and d['status']=='CANDIDATE_ONLY' and d['views']==597
    assert set(d['files'])=={e.filename(k)[:-4]+'.npz' for k in e.ALL}
    s=e.scene()
    s['files']=d['files']
    s['actors_allowed']=np.isin(np.arange(256),[0,255,*s['actors']])
    return s
def candidate(k,s):
    p=D/(e.filename(k)[:-4]+'.npz')
    assert p.resolve()==p
    payload=p.read_bytes()
    assert e.digest(payload)==s['files'][p.name]
    with np.load(io.BytesIO(payload),allow_pickle=False) as f:
        fusion=f['fusion']
    assert fusion.dtype==np.uint8 and fusion.shape==(320,480)
    assert s['actors_allowed'][fusion].all()
    valid=s['valid'][k[1]]
    assert not np.any((fusion!=255)&(fusion!=0)&~valid[::2,::2])
    return fusion
def windows(k,fusion,s):
    i,c=k
    valid=s['valid'][c]
    for actor in s['actors']:
        m=(fusion==actor)&valid[::2,::2]
        n=int(m.sum())
        if not n:continue
        a=o.identity(actor)
        key=o.case(i,c,a)
        if n<128:
            yield key,n,None,None
            continue
        mask=m.repeat(2,axis=0).repeat(2,axis=1)&valid
        y,x=np.nonzero(mask)
        x0,x1=e.box(x,960)
        y0,y1=e.box(y,640)
        assert mask[y0:y1,x0:x1].sum()==mask.sum() and int(mask.sum())>=n
        yield key,n,[x0,y0,x1,y1],mask
def counts(rows):
    def number(group):
        S={k:sum(q['membership']==k for q in group) for k in ('common','added','lost')}
        S['old']=S['common']+S['lost']
        S['new']=S['common']+S['added']
        S['new_pixels_outside_old_box']=sum(r['pixels']-r['in_old_box'] for r in group if r['membership']=='common')
        S['common_no_new_target_in_old_box']=sum(r['membership']=='common' and not r['in_old_box'] for r in group)
        S['changed_box']=sum(r['membership']=='common' and r['xyxy']!=r['old_xyxy'] for r in group)
        return S
    return dict(all=number(rows),by_actor={a:number([r for r in rows if r['actor']==a]) for a in sorted({r['actor'] for r in rows})},
                by_camera={c:number([r for r in rows if r['camera']==c]) for c in e.CAMS})
def plan(s):
    base=read(CP)
    assert base['script']==sha(OLD) and base['window_sha']==o.SUPPORT
    old={o.key(r):r for r in base['rows']}
    assert len(old)==2258
    eligible={k for k,r in old.items() if r['pixels_480']>=128}
    rows=[]
    tiny=0
    for k in e.ALL:
        i,c=k
        fusion=candidate(k,s)
        obs={uid:(n,xy,mask) for uid,n,xy,mask in windows(k,fusion,s)}
        for actor in s['actors']:
            a=o.identity(actor)
            uid=o.case(i,c,a)
            n,xy,mask=obs.get(uid,(0,None,None))
            if 0<n<128:
                tiny+=1
            before=uid in eligible
            if xy is None and not before:
                continue
            prev=old.get(uid)
            count=int(mask.sum()) if mask is not None else None
            overlap=None
            old_box=prev['xyxy'] if before else None
            if before and xy:
                x,y,x1,y1=old_box
                overlap=int(mask[y:y1,x:x1].sum())
            role='added' if not before else ('lost' if not xy else 'common')
            rows.append(dict(raw=i,camera=c,actor=a,xyxy=xy,pixels_480=n,pixels=count,
                old_pixels_480=prev['pixels_480'] if prev else 0,old_xyxy=old_box,
                in_old_box=overlap,membership=role))
    assert len(rows)==len({o.key(r) for r in rows})
    tally=counts(rows)
    assert tally['all']['old']==len(eligible)==1935
    assert {o.key(r) for r in rows if r['membership']!='added'}==eligible
    assert sha(MP)==PINS[MP]
    return dict(status='CANDIDATE_ONLY',script=sha(SRC),old_code=sha(OLD),evaluator_sha=o.EVAL_SHA,
        fusion_manifest=PINS[MP],old_coverage=PINS[CP],protocol=PROTOCOL,counts=tally,
        tiny_candidate=tiny,rows=rows)
def prior_plan():
    record=read(OUT/'plan.json')
    assert record['status']=='CANDIDATE_ONLY' and record['script']==sha(SRC)
    assert record['old_code']==sha(OLD) and record['fusion_manifest']==PINS[MP] and record['old_coverage']==PINS[CP]
    assert record['counts']==counts(record['rows'])
    return record
def crop(xy):
    x,y,x1,y1=xy
    return np.s_[y:y1,x:x1]

def score(s,tag,rec):
    start=time.monotonic()
    arm=o.load(tag,s)
    photo,net=o.network()
    assert photo.vis.WEIGHTS==arm['weights']
    expected={o.key(r):r for r in rec['rows'] if r['membership']!='lost'}
    scores={}
    same=[]
    for idx,k in enumerate(e.ALL,1):
        i,c=k
        fusion=candidate(k,s)
        valid=s['valid'][c]
        pairs=[w for w in windows(k,fusion,s) if w[1]>=128]
        name=e.filename(k)
        pin=arm['files'][name]
        pred=e.image(arm['root']/name,pin['native'],pixels=pin['rgb'])
        drop_after_read(arm['root']/name)
        if pairs:
            gt=e.gt_at(s,k)
            drop_after_read(e.RGB/('holdout' if i%5==4 else 'train')/'physical'/(name[:-4]+'.u8'))
            for uid,n,xy,mask in pairs:
                row=expected[uid]
                assert uid not in scores and row['xyxy']==xy and row['pixels_480']==n and row['pixels']==int(mask.sum())
                def lp(box,keep):
                    roi=crop(box)
                    return float(photo.lp(net,[gt[roi],pred[roi]],keep[roi])[0])
                normal=lp(xy,valid)
                target=lp(xy,mask)
                fixed=None
                if row['membership']=='common':
                    old=row['old_xyxy']
                    assert int(mask[crop(old)].sum())==row['in_old_box']
                    if old==xy:
                        fixed=target
                        ref=arm['ref'][uid]['lpips']
                        assert abs(normal-ref)<2.e-5,(uid,normal,ref)
                        same.append(abs(normal-ref))
                    elif row['in_old_box']:
                        fixed=lp(old,mask)
                scores[uid]=[normal,target,fixed]
        if idx%60==0 or idx==len(e.ALL):
            print(tag,idx,len(scores),round(time.monotonic()-start,1),guard(),flush=True)
    o.check_arm(arm)
    assert scores.keys()==expected.keys() and len(scores)==rec['counts']['all']['new']
    assert not photo.torch.cuda.is_initialized() and sha(MP)==PINS[MP]
    return dict(status='CANDIDATE_ONLY',script=sha(SRC),model=tag,manifest_sha=PINS[MP],plan_sha=sha(OUT/'plan.json'),
        evidence=arm['evidence'],weights=arm['weights'],columns=METHODS,scores=scores,
        unchanged_boxes_replayed=len(same),max_context_difference=max(same,default=None),images_verified=597)
def average(vals):
    return dict(n=len(vals),context=o.mean([v[0] for v in vals]),target_only=o.mean([v[1] for v in vals]))
def value(rows,points):
    by={}
    for r in rows:
        v=points.get(o.key(r))
        if v is None:continue
        by.setdefault(r['actor'],[]).append(v)
    def eq(actors):
        return average([[v['context'],v['target_only']] for a,v in agg.items() if a in actors])
    agg={actor:average(ls) for actor,ls in by.items()}
    all_pts=[x for ls in by.values() for x in ls]
    return dict(n=len(all_pts),observation_mean=average(all_pts),equal_actors=eq(agg),
                without_five=eq(set(agg)-set(o.DROP)),by_actor=agg)
def difference(x,y):
    paired={k:(a[0]-y[k][0],a[1]-y[k][1]) for k,a in x.items() if k in y}
    assert len(paired)==len(x)==len(y)
    return paired
def analyze(rr,new,old,fixed):
    common={k:new[k] for k in old.keys()&new.keys()}
    oldc={k:old[k] for k in common}
    newc={k:new[k] for k in fixed}
    oldf={k:old[k] for k in fixed}
    return dict(candidate=value(rr,new),old=value(rr,old),
        common_candidate=value(rr,common),common_old=value(rr,oldc),
        added=value(rr,{k:new[k] for k in new.keys()-old.keys()}),
        lost=value(rr,{k:old[k] for k in old.keys()-new.keys()}),
        fixed_box_candidate=value(rr,fixed),fixed_box_old=value(rr,oldf),
        common_change=value(rr,difference(common,oldc)),mask_only_change=value(rr,difference(fixed,oldf)),
        rebox_change=value(rr,difference(newc,fixed)),
        by_camera={c:value([r for r in rr if r['camera']==c],new) for c in e.CAMS},
        historical_480=value([r for r in rr if r['raw']%5!=4],new),
        historical_117=value([r for r in rr if r['raw']%5==4],new))
def collect(s,rec):
    source={}
    triples={}
    results={}
    delta={}
    rows=rec['rows']
    for tag in ARMS:
        a=OUT/(tag+'.json')
        b=o.OUT/(tag+'.json')
        new=read(a)
        old=read(b)
        ref=o.load(tag,s)
        assert new['model']==old['arm']==tag and old['status']=='PASS' and new['status']=='CANDIDATE_ONLY'
        assert new['script']==sha(SRC) and old['script']==sha(OLD)
        assert new['evidence']==old['evidence']==ref['evidence']
        assert old['coverage_sha']==PINS[CP] and new['plan_sha']==sha(OUT/'plan.json')
        assert new['weights']==old['weights'] and list(new['columns'])==list(METHODS)
        assert list(old['columns'])==list(o.METRICS)
        source[tag]=dict(candidate_sha=sha(a),old_sha=sha(b),checkpoint=ref['evidence']['checkpoint'],
            training_views=ref['evidence']['training_views'],source_manifest=ref['evidence']['source_manifest'])
        x={k:v[:2] for k,v in new['scores'].items()}
        y={k:[v[0],v[2]] for k,v in old['scores'].items()}
        z={k:[y[k][0],v[2]] for k,v in new['scores'].items() if v[2] is not None}
        assert set(x)=={o.key(v) for v in rows if v['membership']!='lost'}
        assert set(y)=={o.key(v) for v in rows if v['membership']!='added'}
        assert set(z)=={o.key(v) for v in rows if v['membership']=='common' and v['in_old_box']}
        triples[tag]=(x,y,z)
        results[tag]=analyze(rows,x,y,z)
        assert results[tag]['candidate']['n']==rec['counts']['all']['new']
        assert abs(results[tag]['old']['equal_actors']['context']-ref['overall'])<1.e-12
    for a,b in (('F10','U10'),('U10','Omni40'),('F10','Omni40')):
        combined=[difference(x,y) for x,y in zip(triples[a],triples[b])]
        delta[a+'_minus_'+b]=analyze(rows,*combined)
    return dict(status='CANDIDATE_ONLY',script=sha(SRC),protocol=PROTOCOL,source=source,
        manifest=PINS[MP],plan=sha(OUT/'plan.json'),counts=rec['counts'],arm=results,delta=delta,
        exclusions=list(o.DROP),notes=[
        'common_change is candidate minus original on common samples. mask_only_change freezes the old box. rebox_change compares the same candidate mask under the two crops, including any target pixels outside the old box.',
        'The old-box context term is copied from the measured original because an identical crop leaves the context score unchanged. If no candidate target remains in the old crop it is excluded from both fixed-box summaries.'])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--plan',action='store_true')
    g.add_argument('--score',choices=ARMS)
    g.add_argument('--collect',action='store_true')
    a=p.parse_args()
    print('CPU',os.sched_getaffinity(0),'FREE',o.check_disk(),'MEMORY',guard(),flush=True)
    s=scene()
    if a.plan:
        d=plan(s)
        save('plan',d)
        print(d['counts'],flush=True)
        return
    rec=prior_plan()
    if a.score:
        target=OUT/(a.score+'.json')
        if target.exists():
            prev=read(target)
            assert prev['script']==sha(SRC) and prev['plan_sha']==sha(OUT/'plan.json')
            assert prev['evidence']==o.load(a.score,s)['evidence'] and len(prev['scores'])==rec['counts']['all']['new']
            print('ALREADY_PASS',target,sha(target))
            return
        d=score(s,a.score,rec)
        save(a.score,d)
        print('PASS',a.score,len(d['scores']),guard(),flush=True)
    else:
        summary=collect(s,rec)
        save('summary',summary)
        print('F10_MINUS_U10',summary['delta']['F10_minus_U10']['candidate']['equal_actors'],flush=True)
if __name__=='__main__':
    main()

