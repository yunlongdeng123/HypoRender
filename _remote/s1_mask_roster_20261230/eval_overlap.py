#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Quantify crop context and LPIPS sensitivity on the frozen scene-065 grid.

./eval_overlap.py --check
./eval_overlap.py --write U10 F10 Omni40
./eval_overlap.py --write U10 F10 Omni40 F25

Each arm is computed once. A later call reuses successful immutable records.
No checkpoint load, training, GPU call or old-file update is needed.
"""
from pathlib import Path
import sys,os,fcntl,json,hashlib,tempfile,shutil,argparse,time
from collections import Counter
if not __debug__:
    raise RuntimeError('Assertions required')
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
SRC=Path(__file__).resolve()
HERE=SRC.parent
FULL=HERE.parent/'s1_vehicle_full_20261230'
BB=FULL/'evaluation'
OUT=HERE/'overlap'
EVAL_SHA='f5a9cf2fc0ac5051edfa0747f3befe72fa954fe1efc2e3de67ea949ff02d66bf'
SUPPORT='9ae9ac8684edffaad4f96b49b1838ffaa81572c03cd950ae0ead4a4507db84dc'
assert hashlib.sha256((FULL/'full_eval.py').read_bytes()).hexdigest()==EVAL_SHA
sys.path.insert(0,str(FULL))
import full_eval as e
from full_eval import np,cv2,read,sha
assert Path(e.__file__)==FULL/'full_eval.py'
ALIASES=HERE.parent/'scene065_edit_20261213/candidates.json'
ROSTER=e.COORD/'D/runtime/evidence/actor_roster.json'
assert sha(ALIASES)=='e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80'
assert sha(ROSTER)=='f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db'
assert {f'a{int(k)-1}':v for k,v in read(ROSTER).items()}==read(ALIASES)['aliases']
PINS={'U10':'cdeae2acd1669e0a7b7e02f782c03bec1c4e4194f0f179b2a711ab1721aff896',
      'F10':'89012aab53cbf4dbb9f8356613349224b9c7c0acb5fdc84b22cd1d529a410665',
      'Omni40':'7213874cc43c930b84c6bbda852c00c545d61d8143cb4ab6fa6c758211fdd78c'}
ALL=tuple(PINS)+('F25',)
DROP=('a25','a12','a20','a23','a3')
METRICS=('context','hide_neighbors','target_only')
PARTS=('target','other','unassigned_vehicle','background','invalid')
AUX=('other_roster','other_instance_any_semantic')
PROTOCOL=[
    'Native RGB, frozen full_eval.py windows and per-pixel target proxy. All 2258 windows measured. LPIPS sensitivity uses 1935 primary windows at >=128 proxy pixels on the 480x320 grid.',
    'Target is optical-valid projected identity AND semantic classes 13..18, repeated twice per axis and intersected with physical validity. Other is a different valid registered identity on the same semantic support, including tracks beyond the 16 trained actors.',
    'Unassigned vehicle means vehicle semantics without an identity in the 29-track registry. Background means the remaining valid non-vehicle semantic pixels. Invalid covers native optical padding. These five classes partition each entire crop.',
    'The two extra counts other_roster (16 training actors) and other_instance_any_semantic (all other projected labels before semantic filtering) are overlapping diagnostics. They are not added to the five disjoint counts.',
    'context uses original LPIPS Alex v0.1. hide_neighbors sets only other-identity vehicle pixels to 128 in both images. target_only sets every non-target pixel to 128 in both images. Native invalid pixels are always 128. Fixed boxes, no zoom or replacement.',
    'Each arm uses identical masks. Lower LPIPS is better. Deltas use first minus second. Each actor is averaged over eligible crops, then actors are averaged equally. Observation-pooled and camera-specific results are separate.',
    'The five exclusions a25, a12, a20, a23, a3 are a post-hoc sensitivity check. The identity proxy itself may contain projecting boxes from overlapping objects. A masked score is not an instance ground truth or a linear error decomposition.',
    'U10 fitted 480 views. F10, F25 and Omni40 fitted all 597. Historical 117 is excluded from training only for U10.']
def check_disk():
    free=[shutil.disk_usage(p).free for p in (Path('/'),HERE,e.WORK)]
    assert min(free)>10_000_000_000
    return min(free)
def write(name,d):
    check_disk()
    assert OUT.resolve()==OUT
    OUT.mkdir(exist_ok=True)
    p=OUT/(name+'.json')
    assert p.parent==OUT and p.resolve()==p
    data=(json.dumps(d,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    if p.exists():
        assert p.read_bytes()==data,('preserve prior result',p)
    else:
        with tempfile.NamedTemporaryFile(dir=OUT) as fp:
            fp.write(data);fp.flush()
            os.fsync(fp.fileno())
            os.link(fp.name,p)
    assert p.read_bytes()==data
    print('SAVED',p,len(data),sha(p),flush=True)
def case(raw,c,a):
    return f'{a}_{raw:03}_{e.CAM[c]}'
def key(r):
    return case(r['raw'],r['camera'],r['actor'])
def identity(id):
    return 'a'+str(int(id)-1)
def load(tag,s):
    fp=BB/(tag+'_597.json')
    source=sha(fp)
    if tag in PINS:
        assert source==PINS[tag]
    rec=read(fp)
    assert rec['support_sha']==SUPPORT and rec['script']==EVAL_SHA
    assert rec['status']=='PASS' and rec['available']==597 and rec['missing']==0
    assert rec['protocol']==e.PROTO and rec['inputs']=={str(p):v for p,v in e.PINS.items()}
    assert rec['label']==tag+'_597' and rec['roster']==list(map(identity,s['actors']))
    proof=rec['evidence']
    root=e.WORK/tag
    mp=root/'manifest.json'
    assert Path(proof['root'])==root and root.resolve()==root and proof['source_manifest']==sha(mp)
    m=read(mp)
    assert m['status']=='PASS' and m['physical'] and not m['legacy_front']
    assert not m.get('corrected') and not m.get('calibrated') and m['optimizer_updates']==0
    assert m['resolution']==[960,640] and m['views']==597
    assert m['training_views']==proof['training_views']==(480 if tag=='U10' else 597)
    assert m['step']==proof['step']==int(tag[4:] if tag.startswith('Omni') else tag[1:])*1000
    assert m['checkpoint']==proof['checkpoint'] and m['views_sha']==proof['views_sha']
    e.validate_rows(m,e.ALL,s)
    ref={key(v):v for v in rec['vehicles']}
    assert len(ref)==len(rec['vehicles'])==2258
    return dict(tag=tag,root=root,files=m['files'],ref=ref,weights=rec['weights'],
                overall=rec['summary']['all_597']['vehicle']['equal_actors']['lpips'],
                evidence=dict(proof,score_sha=source,score_path=str(fp)))
def masks(row,valid):
    lab=cv2.imread(row['instance'],-1)
    sem=np.load(row['semantic'],allow_pickle=False)
    low=cv2.imread(row['valid'],0)>0
    assert lab.shape==sem.shape==low.shape==(320,480) and np.array_equal(low,valid[::2,::2])
    assert lab.dtype==np.uint8 and np.all((lab<=29)|(lab==255))
    return lab,(sem>=13)&(sem<=18)&low

def split(lab,vehicle,valid,xy,actor):
    x,y,x1,y1=xy
    low=np.ix_(np.arange(y,y1)//2,np.arange(x,x1)//2)
    ids=lab[low]
    opt=valid[y:y1,x:x1]
    veh=vehicle[low]&opt
    tgt=int(actor[1:])+1
    label_other=(ids!=tgt)&(ids>0)&(ids<255)&opt
    target=veh&(ids==tgt)
    other=veh&label_other
    unknown=veh&~target&~other
    rest=opt&~veh
    invalid=~opt
    return ids,opt,target,other,unknown,rest,invalid,label_other

def scan(s,arm):
    seen={}
    rows=[]
    roster=set(map(identity,s['actors']))
    for i,c in e.ALL:
        valid=s['valid'][c];row=s['rows'][i,c]
        lab,vehicle=masks(row,valid)
        for actor,n,xy,m in e.samples(row,valid,s['actors']):
            uid=case(i,c,actor)
            ref=arm['ref'][uid]
            ids,opt,target,other,unknown,bg,inv,bbox=split(lab,vehicle,valid,xy,actor)
            assert np.array_equal(m,target) and ref['xyxy']==xy and ref['pixels_480']==n
            assert ref['pixels']==int(target.sum())
            hist=np.bincount(ids[other],minlength=30)
            adj={identity(v):int(hist[v]) for v in np.flatnonzero(hist)}
            counts=[int(z.sum()) for z in [target,other,unknown,bg,inv]]
            assert sum(counts)==m.size and sum(adj.values())==counts[1] and actor not in adj
            r=dict(raw=i,camera=c,actor=actor,xyxy=xy,pixels_480=n,area=m.size,
                 other_ids=adj,other_roster=sum(v for k,v in adj.items() if k in roster),
                 other_instance_any_semantic=int(bbox.sum()),**dict(zip(PARTS,counts)))
            seen[uid]=[n,xy,int(m.sum())]
            rows.append(r)
    assert len(seen)==len(rows)==2258 and sum(r['pixels_480']>=128 for r in rows)==1935
    assert e.text_digest(seen)==SUPPORT
    return rows

def mean(vals):
    return float(np.mean(vals,dtype='d')) if len(vals) else None
def geometry(rows):
    if not rows:
        return dict(n=0)
    area=sum(v['area'] for v in rows)
    counts={k:sum(v[k] for v in rows) for k in PARTS+AUX}
    assert sum(counts[k] for k in PARTS)==area
    adj=Counter()
    freq=Counter()
    for v in rows:
        adj.update(v['other_ids'])
        freq.update(v['other_ids'].keys())
    t=np.array([v['target']/v['area'] for v in rows])
    return dict(n=len(rows),area=area,pixels=counts,
        fraction={k:mean([v[k]/v['area'] for v in rows]) for k in PARTS+AUX},
        pooled_fraction={k:v/area for k,v in counts.items()},
        target_p10_p50_p90=np.percentile(t,[10,50,90]).tolist(),target_under_10pct=int((t<.10).sum()),
        target_under_25pct=int((t<.25).sum()),with_other=sum(v['other']>0 for v in rows),
        other_larger=sum(v['other']>v['target'] for v in rows),
        single_other_larger=sum(max(v['other_ids'].values(),default=0)>v['target'] for v in rows),
        neighbors={k:dict(pixels=v,windows=freq[k]) for k,v in adj.most_common()})

def by_geom(rows):
    return dict(all=geometry(rows),by_camera={c:geometry([r for r in rows if r['camera']==c]) for c in e.CAMS},
        by_actor={a:geometry([r for r in rows if r['actor']==a]) for a in sorted({r['actor'] for r in rows})})
def geom_record(rows):
    main=[r for r in rows if r['pixels_480']>=128]
    tiny=[r for r in rows if r['pixels_480']<128]
    return dict(status='PASS',script=sha(SRC),frozen_evaluator=EVAL_SHA,window_sha=SUPPORT,
        input_pins={**{str(p):h for p,h in e.PINS.items()},str(ALIASES):sha(ALIASES),str(ROSTER):sha(ROSTER)},
        protocol=PROTOCOL,all=geometry(rows),main=by_geom(main),tiny=by_geom(tiny),
        main_by_camera={c:by_geom([r for r in main if r['camera']==c])['by_actor'] for c in e.CAMS},
        rows=rows)
def validate_arm(rows,arm):
    assert len(rows)==len(arm['ref'])
    for r in rows:
        v=arm['ref'][key(r)]
        assert v['xyxy']==r['xyxy'] and v['pixels_480']==r['pixels_480'] and v['pixels']==r['target']
def check_arm(arm):
    p=arm['evidence']
    assert sha(arm['root']/'manifest.json')==p['source_manifest'] and sha(p['score_path'])==p['score_sha']

def network():
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo
    assert Path(photo.__file__)==e.H/'init_eval/photo.py'
    assert photo.torch.get_num_threads()==photo.torch.get_num_interop_threads()==cv2.getNumThreads()==1
    assert not photo.torch.cuda.is_initialized()
    return photo,photo.vis.network()
def score(photo,net,arm,s,rows,coverage):
    t0=time.monotonic()
    assert photo.vis.WEIGHTS==arm['weights']
    dest={}
    byview={}
    for r in rows:
        if r['pixels_480']>=128:
            byview.setdefault((r['raw'],r['camera']),[]).append(r)
    peak=0.
    skip=0
    for count,k in enumerate(e.ALL,1):
        i,c=k
        file=e.filename(k)
        cert=arm['files'][file]
        rgb=e.image(arm['root']/file,cert['native'],pixels=cert.get('rgb'))
        if k in byview:
            gt=e.gt_at(s,k)
            valid=s['valid'][c]
            lab,vehicle=masks(s['rows'][k],valid)
            for r in byview[k]:
                uid=key(r)
                item=arm['ref'][uid]
                x,y,x1,y1=r['xyxy']
                ids,opt,target,other,*_=split(lab,vehicle,valid,r['xyxy'],r['actor'])
                assert target.sum()==item['pixels'] and other.sum()==r['other'] and not (other&target).any()
                ims=[gt[y:y1,x:x1],rgb[y:y1,x:x1]]
                def lp(m):
                    return float(photo.lp(net,ims,m)[0])
                raw=lp(opt)
                error=abs(raw-item['lpips'])
                assert error<2.e-5,(arm['tag'],uid,raw,item['lpips'])
                peak=max(peak,error)
                if r['other']:
                    masked=lp(opt&~other)
                else:
                    masked=item['lpips']
                    skip+=1
                alone=lp(target)
                assert uid not in dest
                dest[uid]=[item['lpips'],masked,alone]
        if count%60==0 or count==len(e.ALL):
            print('EVAL',arm['tag'],count,len(dest),round(time.monotonic()-t0,1),check_disk(),flush=True)
    check_arm(arm)
    assert len(dest)==1935 and not photo.torch.cuda.is_initialized() and skip==502
    return dict(status='PASS',script=sha(SRC),arm=arm['tag'],evidence=arm['evidence'],
                coverage_sha=coverage,window_sha=SUPPORT,weights=arm['weights'],protocol=PROTOCOL,
                images_verified=597,original_replays=len(dest),max_abs_replay_error=peak,
                hide_neighbors_noop=skip,columns=METRICS,scores=dest)
def avg3(items):
    if not items:
        return dict(n=0)
    return dict(n=len(items),**dict(zip(METRICS,map(float,np.mean(items,axis=0,dtype='d')))))
def summary(rows,scores):
    if not rows:
        return dict(n=0)
    by={}
    for r in rows:
        by.setdefault(r['actor'],[]).append(scores[key(r)])
    actor={a:avg3(values) for a,values in by.items()}
    groups={}
    for group,fn in [('equal_actors',lambda a:True),('without_five',lambda a:a not in DROP),
                     ('five_only',lambda a:a in DROP),('four_excluding_a3',lambda a:a in DROP and a!='a3')]:
        groups[group]=avg3([[u[k] for k in METRICS] for a,u in actor.items() if fn(a)])
    return dict(n=len(rows),observation_mean=avg3([scores[key(r)] for r in rows]),
                by_actor=actor,**groups)
def metrics(rows,scores):
    use=[r for r in rows if r['pixels_480']>=128]
    assert len(use)==len(scores)==1935
    main=summary(use,scores)
    assert main['equal_actors']['n']==15 and main['without_five']['n']==10
    out=dict(all=main,
        by_camera={c:summary([r for r in use if r['camera']==c],scores) for c in e.CAMS},
        historical_480=summary([r for r in use if r['raw']%5!=4],scores),
        historical_117=summary([r for r in use if r['raw']%5==4],scores),
        no_other=summary([r for r in use if not r['other']],scores),
        other_larger=summary([r for r in use if r['other']>r['target']],scores),
        target_under_10pct=summary([r for r in use if r['target']<.1*r['area']],scores))
    return out
def compare(rows,arms,data,coverage):
    results={}
    for tag,d in data.items():
        assert d['status']=='PASS' and d['script']==sha(SRC) and d['coverage_sha']==coverage
        assert d['arm']==tag and d['evidence']==arms[tag]['evidence'] and list(d['columns'])==list(METRICS)
        vals=d['scores']
        assert all(arms[tag]['ref'][k]['lpips']==v[0] for k,v in vals.items())
        results[tag]=metrics(rows,vals)
        assert abs(results[tag]['all']['equal_actors']['context']-arms[tag]['overall'])<1.e-12
    deltas={}
    pairs=[('F10','U10'),('F25','F10'),('F25','U10'),('F10','Omni40'),('F25','Omni40'),('U10','Omni40')]
    for a,b in pairs:
        if a not in data or b not in data:
            continue
        x,y=data[a]['scores'],data[b]['scores']
        assert x.keys()==y.keys()
        delta={k:[p-q for p,q in zip(x[k],y[k])] for k in x}
        values=metrics(rows,delta)
        all_actors=values['all']['by_actor']
        values['direction_reversed']={m:[actor for actor,z in all_actors.items() if z['context']*z[m]<0]
            for m in METRICS[1:]}
        values['better_actors']={m:sum(v[m]<0 for v in all_actors.values()) for m in METRICS}
        values['largest_neighbor_shifts']=[dict(key=k,delta_context=delta[k][0],delta_hide_neighbors=delta[k][1])
            for k in sorted(delta,key=lambda k:abs(delta[k][0]-delta[k][1]),reverse=True)[:12]]
        deltas[a+'_minus_'+b]=values
    return dict(status='PASS',script=sha(SRC),frozen_evaluator=EVAL_SHA,window_sha=SUPPORT,coverage_sha=coverage,
        protocol=PROTOCOL,columns=METRICS,excluded=DROP,main=1935,tiny=323,models=results,delta=deltas,
        sources={tag:dict(score_sha=arms[tag]['evidence']['score_sha'],scores=sha(OUT/(tag+'.json')),
            training_views=arms[tag]['evidence']['training_views'],checkpoint=arms[tag]['evidence']['checkpoint']) for tag in data})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--check',action='store_true')
    flags.add_argument('--write',action='store_true')
    parser.add_argument('tag',nargs='*',metavar='MODEL')
    opt=parser.parse_args()
    if not opt.tag:
        opt.tag=list(PINS)
    if len(set(opt.tag))!=len(opt.tag) or not set(opt.tag)<=set(ALL):
        parser.error('Use each of U10 F10 Omni40 F25 at most once')
    tags=[t for t in ALL if t in opt.tag]
    print('FREE',check_disk(),'MODELS',tags,flush=True)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1 and os.nice(0)==19
    s=e.scene()
    arms={t:load(t,s) for t in tags}
    rows=scan(s,arms[tags[0]])
    desc=geom_record(rows)
    print('COVERAGE_PASS',len(rows),desc['main']['all']['fraction'],flush=True)
    for t,a in arms.items():
        validate_arm(rows,a)
        baseline=summary([r for r in rows if r['pixels_480']>=128],
             {k:3*[v['lpips']] for k,v in a['ref'].items()})
        assert abs(baseline['equal_actors']['context']-a['overall'])<1.e-12
        print('ORIGINAL',t,baseline['equal_actors']['context'],baseline['without_five']['context'],flush=True)
    if opt.check:
        return
    write('coverage',desc)
    coverage=sha(OUT/'coverage.json')
    data={}
    photo=net=None
    for tag,arm in arms.items():
        p=OUT/(tag+'.json')
        if not p.exists():
            with (e.WORK/'cpu-scoring.lock').open('rb') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if photo is None:
                    photo,net=network()
                obj=score(photo,net,arm,s,rows,coverage)
                write(tag,obj)
        d=read(p)
        assert d['script']==sha(SRC) and d['evidence']==arm['evidence'] and d['coverage_sha']==coverage
        assert d['arm']==tag and d['window_sha']==SUPPORT and d['max_abs_replay_error']<2.e-5
        data[tag]=d
        if len(data)>=2:
            block=compare(rows,arms,data,coverage)
            write('summary_'+'_'.join(data),block)
            for name,g in block['delta'].items():
                print('DELTA',name,g['all']['equal_actors'],g['all']['without_five'],flush=True)
    print('PASS',tags,'free',check_disk(),flush=True)
if __name__=='__main__':
    main()

