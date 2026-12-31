"""Paired perceptual diagnostics on the original 2079-label support. No optimizer or rendering.
Run with CPU Python -IBu cohort_score.py [--verify], after cohort_groups.py.
"""
import sys,os,resource
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cohort_groups import *
KEYS='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
TAGS=('S10','G10','Omni40')
HARD='left_only'
PAIR='left_paired'
KNOWN=[1,10,11,12,17,19,23]
GAP='target_lpips'
FIELDS=[GAP,'context_lpips','core_lpips','target_psnr','target_ssim_y']
def join():
    rows=get(OUT/'keys.json',KEYS)
    assert rows==make()
    table={key(r):r for r in rows}
    models={}
    for tag in TAGS[:2]:
        objects,summary=load(tag)
        models[tag]={key(x['scores']):x['scores'] for x in objects}
    path=W/'s1_identity_20261230/score/Omni40.json'
    models['Omni40']={key(r):r for r in get(path,summary['provenance']['contract']['scores']['Omni40'])['objects']}
    attrs=['actor','raw','camera','pixels_480','pixels','core_480','region_hash','xyxy']
    assert all(len(d)==2517 for d in models.values())
    for row in rows:
        key1=key(row)
        for tag in TAGS:
            x=models[tag][key1]
            assert all(x[k]==models['G10'][key1][k] for k in attrs)
            row[tag]={k:x[k] for k in FIELDS}
            assert math.isfinite(x[GAP]) and x['pixels_480']==row['pixels_480']
        for field in FIELDS:
            assert len({row[t][field] is None for t in TAGS})==1
        row.update({k:x[k] for k in attrs})
    for t in TAGS:
        check=summary['models'][t]['common14']
        assert abs(mean(rows,t)-check['views_equal'][GAP])<1e-12
        assert abs(equal(rows,t)-check['actors_equal'][GAP])<1e-12
    return rows
def mean(rows,t='G10',field=GAP):
    return math.fsum(x[t][field] for x in rows)/len(rows)
def group(rows,fn):
    result=defaultdict(list)
    for r in rows:result[fn(r)].append(r)
    return result
def per_vehicle(rows):return group(rows,lambda r:r['actor'])
def equal(rows,t='G10',field=GAP):
    means=[mean(rr,t,field) for rr in per_vehicle(rows).values()]
    return math.fsum(means)/len(means)
def diff(r,t='G10',field=GAP):return r[t][field]-r['Omni40'][field]
def ratio(top,bottom):return top/bottom if abs(bottom)>1.e-12 else None
def measure(rows,field=GAP):
    rr=[r for r in rows if r['G10'][field] is not None]
    if not rr:return dict(n=0)
    measures={t:mean(rr,t,field) for t in TAGS}
    measures.update(n=len(rr),actors_equal={t:equal(rr,t,field) for t in TAGS})
    for t in TAGS[:2]:
        d=[diff(r,t,field) for r in rr]
        measures[t+'_gap']=dict(net=math.fsum(d),mean=math.fsum(d)/len(d),gross_positive=math.fsum(max(x,0) for x in d),
            count_positive=sum(x>0 for x in d),count_negative=sum(x<0 for x in d),
            actor_equal=equal(rr,t,field)-equal(rr,'Omni40',field))
    return measures
def describe(rows,full=False):
    if not rows:return dict(n=0)
    d=dict(n=len(rows),actors=len(per_vehicle(rows)),times=len(set(r['raw'] for r in rows)),
        area_median=float(np.median([r['pixels_480'] for r in rows])),
        target=measure(rows))
    if full:
        d.update(others={field:measure(rows,field) for field in FIELDS[1:]},
            by_actor={a:dict(n=len(rr),first=min(r['raw'] for r in rr),last=max(r['raw'] for r in rr),
                area_median=float(np.median([r['pixels_480'] for r in rr])),
                metric=measure(rr)) for a,rr in per_vehicle(rows).items()})
    return d
def share(rows,subject=None):
    if subject is None:subject=[r for r in rows if r['group']==HARD]
    d=dict(total=len(rows),hard=len(subject),raw_fraction=ratio(len(subject),len(rows)))
    if not rows:return d
    a=per_vehicle(rows)
    for t in TAGS[:2]:
        gross=math.fsum(max(0,diff(x,t)) for x in rows)
        part=math.fsum(diff(x,t) for x in subject)
        net=math.fsum(diff(x,t) for x in rows)
        weighted=math.fsum(diff(x,t)/len(a[x['actor']])/len(a) for x in subject)
        d[t]=dict(net=net,part=part,net_fraction=ratio(part,net),gross=gross,
              gross_fraction=ratio(math.fsum(max(0,diff(x,t)) for x in subject),gross),
              actor_equal_part=weighted,actor_equal_net=equal(rows,t)-equal(rows,'Omni40'),
              actor_equal_fraction=ratio(weighted,equal(rows,t)-equal(rows,'Omni40')))
    return d
def diff_mean(rows):return mean(rows)-mean(rows,'Omni40')
def area_bin(r):return int(math.log2(r['pixels_480']))
def match_hard(hard,control,actor=True,speed=False):
    # Coarsened exact stratification. Controls get the observed treated mass of
    # their cell. Never impute a control for an unsupported actor-area cell.
    define=lambda r:(area_bin(r),r['actor'] if actor else '',int(r['speed_mps']//2) if speed else 0)
    a=group(hard,define)
    b=group(control,define)
    overlap=sorted(set(a)&set(b))
    q=[r for i in overlap for r in a[i]]
    p=[r for i in overlap for r in b[i]]
    if not q:return dict(n=0)
    by_actor={}
    for car,rs in per_vehicle(q).items():
        mixed=math.fsum(diff_mean(b[define(r)]) for r in rs)/len(rs)
        by_actor[car]=dict(n=len(rs),hard=diff_mean(rs),matched=mixed,difference=diff_mean(rs)-mixed)
    comp=math.fsum(diff_mean(b[define(r)]) for r in q)/len(q)
    return dict(n=len(q),controls=len(p),cells=len(overlap),hard_gap=diff_mean(q),matched_gap=comp,
                difference=diff_mean(q)-comp,actor_subsets=by_actor)
def sensitivity(rows,pose,alias):
    sys.path.insert(0,str(HERE.parent/'s1_unified_20261223'))
    import clock_check as cc
    assert sha(Path(cc.__file__).read_bytes())=='1eeff49dfe2ce98908b2ab4dfc616e2d3f0286752aba1d2e9653b48ef252c644'
    PINS['tfrecord']=cc.SOURCES['065'][-1]
    speeds={}
    for i,f in cc.records(*cc.SOURCES['065']):
        for t in f.laser_labels:
            if t.id in alias and t.metadata.HasField('speed_x') and t.metadata.HasField('speed_y'):
                speeds[alias[t.id],i]=math.hypot(t.metadata.speed_x,t.metadata.speed_y)
    results={}
    for mode,kwargs in [('forward',{}),('forward3d',dict(dim=3)),('fixed',dict(fixed=True)),
            ('central',dict(l=-1,r=1)),('backward',dict(l=-1,r=0)),('metadata',None)]:
        for speed in ([3,4,5] if mode=='forward' else [4]):
            def v(r):
                key=r['actor'],r['raw']
                return speeds.get(key) if kwargs is None else velocity(pose,*key,**kwargs)
            batch=[(r,v(r)) for r in rows]
            sel=[r for r,a in batch if a is not None and a>=speed]
            sub=[r for r in sel if r['camera']==L and r['front_pixels']<128]
            digest=sha(json.dumps(sorted(map(key,sel))).encode())
            results[mode+'_'+str(speed)]=dict(share(sel,sub),missing=sum(a is None for _,a in batch),selection=digest)
    assert len({results[t+'_4']['selection'] for t in ['forward','forward3d','fixed']})==1
    return results
def main(verify=False):
    rows=join()
    pose,alias=positions()
    fast=[r for r in rows if r['fast']]
    hard=[r for r in fast if r['group']==HARD]
    paired=[r for r in fast if r['group']==PAIR]
    front=[r for r in fast if r['camera']==F]
    pi={(r['actor'],r['raw']) for r in paired}
    paired_f=[r for r in front if (r['actor'],r['raw']) in pi]
    assert {(r['actor'],r['raw']) for r in paired_f}==pi
    single_f=[r for r in front if r not in paired_f]
    tracks=set(per_vehicle(hard))
    by_speed=sensitivity(rows,pose,alias)
    subsets={'all':rows,'fast':fast,'left_only':hard,'left_paired':paired,'front':front,'fast_rest':[r for r in fast if r not in hard],
             'left_fast':hard+paired,'front_paired':paired_f,'front_only':single_f,
             'seven_in_fast':[r for r in fast if int(r['actor'][1:]) in KNOWN],
             'other_in_fast':[r for r in fast if int(r['actor'][1:]) not in KNOWN],
             'seven_all_speeds':[r for r in rows if int(r['actor'][1:]) in KNOWN],
             'left_paired_hard_ids':[r for r in paired if r['actor'] in tracks],
             'left_no_score':[r for r in hard if r['front_pixels']==0],
             'left_below_128':[r for r in hard if r['front_pixels']>0],
             'known_slow':[r for r in rows if r['speed_mps'] is not None and not r['fast']],
             'no_next':[r for r in rows if r['speed_mps'] is None]}
    camera={c:share([r for r in fast if r['camera']==c]) for c in [F,L]}
    exclude={a:share([r for r in fast if r['actor']!=a]) for a in sorted(per_vehicle(fast))}
    by_area={str(2**b):{k:describe([r for r in subsets[k] if area_bin(r)==b]) for k in [HARD,PAIR,'front']} for b in range(7,14)}
    counts=share(fast)
    assert (round(100*counts['raw_fraction'],1),round(100*counts['G10']['net_fraction'],1))==(13.5,65.7)
    assert counts['hard']==75 and counts['total']==555
    report=dict(method='paired score audit v1',sources=PINS,code={k:sha((HERE/k).read_bytes()) for k in ['cohort_groups.py','cohort_score.py']},
        definitions=[
            '14 shared vehicle identities. Score support requires >=128 accepted 480 pixels. Exact same actor, raw, camera, mask, crop and valid support across all checkpoints.',
            'Forward horizontal center speed between raw t and t+1 in original world coordinates, actual timestamps, >=4 m/s. Missing next label excluded from the moving denominator. No after-fit residuals. All scored tracks are Waymo vehicle labels.',
            'left_only refers to qualified left frames without a 128-pixel front score. front_pixels=0 denotes no saved front score or zero accepted pixels. No visibility or supervision claim follows. Paired denotes the same actor and raw, each camera independently qualifying.',
            'Signed gap is target LPIPS minus Omni40. Net fraction divides summed gaps by the signed moving total. Gross fraction uses positive parts at observation level. Actor-equal contribution divides each observation by its track count within the eligible subset and the number of represented tracks.',
            'Matched comparisons hold left camera fixed and match on powers-of-two area bins [lower,2*lower) at 480. Optional exact actor and 2 m/s bins. Reweight control cells by the supported hard sample counts. Missing cells excluded. Descriptive, with repeated observations.',
            'Seven track IDs are a historical grouping hypothesis, distinct from per-observation motion. Original selection source unavailable. Forward group reproduces the three supplied numbers, and equivalent definitions on this scene cannot identify a unique estimator.'],
        given_group_ids=KNOWN,share=counts,all_score_share=share(rows),fixed_camera=camera,
        leave_one_actor_out=exclude,variation=by_speed,
        subsets={k:describe(q,k in ('fast','left_only','left_paired','front')) for k,q in subsets.items()},
        matched_left=dict(area=match_hard(hard,paired,False),actor_area=match_hard(hard,paired),actor_area_speed=match_hard(hard,paired,True,True)),
        by_area=by_area,
        raw_rows=save('rows.json',rows,verify))
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<1_450_000
    save('summary.json',report,verify)
    print('main',counts,flush=True)
    for k,rr in subsets.items():print(k,len(rr),diff_mean(rr),flush=True)
    print('matched',report['matched_left'],flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    main('--verify' in sys.argv)
