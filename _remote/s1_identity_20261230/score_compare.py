#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Compare only matched renders and identical physical supports, CPU, no renderer."""
import sys,itertools,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_photo import *

def validate(r,test):
    tag=r['model']
    assert tag in MODELS and r['status']==('TEST' if test else 'PASS')
    assert r['script']==e.sha(SRC) and r['core_sha']==CORE_SHA and r['metrics_code']==SCORER
    assert r['mask_manifest']==MASKS and r['protocol']==PROTO and r['old_receipt']==PINS.get(tag)
    assert r['evidence']['training_views']==(480 if tag=='U10' else 597)
    path=(N/'F10' if tag=='I10' else e.WORK/tag)/'manifest.json'
    assert r['evidence']['source_manifest']==e.sha(path)
    keys=TEST if test else e.ALL
    assert r['views']==len(keys) and [(x['raw'],x['camera']) for x in r['images']]==keys
    seen=set()
    for row in r['objects']:
        i,c,a=row['raw'],row['camera'],row['actor']
        assert (i,c) in keys and (i,c,a) not in seen and a in r['actors']
        seen.add((i,c,a))
        assert 0<=row['core_480']<=row['pixels_480'] and row['pixels']>0
        assert row['core_480']==0 or row['core_480']>=8
        for k in MEASURES:
            if k.startswith('core_') and row['core_480']<8:assert row[k] is None
            elif not k.endswith('ssim_y'):assert math.isfinite(row[k])
    assert len(r['actors'])==len(set(r['actors']))==16 and 'a18' in r['actors']
    if not test:assert set(x[2] for x in seen)==set(r['actors'])
def minus(a,b,names):
    assert {k:v for k,v in a.items() if k not in names}=={k:v for k,v in b.items() if k not in names},'mismatched physical supports'
    d=a.copy()
    for k in names:
        assert (a[k] is None)==(b[k] is None)
        d[k]=None if a[k] is None else a[k]-b[k]
    return d
def paired(a,b):
    assert a['support']==b['support'] and a['actors']==b['actors'] and a['weights']==b['weights']
    assert len(a['objects'])==len(b['objects']) and len(a['images'])==len(b['images'])
    images=[minus(v,w,FIELDS) for v,w in zip(a['images'],b['images'])]
    objects=[minus(v,w,MEASURES) for v,w in zip(a['objects'],b['objects'])]
    return images,objects
def actor_averages(rows,actors,difference):
    by={tag:e.avg([r for r in rows if r['actor']==tag],MEASURES) for tag in actors}
    active=[v for v in by.values() if v['n']>0]
    out=dict(n=len(rows),observations=e.avg(rows,MEASURES),by_actor=by,equal_actors=e.avg(active,MEASURES),
             absent=[tag for tag,v in by.items() if not v['n']])
    if difference:
        wins={}
        for k in MEASURES:
            vals=[v[k]*(-1 if k.endswith('lpips') else 1) for v in active if v[k] is not None]
            wins[k]=dict(better=sum(v>0 for v in vals),worse=sum(v<0 for v in vals),equal=sum(v==0 for v in vals))
        out['actor_outcomes']=wins
    return out
def summarize(images,objects,actors,difference):
    main=[a for a in actors if a!='a18']
    score={}
    for group,keys in e.SPLITS.items():
        usable=set(keys)
        im=[r for r in images if (r['raw'],r['camera']) in usable]
        ob=[r for r in objects if (r['raw'],r['camera']) in usable]
        eligible=[r for r in ob if r['pixels_480']>=128 and r['actor'] in main]
        sparse=[r for r in ob if r['actor']=='a18']
        tiny=[r for r in ob if r['pixels_480']<128 and r['actor'] in main]
        score[group]=dict(whole=e.avg(im),main=actor_averages(eligible,main,difference),
             all_sizes=actor_averages([r for r in ob if r['actor'] in main],main,difference),
             small=e.avg(tiny,MEASURES),a18=dict(summary=e.avg(sparse,MEASURES),rows=sparse),
             cameras={c:dict(whole=e.avg([r for r in im if r['camera']==c]),
                    main=actor_averages([r for r in eligible if r['camera']==c],main,difference)['equal_actors'])
                    for c in e.CAMS})
    return score
def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--test',action='store_true');g.add_argument('--baselines',action='store_true')
    args=p.parse_args()
    assert e.sha(MASK/'manifest.json')==MASKS and e.sha(CORE_FILE)==CORE_SHA
    if args.test:
        rows=e.read(OUT/'test.json')['runs']
    else:
        tags=tuple(PINS) if args.baselines else MODELS
        rows=[e.read(OUT/(tag+'.json')) for tag in tags]
        assert tuple(r['model'] for r in rows)==tags
    assert len(set(r['model'] for r in rows))==len(rows)>=2
    assert len(set(r['evidence']['checkpoint'] for r in rows))==len(rows)
    for row in rows:validate(row,args.test)
    actors=rows[0]['actors']
    results={r['model']:summarize(r['images'],r['objects'],actors,False) for r in rows}
    order=sorted(rows,key=lambda r:('I10','F10','U10','Omni40').index(r['model']))
    comparison={}
    for a,b in itertools.combinations(order,2):
        images,objects=paired(a,b)
        label=a['model']+'_minus_'+b['model']
        comparison[label]=summarize(images,objects,actors,True)
    report=dict(status='TEST' if args.test else 'PASS',paired_delta='First model minus second model. Higher PSNR and SSIM-Y, lower LPIPS are improvements.',
        threshold='Main: 15 vehicles excluding sparse a18, at least 128 pixels on physical 480 grid. All sizes and a18 supplied separately.',
        protocol=PROTO,source=e.sha(__file__),scorer=e.sha(SRC),support=rows[0]['support'],masks=MASKS,
        evidence={r['model']:r['evidence'] for r in rows},models=results,paired=comparison)
    name='paired_test.json' if args.test else ('baselines.json' if args.baselines else 'paired.json')
    print(name,write(name,report),list(results),list(comparison),resources())
if __name__=='__main__':main()

