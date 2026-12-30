"""Lightweight reconstruction scorecard, provenance and per-actor supervision checks."""
import json,sys,hashlib,os,argparse,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import preflight as g
from preflight import ROOT,M,F,CODE,read,checked,sha,iq
sys.path.insert(0,str(CODE))
import review
def slim(score):
    return {k:score[k] for k in ('n','hit','fp','pairs','visible_views','empty_views','foreign','wrong')}
def build():
    assert __debug__ and min(shutil.disk_usage(d).free for d in ('/',M))>=10**10
    gate=g.decision()
    assert gate==read(g.OUT) and gate['status']=='BLOCK' and (F/'PAUSE_AFTER_STAGE').is_file()
    run=F/'fit1/25000'
    roll=run/'rolling/step_022000.pt'
    proof=read(roll.with_suffix('.pt.json'))
    assert proof['status']=='COMPLETE_STATE_SAVED' and proof['step']==22000 and proof['bytes']==roll.stat().st_size
    checked(roll,proof['sha256'])
    last=json.loads((run/'steps.jsonl').read_bytes().splitlines()[-1])['step']
    assert last==22199 and int((F/'q3/25000.exit').read_text())==-15
    full=review.record(['L10','K10','P10','Q10','U10','V10','U15','F10','Omni40'],F/'fit1')
    for v in full['models'].values():
        for split in v['split'].values():
            for key in ('actors','cameras'):split.pop(key)
        v.pop('actors',None)
    t=read(ROOT/'train_labels.json');init=read(ROOT/'initialization.json')
    proj=read(ROOT/'projection.json')
    x=read(M/'observed/confusion.json')['summary']
    qa=M/'quality';q=read(qa/'return_scores.json')['summary']
    s=read(qa/'sides.json')
    cams=proj['parameters']['cameras']
    a=read(ROOT/'overlap/summary_U10_F10_Omni40.json')
    b=read(ROOT/'rerank/summary.json');cov=read(ROOT/'overlap/coverage.json')
    checked(ROOT/'eval_overlap.py',a['script']);checked(ROOT/'rerank.py',b['script'])
    checked(ROOT/'overlap/coverage.json',a['coverage_sha'])
    assert a['status']=='PASS' and b['status']=='CANDIDATE_ONLY'
    tags=('U10','F10','Omni40')
    scores={}
    for tag in tags:
        v=full['models'][tag]
        assert a['sources'][tag]['checkpoint']==b['source'][tag]['checkpoint']==v['checkpoint']
        checked(ROOT/f'overlap/{tag}.json',b['source'][tag]['old_sha'])
        checked(ROOT/f'rerank/{tag}.json',b['source'][tag]['candidate_sha'])
        assert a['sources'][tag]['score_sha']==v['sha256']
        base=a['models'][tag]['all']
        assert abs(base['equal_actors']['context']-v['split']['all_597']['car']['lpips'])<1e-5
        scores[tag]=dict(original=base,**{key:b['arm'][tag][key] for key in
                              ('candidate','common_old','common_candidate','fixed_box_old','fixed_box_candidate')})
    table=dict(evaluation=x['eval'],training=x['train'],training_core=q['train_core'],aligned=q['aligned'],
        fusion=q['fusion'],sides=s['summary']['sides'],aligned_core=s['summary']['train_core_aligned'],
        sides_core=s['summary']['sides_core'])
    totals={name:{k:sum(m[k] for m in layer['all'].values()) for k in ('n','hit','fp')} for name,layer in table.items()}
    actors={}
    for tag,owner in t['actors'].items():
        z=[(u,f,item[3],item[4]) for i,c,u,f,g2,items in t['rows'] for item in items if item[0]==owner]
        seed=init['dynamic']['actors'][tag]
        entry=dict(seed={k:seed[k] for k in ('track','count','source_raws','source_unique','exclusive_other','outside_own_gt_5cm')},
            exposure=dict(old_draws=sum(u*(x>0) for u,f,x,y in z),all_draws=sum(f*(y>0) for u,f,x,y in z),
                old_pixels=sum(u*x for u,f,x,y in z),all_pixels=sum(f*y for u,f,x,y in z)),
            labels={name:slim(val['all'][tag]) for name,val in table.items()},
            cameras={cam:{name:{k:table[name][cam][tag][k] for k in ('n','hit','fp')} for name in
                ('evaluation','training','training_core','aligned','sides')} for cam in cams},
            crop={k:v for k,v in cov['main']['by_actor'].get(tag,{}).items() if k in
                ('n','fraction','with_other','other_larger','target_under_10pct')})
        actors[tag]=entry
    anchors={k:read(qa/(k+'_anchors.json'))['grouped']['total'] for k in ('eval','train','fusion')}
    anchors['sides']=s['anchors']['grouped']['total']
    assert totals['aligned_core']['fp']==2463 and totals['sides_core']['fp']==346
    assert len(actors)==16 and cov['main']['all']['n']==1935 and cov['main']['all']['with_other']==1433
    paths=[ROOT/v for v in ('initialization.json','projection.json','focus_camera.json','clusters.json','train_labels.json',
        'preflight.json','overlap/summary_U10_F10_Omni40.json','rerank/summary.json','postcheck.json','report.py','report.html')]
    paths+=[qa/'sides.json',qa/'return_scores.json',M/'observed/confusion.json',M/'review/masks.html',M/'examples.json']
    return dict(scene='065',gate=gate,defaults=iq.DEFAULTS,stop=dict(rolling=proof['step'],last_log=last,
        sha256=proof['sha256'],bytes=proof['bytes'],paused=True),original=full,totals=totals,anchors=anchors,
        actors=actors,cameras=cams,training_path=t['by_camera'],segmentation=t['camera_tracks']['camera_segmentation'],
        initial_source=init['source'],static=init['static'],seed_conflicts=init['side_seed_supervision'],
        projection=proj['totals'],crop=cov['main']['all'],scores=scores,counts=b['counts']['all'],
        side_changes=s['changes'],case_check=read(ROOT/'postcheck.json')['results'],
        focus=read(ROOT/'focus_camera.json')['a2']['shared_returns'],quality_policy='docs/v91/INSTANCE_QUALITY.md',
        source_sha256={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else '$M/'+str(p.relative_to(M)):sha(p) for p in paths})
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    cfg=ap.parse_args()
    d=build()
    raw=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=(ROOT/'report.html').read_text()
    assert template.count('@@DATA@@')==1
    for path,buf in ((ROOT/'results.json',raw),(M/'review/results.json',raw),(M/'review/index.html',template.replace('@@DATA@@',raw))):
        if cfg.write and not path.exists():
            with path.open('x') as f:f.write(buf)
        assert path.read_text()==buf,path
        print(path.name,len(buf.encode()),sha(path))
if __name__=='__main__':main()
