"""Supplementary CPU checks proposed after the first full-timeline mask run.
Screening limits are incident-response settings, not pre-registered metrics.
Call require_background before staging an initialization or admitting a continuation.
"""
import sys,os,math,copy,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import J,F,HERE,read,sha,save,CAMS
from identity_gate import iq
MIN_GLOBAL=.90
MIN_LOCAL=.70
MIN_ANCHORS=100
MAX_DB_DROP=.30
MAX_NEW_GRAY_PP=.50
def screen(totals,regions,render=None):
    def counts(v):
        x,y=v['previous'],v['current']
        if type(x)!=int or type(y)!=int or x<0 or y<0:raise iq.QualityError('Invalid support')
        return x,y
    errors=[]
    x,y=counts(totals)
    if not x or not y or y<x*MIN_GLOBAL:errors.append('front_depth')
    if not regions:raise iq.QualityError('Missing reference regions')
    for key,record in regions.items():
        x,y=counts(record)
        if x>=MIN_ANCHORS and y<x*MIN_LOCAL:errors.append('depth/'+key)
    if render is not None:
        for k in ('all',*CAMS):
            s=render[k]
            if type(s['n'])!=int or s['n']<=0:raise iq.QualityError('Empty valid background')
            a,b=s['F10'],s['I10']
            if not all(math.isfinite(t[z]) for t in (a,b) for z in ('psnr','gray_pct')):raise iq.QualityError('Nonfinite measures')
            if not all(0<=t['gray_pct']<=100 for t in (a,b)):raise iq.QualityError('Gray fraction')
            if a['psnr']-b['psnr']>MAX_DB_DROP:errors.append('psnr/'+k)
            if b['gray_pct']-a['gray_pct']>MAX_NEW_GRAY_PP:errors.append('gray/'+k)
    return errors
def require_background(totals,regions,render=None,stage='initialization'):
    if stage not in ('initialization','continuation') or (stage=='continuation' and render is None):
        raise iq.QualityError('Missing evaluation')
    failed=screen(totals,regions,render)
    if failed:raise iq.QualityError('Coverage regression '+str(failed))
def evidence():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert not any(Path('/dev').glob('nvidia[0-9]*'))
    cov=read(HERE/'static_coverage.json')
    b=read(HERE/'background_review.json')
    r=read(J/'recovery/proposal.json')
    assert b['status']=='PASS' and cov['views']==b['views']==597
    assert b['panels']==cov['bindings']['panels']==sha(J/'score/panels/manifest.json')
    assert r['mask_manifest']==b['mask_manifest']==cov['bindings']['mask']==sha(J/'masks/manifest.json')
    assert r['script']==sha(HERE/'static_recovery.py') and cov['bindings']['script']==sha(HERE/'static_coverage.py')
    assert b['source']==sha(HERE/'background_review.py')
    assert b['render_manifests']==dict(F10=sha(F/'F10/manifest.json'),I10=sha(J/'F10/manifest.json'))
    assert r['training_permitted'] is False
    assert set(r['per_frame'])=={f'{t:03}.npy' for t in range(199)}
    for name,row in r['per_frame'].items():
        assert row['sha']==sha(J/'recovery/beams'/name)
        assert row['current']+row['recovered']==row['proposed'] and row['recovered']<=row['rgb_only']
    for k,c in r['totals'].items():assert sum(v[k] for v in r['per_frame'].values())==c
    render={'all':b['summary']['outside'],**{k:b['by_camera'][k]['outside'] for k in CAMS}}
    candidate=lambda v:dict(previous=v['previous'],current=v['proposed'])
    current=screen(r['totals'],r['panels'],render)
    proposed=screen(candidate(r['totals']),{k:candidate(v) for k,v in r['panels'].items()})
    return dict(status='BLOCK' if current else 'BACKGROUND_CHECK_PASS',issues=current,
        after_incident_limits=dict(minimum_global=MIN_GLOBAL,minimum_local=MIN_LOCAL,minimum_reference=MIN_ANCHORS,
            maximum_psnr_drop_db=MAX_DB_DROP,maximum_gray_increase_pp=MAX_NEW_GRAY_PP),
        candidate_issues=proposed,candidate_status='CPU_ONLY',candidate_render=None,depth=r['totals'],regions=r['panels'],
        renders=render,restored=b['summary']['unknown_train_restored'],
        raw_depth={k:v['positive_depth_static_ok'] for k,v in cov['coverage']['CAM_FRONT'].items() if k!='changes'},
        script=sha(Path(__file__)),proposal=sha(J/'recovery/proposal.json'),background=sha(HERE/'background_review.json'),
        coverage=sha(HERE/'static_coverage.json'),checkpoint=read(J/'STOP_AT_10000.json')['checkpoint'])
def test():
    good=dict(previous=1000,current=910)
    local=dict(a=good)
    frame=dict(n=100,F10=dict(psnr=28,gray_pct=.1),I10=dict(psnr=27.9,gray_pct=.15))
    r={k:copy.deepcopy(frame) for k in ('all',*CAMS)}
    require_background(good,local)
    require_background(good,local,r,'continuation')
    changed=copy.deepcopy(r);changed[CAMS[0]]['I10']['gray_pct']=.8
    drop=copy.deepcopy(r);drop['all']['I10']['psnr']=27.5
    bad=copy.deepcopy(r);bad[CAMS[2]]['F10']['psnr']=float('nan')
    no=dict(previous=1000,current=0)
    for args in [(no,local),(good,dict(a=no)),(good,{}),(good,local,changed),(good,local,drop),
                 (good,local,bad),(good,local,None,'continuation')]:
        try:require_background(*args)
        except iq.QualityError:pass
        else:raise AssertionError('Failed to reject invalid coverage')
    print('2 accepted, 7 blocked')
if __name__=='__main__':
    test()
    if sys.argv[1:]==['--self-test']:raise SystemExit(0)
    receipt=evidence()
    print(receipt['status'],receipt['issues'],receipt['candidate_status'],receipt['candidate_issues'])
    if sys.argv[1:]==['--write']:
        path=HERE/'background_gate.json'
        raw=json.dumps(receipt,allow_nan=False,sort_keys=True,indent=1)+'\n'
        if not path.exists():
            with path.open('x') as f:f.write(raw)
    assert read(HERE/'background_gate.json')==receipt
    raise SystemExit(2 if receipt['issues'] else 0)
