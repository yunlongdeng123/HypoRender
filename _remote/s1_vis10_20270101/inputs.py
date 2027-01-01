"""Use the exact same immutable geometry and repair-input benchmark for the 10K visibility arm."""
from pathlib import Path
import os,sys,json,hashlib
H=Path(__file__).resolve().parent
Y=H.parent/'s1_finish25_20270101'
sys.path.insert(0,str(Y))
import handoff as h, pair, results as summary
X=pair.N/'vis10'
def main(verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    pair.D=summary.D=X
    pair.H=H
    pair.ED=summary.ED=X/'edits'
    pair.OUT=summary.OUT=X/'handoff'
    h.cv2.setNumThreads(1)
    h.cv2.ocl.setUseOpenCL(False)
    packets=h.export(pair.ED,pair.OUT,verify)
    assert packets['views']==83 and packets['model']=='V10' and packets['step']==10000
    pair.main(False,verify)
    scores=pair.read(X/'score/summary.json')
    cohorts=pair.read(X/'score/cohorts.json')
    g=pair.read(H/'geometry.json');done=pair.read(X/'done.json')
    assert scores['provenance']['contract']['checkpoint']==packets['checkpoint']==done['checkpoint']
    assert pair.sha(X/'score/summary.json')==cohorts['summary_sha256']
    control=pair.read(Y/'results.json')
    for n in ('G10','Omni40'):
        assert summary.metric(scores,cohorts,n)==control['model'][n]
    matched=summary.detail(pair.read(summary.R/'score/summary.json'),scores)
    model=summary.metric(scores,cohorts,'V10')
    assert g['models']['V10']['checkpoint']==done['checkpoint'] and g['views']==83
    ev=pair.read(X/'audit.json')
    pilot=pair.read(X/'gate.json')['verification']
    stages=[pair.read(X/(k+'.json')) for k in ['R','5000','10000']]
    assert sum(r['visibility_steps'] for r in stages)==10000
    ref=pair.read(H.parent/'s1_geometry_20261231'/'review.json')['training']['formal']
    assert ev['updates']==ref['updates']==10000 and ev['sample_sha256']==ref['sample_sha256']
    assert ref['stages']['10000']['checkpoint_sha256']==pair.read(X/'recipe.json')['baseline']
    assert ref['stages']['10000']['checkpoint_sha256']==g['models']['G10']['checkpoint']
    assert pilot['stages']['replay']['identical_draws']==11 and pilot['cuda_seconds']>=600
    assert all(r['visibility_steps']==r['updates'] and r['phase']=='formal' for r in stages)
    assert all(t['recipe']==pair.sha(X/'recipe.json') for t in stages)
    assert pair.sha(X/'fit/R/capture_box_initialization.json')==pair.read(X/'recipe.json')['initialization']
    v=pair.read(X/'STOP_AT_10000.json')
    assert v['hold'] and v['step']==10000 and v['checkpoint']==done['checkpoint']
    for k in ['R','5000','10000']:assert not any((X/'fit'/k).glob('complete_01[1-9]*.pt'))
    selected=summary.samples(verify)
    manifest=pair.read(pair.ED/'manifest.json')
    assert all(r['ops']['delete']['owner']==0 for r in manifest['rows'])
    assert manifest['checkpoint']==done['checkpoint']==g['models']['V10']['checkpoint']
    edits=dict(views=len(manifest['rows']),actors=len(set(r['actor'] for r in manifest['rows'])),
        delete_max=max(r['ops']['delete']['owner'] for r in manifest['rows']),
        max_xyz_error=max(float(h.np.max(h.np.abs(h.np.subtract(r['ops'][op]['measured_m'],r['ops'][op]['offset_m']))))
            for r in manifest['rows'] for op in ('left','right')))
    res=dict(status='PASS',model=model,matched=matched,formal=ev,probe=pilot,stages=stages,hold=v,done=done,
        edits=edits,baseline_sample_sha256=ref['sample_sha256'],subgroups=cohorts['lpips'],
        cards=selected,inputs=pair.read(X/'recipe.json'),receipts={'summary':cohorts['summary_sha256'],
        'cohorts':pair.sha(X/'score/cohorts.json'),'geometry':pair.sha(H/'geometry.json'),'pair':pair.sha(H/'pair.json'),
        'prior':pair.sha(Y/'results.json'),'runtime':pair.sha(Path(__file__))},
        paired={n:scores['pairs']['V10_minus_'+n]['common14'] for n in ['G10','Omni40']})
    h.publish(H/'results.json',(json.dumps(res,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode(),verify)
    print('VERIFIED VIS10',pair.sha(H/'results.json'))
if __name__=='__main__':main(sys.argv[1:]==['--verify'])
