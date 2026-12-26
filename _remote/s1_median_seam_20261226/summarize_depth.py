"""Verify paired runs across the full calendar. Keep raw traces and states on the server."""
import json,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
R=A/'records';D=W/A.name/'road';J=D/'job'
B=W/'s1_road_fov_20261225/road/job'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(f,x):(R/f).write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def records(p,tag):
    result=[]
    with (p/tag/'steps.jsonl').open() as f:
        for line in f:
            x=json.loads(line)
            assert np.isfinite(x['loss'])
            result.append(x)
    return result
def scan():
    spec=read(D/'result.json')
    assert spec['run']==read(J/'complete.json')
    assert spec['archive']==read(D/'archived.json') and spec['release']==read(D/'release.json')
    run=spec['run'];ref=read(B/'complete.json')
    assert run['draws']==ref['draws'] and run['training_updates']==ref['training_updates']==5000
    assert run['sha256']!=ref['sha256']=='8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
    assert run['hardware']['build']==sha(D/'build.json')==read(R/'preflight.json')['seal']
    assert run['evaluation']['views']==117 and run['smoke']['evaluation']['views']==18 and run['smoke']['cuda']>=600
    assert all((D/p).stat().st_size==row['bytes'] for p,row in spec['archive']['files'].items())
    save('archive.json',spec['archive'])
    target_manifest=A.parent/'s1_directed_split_20261226/records/targets.json'
    targets=read(target_manifest)
    assert targets['train_only'] and sha(target_manifest)=='4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9'
    hits={v['raw']:v['n'] for v in targets['rows'].values()}
    idx=[];per={};pins={};all_steps=[]
    for tag in ('formal_R','formal_SH'):
        r=records(J,tag);b=records(B,tag)
        assert len(r)==len(b)
        for j,(x,y) in enumerate(zip(r,b)):
            for field in ('raw','camera_name','step','time_shift','observation_id'):assert x[field]==y[field]
            s=x['stats'];right=x['camera_name']=='CAM_FRONT_RIGHT'
            assert ('median_target' in s)==right and x['raw']%5!=4
            if right:
                assert s['median_target']==hits[x['raw']] and 0<=s['median_valid']<=s['median_target']
                assert math.isfinite(s['median_depth']) and s['median_depth']>=0
            idx.append(x['step'])
        all_steps+=r
        calc=lambda pred:sum(pred(x['stats']) for x in r)
        per[tag]=dict(n=len(r),peak_mib=max(x['memory_peak_mib'] for x in r),counts=dict(Counter(x['camera_name'] for x in r)),
            affected=calc(lambda s:s.get('median_depth',0)>0),target_pixels=calc(lambda s:s.get('median_target',0)),valid=calc(lambda s:s.get('median_valid',0)),
            median_loss_on_right=sum(x['stats'].get('median_depth',0.) for x in r)/sum('median_target' in x['stats'] for x in r))
        for base in (B,J):
            p=base/tag/'steps.jsonl';pins[str(p)]=sha(p)
    assert idx==list(range(1,5001)) and len(set(x['observation_id'] for x in all_steps))==480
    trial=read(R/'pair.json');four=read(R/'four.json');sup=read(R/'support_pair.json')
    assert trial['routes']==['real','road','median'] and trial['views']==117 and trial['times']==39
    assert four['checkpoints']==sup['checkpoints']==[ref['sha256'],run['sha256']]
    assert four['unchanged_left'] and len(sup['rows'])==13
    seam=read(R/'seam_depth.json')
    assert all(abs(seam['stats'][k]['abs_effect'][1]-v['abs_effect'][1])<1e-9 for k,v in read(A/'seam/summary.json')['stats'].items())
    out=dict(source=sha(Path(__file__)),result=sha(D/'result.json'),native_replay=sha(D.parent/'native/complete.json'),
         run=run,release=spec['release'],cpu_boot=spec['cpu_boot'],runtime_changes=spec['code'],archive=sha(D/'archived.json'),
         pins=pins,sampling='all step/raw/camera/time_shift/observation_id fields equal to the baseline',steps=per,
         semantics=dict(unchanged_left='each model individually produces identical left pixels before and after a3 deletion'),
         targets=targets['totals'],target_source=sha(target_manifest),analyses={k:sha(R/k) for k in ['pair.json','four.json','support_pair.json','seam_depth.json','intersection_depth.json']})
    save('depth.json',out)
    print(per)
    print('visual',[(k,r['mean']) for k,r in trial['visual']['all'].items()])
    for label in ['right','front','late','four']:
        print(label,[(k,co['n'],*[co[arm][name]['strong_ok'] for name in ('road','median')]) for k,arm in [('conflict','static'),('behind','delete')] for co in [sup['summary'][label][k]]])
    print('verified',run['sha256'],len(spec['archive']['files']))
if __name__=='__main__':scan()

