"""Scene 065 preflight. Construction of an isolated staging directory remains CPU-only.
A preflight receipt never grants permission to override PAUSE_AFTER_STAGE.
"""
from pathlib import Path
import json,hashlib,sys,os,argparse
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]
sys.path.insert(0,str(BASE))
from motion_proj.hyporender import instance_quality as iq
CODE=ROOT.parent/'s1_vehicle_full_20261230'
W=Path('/root/autodl-tmp/_wsjob')
F=W/CODE.name
R=F/'runtime'
M=W/ROOT.name
OUT=ROOT/'preflight.json'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(4<<20),b''):h.update(data)
    return h.hexdigest()
def insist(ok,msg):
    if not ok:raise iq.QualityError(msg)
def checked(p,h):
    insist(p.is_file() and sha(p)==h,'Missing or stale input: '+str(p))
    return h
def sources():
    # Recompute current production bindings. A candidate mask alone is not a release.
    cfg=read(R/'config_C.json');vp=Path(cfg['front3_views'])
    checked(vp,cfg['front3_views_sha256'])
    roster=read(R/'evidence/actor_roster.json');vs=read(vp)
    ids=cfg['dynamic_actor_ids'];frozen=read(F/'data_initial.json')
    insist(len(set(ids))==len(ids)==16 and len(vs)==597,'Incomplete actor or camera table')
    issues=iq.check_views(vs,list(range(199)),['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'],{i:roster[str(i)] for i in ids})
    d=dict(views=sha(vp),config=sha(R/'config_C.json'),protocol=sha(R/'protocol.json'))
    for k,v in frozen['inputs'].items():d[k]=checked(R/k,v['sha256'])
    masks=dict(frozen['front'])
    for r in read(F/'data_fixed.json')['rows']:masks.update(r['output_sha256'])
    insist(len(masks)==3*199,'Missing native training data')
    for k,v in masks.items():d[k]=checked(R/k,v)
    for row in vs:
        for key in ('instance','semantic','valid','depth','image'):
            p=Path(row[key])
            d[str(p)]=checked(p,row['input_sha256'][key])
    return iq.digest(d),issues
def decision():
    if not __debug__:raise iq.QualityError('Run without -O')
    masks,issues=sources()
    h=read(ROOT/'projection.json');t=read(ROOT/'train_labels.json')
    checked(ROOT/'projection_guard.py',h['source'])
    checked(ROOT/'train_labels.py',t['script'])
    checked(Path(read(R/'config_C.json')['front3_views']),t['source']['views_sha256'][-1])
    insist(h['status']=='PASS' and t['full']['views']==597,'Incomplete projection or loader audit')
    init=read(ROOT/'initialization.json')
    checked(ROOT/'initialization_audit.py',init['script_sha256'])
    insist(init['runtime']==str(R) and init['status'] in ('PASS_WITH_REVIEW','PASS','BLOCK')
           and init['training_updates']==0,'Wrong initialization audit')
    if init['status']=='BLOCK':
        issues.append(iq.issue('INIT_FAILED','block','Initialization audit failed.'))
    src=init['source']
    for field,file in (('capture_receipt','capture_box_initialization.json'),('run_receipt','loaded_protocol.json')):
        checked(F/'fit1/R'/file,src[field])
    checked(W/'s1_h35_20261227/coord/scene/sources.json',src['source_poses_and_ply_sha256'])
    insist(read(Path(read(R/'config_C.json')['capture_box_receipt']))['seed_rows_sha256']==src['seed_rows_sha256'],'Seed order changed')
    laser=read(M/'laser/index.json')
    checked(M/'laser/index.json',src['laser_index'])
    scans=hashlib.sha256();front=hashlib.sha256()
    for i in range(199):
        scans.update((R/f'inputs/velodyne/0065{i:03}.bin').read_bytes())
        for sub in ('mask/mask_0/Annotations','dynamic_masks/dynamic_mask_0'):
            front.update(bytes.fromhex(sha(R/f'inputs/{sub}/0065{i:03}.png')))
        insist(not (R/f'inputs/dynamic_masks/shadow_mask_0/0065{i:03}.png').exists(),'Unexpected native shadow mask')
    insist(scans.hexdigest()==src['scans_sha256']==laser['scans'] and front.hexdigest()==t['source']['front_sha256'][-1]
           and laser['views']==t['source']['views_sha256'][-1],'Cross-audit binding mismatch')
    for index in (h['inputs'],laser['inputs']):
        for file,pin in index.items():checked(Path(file),pin)
    insist(h['views']==597 and h['training_updates']==0 and h['totals']['legacy_reproduction_error_px']==0
        and h['parameters']['actor_ids']==read(R/'config_C.json')['dynamic_actor_ids'],'Projection coverage mismatch')
    issues.extend(h['findings'])
    issues.extend(init['findings'])
    primary=M/'observed';q=M/'quality'
    evidence=read(primary/'confusion.json')
    checked(ROOT/'confusion.py',evidence['method'])
    checked(M/'laser/index.json',evidence['lidar'])
    checked(ROOT/'laser.py',read(M/'laser/index.json')['source'])
    actual=evidence['summary']['train']
    labels=read(primary/'train_views.json')
    checked(primary/'train_views.json',actual['views_sha'])
    cores=read(q/'train_core_views.json')
    checked(ROOT/'validate.py',read(q/'return_scores.json')['method'])
    insist(set(actual['all'])=={'a'+str(a-1) for a in h['parameters']['actor_ids']} and len(labels)==597,'Wrong camera or actor coverage')
    ref=read(q/'return_scores.json')
    checked(M/'fusion/manifest.json',ref['inputs'])
    checked(ROOT/'train_labels.py',ref['independent'])
    insist(set(labels)=={f'{i:03}_{c}' for i in range(199) for c in range(3)} and set(labels)==set(cores),'Incomplete observation keys')
    for view,agg in ((labels,actual['all']),(cores,ref['summary']['train_core']['all'])):
        insist(set(agg)==set(actual['all']),'Unexpected track IDs')
        for tag,m in agg.items():
            for field in ('n','hit','fp'):
                insist(sum(row.get(tag,{}).get(field,0) for row in view.values())==m[field],'Per-view audit disagrees with totals')
    issues.extend(iq.observation_findings(actual['all'],labels,cores))
    overlap=read(ROOT/'overlap/coverage.json')
    checked(ROOT/'eval_overlap.py',overlap['script'])
    for file,pin in overlap['input_pins'].items():checked(Path(file),pin)
    insist(overlap['status']=='PASS','Missing score audit')
    audit=overlap['main']['all']
    insist(audit['n']==1935,'Unbound scoring support')
    if audit['other_larger']:
        issues.append(iq.issue('CROP_CONTEXT','review','Publish context and masked-target scores separately.',count=audit['other_larger']))
    if sum(v['different_id'] for v in t['by_camera'].values()):
        issues.append(iq.issue('TWO_LABEL_PATHS','review','Do not infer training IDs from a physical evaluation mask.'))
    if not any(item['code']=='LEGACY_PROJECTED_ID_ORDER' for item in h['findings']) and h['history']['old_allowed'] is False:
        issues.append(iq.issue('PROJECTION_NOT_APPROVED','block','Asset lineage uses a disallowed projection path.'))
    bindings=dict(inputs=masks,policy=iq.digest(iq.DEFAULTS),projection=sha(ROOT/'projection.json'),
        initialization=sha(ROOT/'initialization.json'),scoring=sha(ROOT/'overlap/coverage.json'),
        labels=iq.digest([sha(p) for p in (ROOT/'train_labels.json',primary/'confusion.json',q/'train_core_views.json',q/'return_scores.json')]),
        code=iq.digest([sha(p) for p in (Path(__file__),Path(iq.__file__),ROOT/'initialization_audit.py',ROOT/'projection_guard.py',
          CODE/'child597.py',CODE/'history_binding.py',CODE/'offline_queue.py',CODE/'test_data_all.py',CODE/'data_all.py',CODE/'sequence.py',CODE/'full_eval.py')]))
    return iq.decide('waymo-validation-065',bindings,issues)
def ready(stage):
    try:
        if not OUT.is_file():raise iq.QualityError('Quality receipt is absent.')
        # A stored failure can be rejected immediately. A pass requires a full recheck.
        prior=read(OUT)
        if prior.get('status')!='PASS':iq.require(prior,prior,stage)
        result=iq.require(decision(),prior,stage)
        insist(not (F/'PAUSE_AFTER_STAGE').exists(),'Operator pause is active')
        return result
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise iq.QualityError(f'{stage} missing or invalid quality inputs: {exc}') from exc
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    d=decision()
    if a.write:
        buf=json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
        if OUT.exists():insist(read(OUT)==d,'Use a new audit revision for changed inputs.')
        else:
            with OUT.open('x') as f:f.write(buf)
    else:insist(read(OUT)==d,'Gate replay mismatch')
    print(d['status'],iq.digest(d),[(r['code'],r.get('actor'),r.get('intervals')) for r in d['findings']])
    return 2 if d['status']=='BLOCK' else 0
if __name__=='__main__':sys.exit(main())
