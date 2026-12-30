"""Scene 065 release manifest. Separate input acceptance, training permission and 10K review."""
from pathlib import Path
import os,sys,json,hashlib,functools
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
from motion_proj.hyporender import instance_quality as iq
from build_runtime import sha,read,save,ACT,CAMS,S,M,J,R,OLD,F,W
BASE=HERE.parent/'s1_mask_roster_20261230'
RECEIPT=J/'admission.json'
def insist(cond,why):
    if not cond:raise iq.QualityError(str(why))
def check(p,h):
    insist(sha(p)==h,p)
    return h
def sources():
    paths=[HERE/k for k in ('sequence.py','child597.py','make_workers.py','identity_gate.py','build_runtime.py','probe_data.py','check_steps.py','render_new.py','pixel_audit.py','seed_audit.json','mask_quality.json','mask_build.py','mask_quality.py','mask_fields.py')]
    paths+=[HERE/n for n in read(HERE/'seed_audit.json')['code']]
    paths.extend(OLD/k for k in ('all_rgb.py','verify_restore.py','test_data_all.py','render_hist597.py','data_all.py'))
    paths.extend([Path(iq.__file__),BASE/'projection_guard.py',J/'data_verified.json',M/'manifest.json',M/'fields/index.json',
        S/'native_selection.json',S/'native_capture_mask.npz',S/'geometry.json',J/'rgb/verified.json',F/'rgb/manifest.json'])
    for sub,names in [('s1_vehicle_b6_20261229',['staged','position_lr']),('s1_vehicle_timing_20261229/early',['early_rgb','lineage','prune_proxy']),('s1_d_hires_20261227',['dual','fixed','native_rgb'])]:
        paths.extend(HERE.parent/sub/(k+'.py') for k in names)
    for root in (R,J/'side_masks',J/'median'):
        paths.extend(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'coordination' not in p.parts)
    return {str(p):sha(p) for p in sorted(paths)}
@functools.lru_cache(maxsize=1)
def pins():
    if not __debug__:raise iq.QualityError('Optimized Python disabled')
    return dict(method='B6',train_times=199,training_views=597,heldout=0,first960=500,geometry=[480,320],
        seed=0,learning_rate_horizon=30000,review_at=10000,steps=25000,files=sources())
@functools.lru_cache(maxsize=1)
def decide():
    insist(__debug__,'Run without -O')
    cfg=read(R/'config_C.json')
    insist(cfg['dynamic_actor_ids']==ACT and not cfg['eval'] and cfg['seed']==0 and cfg['position_lr_max_steps']==30000,'Wrong run')
    check(R/'views.json',cfg['front3_views_sha256'])
    roster=read(R/'evidence/actor_roster.json')
    vs=read(R/'views.json')
    issues=iq.check_views(vs,range(199),CAMS,{i:roster[str(i)] for i in ACT})
    m=read(M/'manifest.json');a=read(HERE/'mask_quality.json');b=read(HERE/'seed_audit.json');p=read(J/'data_verified.json')
    h=check(M/'manifest.json',a['bindings']['mask'])
    insist(a['status']=='PASS' and b['status']=='VERIFIED_199' and p['status']=='PASS_CPU_DATA','Incomplete audits')
    insist(p['masks']==b['mask_manifest_sha256']==h and a['views']==p['views']['unique']==len(m['rows'])==597,'Stale mask audit')
    insist(p['seed']['seed_times']==199 and p['seed']['dynamic']==672078 and p['seed']['max_model_error']<=1.e-6,'Seed reconstruction')
    insist(a['patch']['pixels']==a['patch']['retained']==22453 and a['patch']['frames']==29,'Lost front annotation')
    insist(m['actors']==ACT and a['bindings']['policy']==iq.digest(iq.DEFAULTS),'Wrong actor list or policy')
    check(HERE/'mask_quality.py',a['bindings']['script']);check(HERE/'mask_build.py',m['source'])
    check(M/'fields/index.json',m['fields'])
    check(HERE/'probe_data.py',p['script']);check(S/'geometry.json',b['geometry'])
    check(R/'config_C.json',p['config']);check(R/'views.json',p['inputs']);check(S/'native_selection.json',p['selection'])
    for k,v in b['code'].items():check(HERE/k,v)
    for k,v in b['files'].items():
        if k.startswith(('inputs/','cache/')):check(R/k,v)
        elif k.startswith('native_'):check(S/k,v)
    checks={(r['raw'],r['camera']):r for r in m['rows']}
    for r in vs:
        item=checks[r['raw'],r['camera']]
        insist(item['sha256']==r['input_sha256']['quality'],'Unverified label source')
        for name,digest in r['input_sha256'].items():check(Path(r[name]),digest)
    for grid in ('train','physical'):
        g=a['grids'][grid]
        docs=[]
        for k in (grid+'_views.json',grid+'_core_views.json'):
            check(M/k,a['bindings'][k]); docs.append(read(M/k))
        insist(len(docs[0])==597 and len(g['visible'])==16,'Missing return coverage')
        issues.extend(dict(x,grid=grid) for x in iq.observation_findings(g['visible'],*docs))
        t=g['anchors']['grouped']['total']
        insist(t['support']==4750435 and t['wrong']<=345 and t['correct']>=4677247,'Camera anchor regression')
    issues+=b['findings']
    insist(all(i['code']=='SPARSE_ACTOR' and i.get('actor')=='a18' and i['severity']=='review' for i in issues),
        'Unexpected audit finding: '+str(issues))
    issues.append(iq.issue('REVIEWED_A18','info','Five independent returns at 198 only. Retain without synthetic duplicates and track separately.'))
    bindings=dict(inputs=iq.digest(pins()['files']),projection=iq.digest([m['fields'],m['source']]),labels=sha(HERE/'mask_quality.json'),
        scoring=iq.digest([r['input_sha256']['instance'] for r in vs]),policy=iq.digest(iq.DEFAULTS),initialization=sha(HERE/'seed_audit.json'),
        code=sha(Path(__file__)))
    return iq.decide('waymo-validation-065-identity-199',bindings,issues)
def ready(stage):
    val=iq.require(decide(),read(RECEIPT),stage)
    insist(not (J/'PAUSE_AFTER_STAGE').exists() and not (J.parent/'s1_vehicle_timing_20261229/hold').exists(),'Pause active')
    return val
def enforce(until,phase,out,parent):
    ready('before-update')
    insist(pins()==read(J/'bound.json'),'Frozen input mismatch')
    insist(not (J/'STOP_AT_10000.json').exists() and 0<until<=10000,'10K CPU review required')
    insist(out.resolve()==out and out.parent.parent==J,'Outside run')
    if phase=='formal':
        gate=read(out.parent/'gate.json')
        pilot=Path(gate['pilot'])
        check(pilot/'pass.json',gate['gate'])
        evidence=read(pilot/'pass.json')
        hw=evidence['hardware']
        insist(hw==gate['hardware'] and hw['pins']==sha(J/'bound.json') and hw['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'Unverified smoke')
        insist(evidence['verification']['cuda_seconds']>=600 and evidence['verification']['replay_updates']==11 and read(pilot/'preview.json')['views']==18,'Incomplete GPU check')
        insist((until==2000 and not parent) or (until in (5000,10000) and parent and Path(parent).parent.parent==out.parent),'Unexpected formal step')
    else:insist(phase in ('smoke','replay') and until<=2001,'Invalid smoke')
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--write']) and os.environ['CUDA_VISIBLE_DEVICES']==''
    gate=decide()
    if '--write' in sys.argv:save(RECEIPT,gate)
    print('INPUTS',ready('CPU'),gate['status'])
