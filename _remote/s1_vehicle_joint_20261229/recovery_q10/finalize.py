"""Reconcile the independently recovered scores without asserting original success or substituting for the missing hardware and archive receipts."""
import hashlib, json, os, sys, math
from pathlib import Path
from audit import A, B, J, Y, H, read, save, sha, witness
witness()
audit=read(Y/'independent_q10.json')
assert audit['source_sha256']==sha(A/'audit.py')
assert audit['status']=='PASS_INDEPENDENT_CPU_AUDIT'
assert audit['matched_b0_draws']==10000 and audit['new_optimizer_updates']==0
cap=read(H/'manifest.json')
ck=cap['checkpoint']
assert sha(H/'manifest.json')==audit['manifest_sha256'] and ck==audit['formal_checkpoint']
results={}
def score(name,output):
    receipt=read(Y/(name+'.json'))
    path=A/output
    assert receipt['source']==str(B/(name+'.py')) and receipt['original_sha256']==sha(B/(name+'.py'))
    assert receipt['wrapper_sha256']==sha(A/'score.py') and receipt['output']==output and receipt['output_sha256']==sha(path)
    assert receipt['device']=='cpu' and receipt['optimizer_updates']==0 and receipt['manifest_sha256']==audit['manifest_sha256']
    results[output]=sha(path)
    return read(path)
geo=score('stage_geometry','stage_geometry_Q10.json')
road=score('rescue_road','rescue_road_Q10.json')
quality=score('eval_lr','quality_lr_Q10.json')
whole=score('whole','whole_Q10.json')
overlap=score('overlap','overlap_Q10.json')
ln=['L10','Q10']
control='7e80f5a3cd871f4cf956935dd12a9ff15823a92913a45d2d53798558f70bbd98'
for r in [geo,road,whole]:
    assert r['status']=='PASS' and r['order']==ln and r['checkpoints']==[control,ck]
    assert r['inputs']==['22cd8d6f7244fd9a626e53669a40bd6b94acb561396abc02030e290575991e3a',audit['manifest_sha256']]
assert quality['order'][:2]==overlap['order']==ln and quality['checkpoints']['Q10']==ck
assert quality['inputs']['Q10']==audit['manifest_sha256'] and quality['inputs']['L10']==geo['inputs'][0]
assert len(quality['rows'])==377 and quality['summary']['actor_mean']['n']==15 and len(overlap['rows'])==26
assert len(geo['rows'])==54 and whole['views']==117 and whole['resolution']==[960,640]
assert [r['key'] for r in read(B/'quality_lr.json')['rows']]==[r['key'] for r in quality['rows']]
for rec in quality['examples']+overlap['examples']:
    p=Y/'figures'/rec['file']
    assert p.is_file() and p.stat().st_size==rec['bytes'] and sha(p)==rec['sha']
g=geo['groups']['all']
rd=geo['road']['deleted']
assert g['eligible']==48 and g['rays']==6359 and g['good']==[4596,4385] and g['solo_good']==[5265,5196]
assert rd['n']==33607 and rd['good']==[18707,21766]
assert math.isclose(whole['summary']['all']['psnr']['mean'][1],cap['physical_psnr'],abs_tol=1e-6)
screen=read(B/'screen_Q10.json')
tail=read(B/'tail_actor_Q10.json')
for r in (screen,tail):assert r['checkpoint']==ck and r['updates']==0
assert screen['source']==sha(B/'screen10.py') and screen['windows']==[4101,4200] and screen['order']==[480,960]
assert tail['source']==sha(B/'tail_actor.py') and tail['status']=='PASS' and len(tail['rows'])==6 and tail['training_only']
assert tail['manifest']==audit['manifest_sha256'] and tail['step']==10000 and screen['boot']==tail['boot']
summary=dict(order=ln,full={k:t['mean'] for k,t in whole['summary']['all'].items() if isinstance(t,dict) and 'mean' in t},
             actor_lpips=quality['summary']['actor_mean']['crop_lpips']['means'][:2],
             registration_success=g['success'],registration_le2=g['le2'],registration_count=g['eligible'],depth=g['good'],solo_depth=g['solo_good'],rays=g['rays'],
             deleted_road=rd['good'],deleted_count=rd['n'],deleted_coverage=rd['covered'])
result=dict(status='PASS_INDEPENDENT_Q10_EVALUATION',step=10000,trial='B1+B2',comparison='B0',
            original_exit=1,original_hardware_check='FAILED_GPU_OCCUPIED',original_controller_receipt=False,archive_claimed=False,
            source=sha(A/'finalize.py'),audit_sha256=sha(Y/'independent_q10.json'),checkpoint=ck,manifest=audit['manifest_sha256'],matched_draws=10000,
            views=117,actors=15,vehicle_crops=377,overlap_rows=26,tail_rows=6,screen_sha256=sha(B/'screen_Q10.json'),tail_sha256=sha(B/'tail_actor_Q10.json'),
            recovery_screen_seconds=screen['elapsed'],new_optimizer_updates=0,results_sha256=results,summary=summary)
assert witness()==audit['original_files']
save(Y/'evaluation_q10.json',result)
save(A/'evaluation_q10.json',result)
print('PASS',sha(Y/'evaluation_q10.json'),json.dumps(summary))

