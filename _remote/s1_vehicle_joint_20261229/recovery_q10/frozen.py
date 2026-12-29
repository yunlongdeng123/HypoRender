"""Attest outputs of the completed frozen screen probe. CPU-only SHA-256 and typed metadata checks."""
from audit import *
assert witness()
assert (J/'recover1.screen.exit').read_text().strip()=='0'
screen=read(B/'screen_Q10.json');tail=read(B/'tail_actor_Q10.json')
audit=read(Y/'independent_q10.json')
assert screen['updates']==tail['updates']==0 and tail['step']==10000 and screen['checkpoint']==tail['checkpoint']==audit['formal_checkpoint']
assert tail['tag']=='Q10' and tail['status']=='PASS' and tail['training_only'] is True and tail['manifest']==audit['manifest_sha256']
assert screen['boot']==tail['boot']=='39338d12-d421-4369-a850-73db6fbc1ad5'
assert screen['source']==sha(B/'screen10.py')=='65921f7c05b8c9b635636e6b8792b97150948f7053ca5a9e2a3eb315fed1590f'
assert tail['source']==sha(B/'tail_actor.py')=='6dd3b6c11da551fffa6d3532debddf84bf10f79f1a875654eab9790bba7e3baf'
assert screen['order']==[480,960] and screen['windows']==[4101,4200] and len(screen['examples'])==26
H35=W/'s1_h35_20261227'
Z=H35/'coord/D/runtime';C=B.parent/'s1_h35_20261227/scale_z/views/capture.py'
base=B.parent/'s1_d_hires_20261227'
assert screen['inputs']=={p.name:sha(p) for p in [B/'screen.py',base/'dual.py',base/'native_rgb.py',Z/'base_code/pair_losses.py',C]}
assert tail['inputs']=={p.name:sha(p) for p in [B.parent/'scene065_edit_20261213/candidates.json',Z/'code/rendering.py',Z/'base_code/pair_render.py',C]}
trace=H35/'coord/trials/z1/job/formal_SH/steps.jsonl'
assert sha(trace)==screen['draws_sha']
draws=[json.loads(u) for u in trace.read_text().splitlines()[2100:2200]]
assert [r['step'] for r in draws]==list(range(4101,4201))
assert len({r['camera_name'] for r in draws})==3
assert tail['actor']=='a18' and tail['raw']==[197,198] and tail['views']==len(tail['rows'])==6
assert {(r['raw'],r['camera']) for r in tail['rows']}=={(i,'CAM_FRONT'+s) for i in (197,198) for s in ('','_LEFT','_RIGHT')}
assert all(r['train'] for r in tail['rows'])
if tail['gaussians']==0:
    assert not tail['actor_gaussians_present'] and all(n==0 for n in tail['totals'].values())
def verify(entries,folder):
    for e in entries:
        p=Path(e['file'] if 'file' in e else e['path'])
        assert p.parent==folder and not p.is_symlink() and p.stat().st_size==e['bytes'] and sha(p)==e.get('sha',e.get('sha256')),p
    return len(entries)
prefix=J/'screen/recover1/Q10'
assert verify(list(screen['examples'].values()),prefix)==26
check_crops=verify(tail['crops'],prefix)
road=read(A/'rescue_road_Q10.json')
assert verify(road['figures'],Y/'figures')==2
report=dict(status='PASS_FROZEN_Q10_PROBE_CHECK',source=sha(__file__),checkpoint=audit['formal_checkpoint'],screen_sha256=sha(B/'screen_Q10.json'),
     tail_sha256=sha(B/'tail_actor_Q10.json'),boot=screen['boot'],prior_boot=read(F/'stage.json')['hardware']['boot'],screen_exit=0,
     probe_seconds=screen['elapsed'],peak_mib=screen['peak_mib'],optimizer_updates=0,paired_draws=len(draws),screen_examples=26,tail_crops=check_crops,
     training_only=True,actor=tail['actor'],gaussians=tail['gaussians'],views=tail['views'],totals=tail['totals'],road_panels=2)
save(Y/'frozen_q10.json',report)
print('PASS',sha(Y/'frozen_q10.json'))

