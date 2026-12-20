"""Local, lightweight consistency checks. No remote assets required."""
from pathlib import Path
from hashlib import sha256
import json

ROOT=Path(__file__).resolve().parent
def digest(name):
    return sha256((ROOT/name).read_bytes()).hexdigest()
def load(name):
    return json.loads((ROOT/name).read_bytes())
def main():
    audit=load('audit.json')
    pre=load('preflight.json')
    test=load('test_probe.json')
    assert pre['audit']==digest('audit.json') and test['preflight']==digest('preflight.json')
    assert test['code']==digest('test_probe.py')
    for script in ('gpu.sh','probe.py','audit_cases.py'):
        assert pre['files']['trackwhy/'+script]==digest(script)
    assert pre['weights']==audit['model']
    assert pre['new_model_calls']==audit['new_model_calls']==test['model_calls']==0
    assert sum(len(x) for x in test['arms'].values())==18 and not test['weights_loaded']
    assert pre['merged_occ_test']==20 and sum(pre['planned_forwards'].values())==208
    assert sum(len(arm) for arm in pre['inputs'].values())==208
    assert len(audit['cases'])==15
    assert sum(len(z['steps']) for z in audit['cases'].values())==audit['pixel_verified']==318
    for key,cs in audit['cases'].items():
        assert [r['raw'] for r in cs['steps']]==list(range(0,5*len(cs['steps']),5))
        assert [r['raw'] for r in cs['steps'] if 65<=r['raw']<=95 and r['match_id'] is not None]==audit['summary'][key]['matched']
    diff=audit['cases']['diff115/L1']['steps']
    assert [s['raw'] for s in diff[7:] if s['match_id'] is None]==[40,45,75,80,85,90,95]
    assert [s['raw'] for s in diff if s['bottom_margin_px']==0]==[85,90,95]
    assert all(s['status']=='no_box_5m' and not any(s['occ']['hit']) for s in diff[15:])
    assert diff[15]['bottom_margin_px']==31 and diff[15]['px']==[0,8075,0]
    assert diff[14]['occ']['hit'][0]==37 and diff[15]['occ']['peak'][0]==.003682
    assert audit['summary']['gate115/L1']['match_ignore_score']==list(range(65,100,5))
    assert all(0 not in q['motion_stay'] and 0 in q['motion_both'] for q in audit['frozen_gate'])
    for key in ['native115/L3','native115/L3_late']:
        assert audit['summary'][key]['match_radius3']==list(range(65,100,5))
    assert audit['log']['actual'][11]['center_cams']==['CAM_FRONT_RIGHT']
    print('Verified 15 episodes, 318 decisions, CPU checks only.')
if __name__=='__main__': main()
