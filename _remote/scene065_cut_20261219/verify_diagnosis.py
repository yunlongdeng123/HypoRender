"""Cross-check the lightweight evidence including the local dashboard. No media or model imports."""
import json,hashlib
from pathlib import Path
L=Path(__file__).resolve().parent
O=L.parents[1]/'deliverables/research/scene065_cut_20261219'
def read(f):return json.loads((L/f).read_bytes())
def sha(f):return hashlib.sha256((L/f).read_bytes()).hexdigest()

def verify():
    s=(O/'grids.js').read_text(encoding='utf8')
    grids=json.loads(s.split('=',1)[1].strip().rstrip(';'))
    raw=read('occ/overlay.json')
    for key,at in [('diff115',75),('native115',65)]:
        assert len(raw[key])==20
        assert grids[key]=={i:r for i,r in raw[key].items() if int(i)>=60}
        for i,r in grids[key].items():
            if int(i)>=at:assert all(f['hit']==0 for f in r['frames'])
    d=grids['diff115']['95']
    assert d['frames'][0]['total']==40 and d['kept'][0]==15 and d['shift_m'][0]==.00301
    b=read('baseline_check.json')
    assert b['eligible_online']==0 and b['checked_decision_views']==b['counts']['future_context']==60
    assert b['counts']['camera_moved']==51
    mv=read('occ/fixed_inputs2.json')
    assert mv['matched_before']==mv['matched_after']==[60,65,70] and mv['committed_actions']==0
    assert len(mv['identical_history'])==12 and mv['near_max_m']<.00651
    assert read('recam/failed_grid17.json')['engineering_rejection']
    names=['pe121']
    if (L/'recam/glass121.json').exists():names.append('glass121')
    for name in names:
        u=read('recam/'+name+'.json')
        assert not u['engineering_rejection'] and u['live_actions']==0
        assert u['audit']==sha('mvcheck/'+name+'.json')
        r=read('occ/'+name+'_paired.json')
        assert r['frozen'] and r['applied_actions']==0 and u['audit']==r['audit']
        assert r['script']==sha('occ/guided_replay.py') and r['source']==b['rollout']
        assert len(u['runs'])==len(r['comparisons'])==(3 if name=='pe121' else 1)
        assert r['forwards']==sum(2*(row['history_reproduced']+1) for row in r['comparisons'])
        for job,eval_row in zip(u['runs'],r['comparisons']):
            a,c=job['control'],job['source']
            assert a['inputs'][0]['condition']==c['inputs'][0]['condition']
            assert a['inputs'][0]['source']!=c['inputs'][0]['source']
            for q in (a,c):
                assert q['grid']==121 and q['steps']==12 and len(q['inputs'])==1
                assert q['outputs'][0]['raw']==eval_row['raw'] and not q['outputs'][0]['uses_future']
                assert q['code']==sha('recam/guided.py')
                i=q['outputs'][0]['raw']
                pe=read('fullq/'+q['variant']+'.json')
                row=next(x for x in pe['outputs'] if x['raw']==i)
                assert row['steps']==8 and row['outside_changes']==0 and row['applied']
                assert row['source_sha256']==a['inputs'][0]['source'] and row['sha256']==c['inputs'][0]['source']
        print(name,r['forwards'],'verified')
if __name__=='__main__': verify()
