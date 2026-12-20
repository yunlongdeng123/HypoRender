"""Verify paired observations and trace a17 by location, including any reassigned IDs."""
import json
import hashlib
import math
from pathlib import Path

R = Path(__file__).resolve().parent
D = R.parent
J = D.parent
def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    index = read(D/'inputs.json')
    archived = read(J/'trackwhy/gpu_recam.json')
    clean = read(D/'uniad_gpu_clean.json')
    expected = list(range(0,100,5))
    assert index['rollout']==archived['source']==sha(J/index['case']/'rollout.json')
    assert clean['complete'] and clean['inputs_sha256']==sha(D/'inputs.json')
    assert clean['weights_sha256']==archived['model']
    assert len(archived['steps'])==len(clean['steps'])==20
    changed = {c:[f['raw'] for f in index['frames'] if f['variants']['actual']['views'][c]['bgr']
               !=f['variants']['clean']['views'][c]['bgr']] for c in ['front','front_left','front_right']}
    assert changed == dict(front=expected[12:],front_left=[],front_right=[])
    raw_data = {n:read(R/f'rear_{n}.json') for n in ['control','no_rear','clean']}
    rows = {name:item['steps'] for name,item in raw_data.items()}
    for name,item in raw_data.items():
        assert item['checkpoint']==archived['model'] and item['source']==sha(D/'inputs.json')
        assert item['closed_loop'] is False and item['reserved_MiB']<=item['cap_MiB']==4096
        for code,rel in [('pilot_sha',D/'preflight.py'),('code',D/'rear_attention.py'),
                         ('probe_sha',J/'trackwhy/probe.py'),('launch_sha',R/'launch.py'),
                         ('worker_sha',R/'worker.py')]:
            assert item[code]==sha(rel)
        assert [s['raw'] for s in item['steps']]==expected
        for j,row in enumerate(rows[name]):
            assert row['bgr']==index['frames'][j]['variants']['clean' if name=='clean' else 'actual']['bgr']
            assert row['pose']==rows['control'][j]['pose']
            assert row['pose']['history']==(j>0)
            assert row['active']==row['keep']==.35
            assert len(row['visibility'])==6 and row['visibility']==rows['control'][j]['visibility']
            assert all(f and b and overlap==0 for f,b,overlap in row['visibility'])
            assert row['emitted']['xy']==rows['control'][j]['emitted']['xy']
            assert row['occ']['cells']==rows['control'][j]['occ']['cells']
            assert len(row['plan'])==6 and all(len(p)==2 and all(map(math.isfinite,p)) for p in row['plan'])
            if name=='control':
                assert all(row[key]==value for key,value in archived['steps'][j].items())
            if name=='clean':
                exact = clean['steps'][j]
                assert row['bgr']==exact['bgr_sha256'] and row['tracks']==exact['tracks'] and row['plan']==exact['plan']
    assert rows['control'][:12]==rows['clean'][:12]
    summary = dict(gpu=raw_data['control']['gpu'],input_sha256=sha(D/'inputs.json'),weights=archived['model'],
                   archived_sha256=sha(J/'trackwhy/gpu_recam.json'),closed_loop=False,
                   arms=['control','no_rear','clean'],gpu_forwards=60,steps_per_arm=20,step_s=.5,
                   control_matches_archive=20,clean_exact_prefix=12,clean_replacements=changed,
                   attention_layers=6,front_rear_overlap_before_mask=0,axes='right_forward_m',
                   control_masked_pixels_equal=20,shared_calibration_and_poses=True,
                   assignment=dict(closest_actor='a17',label=0,radius_m=2.5,review_score=.30,model_score=.35),
                   score_definition='highest class score of any non-ego query within 2.5m, pre-activation',
                   occupancy_definition='all instances in current 0.5m BEV cells inside a17, score weighted >0.1',
                   code={p.name:sha(p) for p in (R/'launch.py',R/'worker.py',R/'run.sh',Path(__file__))},
                   experiments={})
    for name,steps in rows.items():
        frames=[]
        for j,(s,ref) in enumerate(zip(steps,rows['control'])):
            b=s['best_within_2p5']
            target=s['emitted']['match_id']
            if target is not None:
                assert b and b['post']==target and b['label']==0
            diffs=[math.dist(x,y) for x,y in zip(s['plan'],ref['plan'])]
            occ=s['occ']
            frames.append(dict(raw=s['raw'],match_id=target,query_id_before=b['pre'] if b else None,
                    query_id_after=b['post'] if b else None,query_label=b['label'] if b else None,
                    score=round(b['score'],7) if b else None,err_m=round(b['error_m'],5) if b else None,
                    reason=b['reason'] if b else None,occ_hits=occ['hit'],occ_cells=occ['cells'],
                    occ_peak=round(occ['peak'],7),occ_by_id={str(q['id']):q['hit'] for q in occ['instances'] if q['hit']},
                    plan05=[round(x,7) for x in s['plan'][0]],delta_y05=round(s['plan'][0][1]-ref['plan'][0][1],7),
                    max_plan_delta_15s_m=round(max(diffs[:3]),7),max_plan_delta_30s_m=round(max(diffs),7)))
        matched = [x['raw'] for x in frames if x['match_id'] is not None]
        late = [t for t in matched if t>=60]
        data = raw_data[name]
        summary['experiments'][name] = dict(sha256=sha(R/f'rear_{name}.json'),
             elapsed_s=round(data['elapsed_s'],4),reserved_MiB=data['reserved_MiB'],
             hits=len(matched),late_hits=len(late),matched_late=late,
             lost_from_raw=late[-1]+5 if late and late[-1]!=95 else None,
             late_max_abs_delta_y05_m=max(abs(s['delta_y05']) for s in frames[12:]),
             late_max_delta_15s_m=max(s['max_plan_delta_15s_m'] for s in frames[12:]),
             all_max_delta_15s_m=max(s['max_plan_delta_15s_m'] for s in frames),frames=frames)
        print(name, {k:v for k,v in summary['experiments'][name].items() if k!='frames'})
    (R/'comparison.json').write_text(json.dumps(summary,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    if not __debug__:
        raise ValueError('Checks require assertions')
    main()
