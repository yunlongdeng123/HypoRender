"""CPU-only audit of cold probes, paired pose replay and optional policy runs."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parent))
import world

def read(path):
    return json.loads(path.read_bytes())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def cold(name):
    rows=[json.loads(x) for x in (U/(name+'.out')).read_text().splitlines()]
    assert len(rows)==10 and all(x['ok'] for x in rows)
    resets,steps=rows[::2],rows[1::2]
    assert all(r['weight']==resets[0]['weight'] for r in resets)
    assert [x['raw'] for x in steps]==[10,28,35,45,10] and steps[0]['plan']==steps[-1]['plan']
    if name=='s101':assert all(x['pose_check']['max_error']==0 and not x['pose_check']['history'] for x in steps)
    assert np.isfinite(np.asarray([x['plan'] for x in steps])).all()
    return dict(sha256=digest(U/(name+'.out')),weight_sha256=resets[0]['weight'],
        steps=steps[:4],gpu_forwards=len(steps),raw010_replay_max_error_m=0,
        peak_reserved_MiB=max(x['reserved_MiB'] for x in steps))

def ab():
    obj=read(U/'ab1.json')
    original=[s for s in obj['steps'] if s['mode']=='original']
    repaired=[s for s in obj['steps'] if s['mode']=='pose_delta']
    assert len(original)==len(repaired)==12
    for a,b in zip(original,repaired):
        assert (a['raw'],a['label'],a['input_sha256'])==(b['raw'],b['label'],b['input_sha256'])
        assert a['has_prev']==b['has_prev']==(a['raw']!=0)
        assert np.allclose(a['can_delta'],0)
        assert np.allclose(b['can_delta'],b['expected_delta'],atol=1e-4)
    return dict(source=obj['source'],sha256=digest(U/'ab1.json'),gpu_forwards=len(obj['steps']),
                same_input_pairs=len(original),non_initial_zeroed=sum(x['has_prev'] for x in original),
                max_error_repaired=float(max(np.max(np.abs(np.subtract(x['expected_delta'],x['can_delta']))) for x in repaired)),
                peak_reserved_MiB=max(x['reserved_MiB'] for x in obj['steps']))

def sequence(sc,name):
    root=U.parent/'work'/name
    cfg=read(root/'settings.json')['args']
    assert cfg['pose'] and (root/'success.json').exists()
    res={}
    for p in sorted(root.glob('*/rollout.json')):
        records=read(p)['states']
        seq=[x for x in records if 'uniad' in x]
        if not seq:continue
        if cfg.get('v101',False):
            stamp=read(p.parent/'driver.json')
            assert stamp['weight']=='0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990'
            assert stamp['plan_axes']=='right_forward_m' and stamp['dt_s']==.5
            assert stamp['odometry']=='signed_pose_delta'
        errors=[]
        ref=None
        for j,row in enumerate(seq):
            i=row['raw']
            assert i==5*j and np.isfinite(row['plan']).all()
            chk=row['uniad']['pose_check']
            assert chk['history']==(j>0) and chk['raw']==i
            pose=sc.rear(i,row['actors']['ego'])
            if ref is None:ref=pose
            rel=np.linalg.solve(ref,pose)
            vector=np.array([*rel[:2,3],np.rad2deg(np.arctan2(rel[1,0],rel[0,0]))])
            expected=vector-prev if j else vector*0
            errors.append(float(np.max(np.abs(expected-np.array(chk['actual'])))))
            prev=vector
        assert max(errors)<1e-4
        replay=next(x for x in seq if x['raw']==10)
        v=float(replay['speed'])
        minimum=.5*v-.5*6*(.5**2)
        res[p.parent.name]=dict(decisions=len(seq),history=len(seq)-1,max_delta_error=max(errors),sha256=digest(p),
            initial_speed=v,raw010_plan_m=replay['plan'],straight_line_half_second_min_m=minimum,
            first_point_shortfall_m=minimum-replay['plan'][0][1],
            peak_reserved_MiB=max(x['uniad']['reserved_MiB'] for x in seq))
    assert res
    return dict(v101=cfg.get('v101',False),rollouts=res,
        checks=sum(x['decisions'] for x in res.values()),history_steps=sum(x['history'] for x in res.values()),
        max_delta_error=max(x['max_delta_error'] for x in res.values()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',nargs='*',default=[])
    args=parser.parse_args()
    sc=world.Scene()
    a,b=cold('s1'),cold('s101')
    assert all(x['bgr_sha256']==y['bgr_sha256'] for x,y in zip(a['steps'],b['steps']))
    assert a['weight_sha256']=='6ff75dfae3a7aaa036e474cdf308ed8190d89dcb09445d9d63efb1931da1eee9'
    assert b['weight_sha256']=='0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990'
    assert 'state keys 2457 2457 unexpected []' in (U/'s101.err').read_text()
    out=dict(uniad_sim='5fb279e39912a5ac7f58e00d56b065cadcd0a749',axis='right_forward_m',dt_s=.5,command=2,
        camera_input='BGR front/right/left, 3 black rear slots, 1600x900',
        file_sha256={p:digest(U/p) for p in ('probe.py','serve.py','pose.py','pose101.py','rear.json','audit_pose.py',
             'launch.sh','launch_pose.sh','launch_pose101.sh','check.py','repo/tools/closeloop/dataparser.py',
             'repo/tools/closeloop/e2e.py','repo/projects/configs/stage2_e2e/base_e2e.py',
             'repo/data/others/motion_anchor_infos_mode6.pkl','repo/projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py')},
        identical_cold_image_digests=True,v10=a,v101=b,matched_v101_tensors=2457,
        ab_pose=ab(),runs={k:sequence(sc,k) for k in args.runs})
    print(json.dumps(out,indent=1,allow_nan=False))
if __name__=='__main__':main()
