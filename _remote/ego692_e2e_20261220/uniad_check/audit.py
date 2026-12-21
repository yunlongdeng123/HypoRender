"""Read-only audit of existing UniAD GPU plans. Run with -B and assertions enabled."""
from pathlib import Path
import json
import math
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import score
from observation import load

U = ROOT/'gpu/pilot1/uniad'
Q = score.PHYS
MAX = .50


def pin(name, digest):
    p = ROOT/name
    assert score.hashfile(p) == digest, p
    return json.loads(p.read_bytes())


def reachable(v, point, delay=Q['readout_wait_s']):
    """Outer bounds, valid for any admissible steering, including changes every tick.

    Before delay D travel vD straight. Remaining arc length s in [m,M].
    For arc length u, absolute yaw <= k u < pi/2. Projection onto unit
    direction (cos a, -sign(y) sin a) is at least
    cos(a)sin(k s)/k - sin(a)(1-cos(k s))/k. Its minimum over arc lengths
    is at m when a + k M <= pi/2. score.rollout samples
    midpoint yaw so the same lower bound applies by midpoint concavity.
    Continuous maximum braking gives a conservative distance lower bound
    when the fixed tick integrator hits the speed floor mid-tick.
    """
    x, y = np.asarray(point, dtype=float)
    period = Q['plan_step_s'] - delay
    a, b = Q['max_acceleration'], Q['max_braking']
    k = math.tan(Q['max_steer_rad'])/Q['wheelbase_m']
    brake_t = min(v/b, period)
    m, M = v*brake_t - .5*b*brake_t**2, v*period + .5*a*period**2
    assert 0 <= m <= M and k*M < math.pi/2
    S = np.array([m, M])
    sx = v*delay + np.sin(k*S)/k
    sy = (1-np.cos(k*S))/k
    t = np.linspace(0, math.pi/2-k*M, 901)[:, None]
    bounds = np.min(np.cos(t)*(sx-x) + np.sin(t)*(abs(y)-sy), axis=1)
    hi = v*delay + M
    lb = max(x-hi, float(bounds.max()), 0.)
    return dict(min_x_m=float(sx[0]), max_x_m=float(hi), max_abs_y_m=float(k*M*M/2),
                lower_bound_m=float(lb), guaranteed_over_limit=bool(lb>MAX))


def tests():
    rng = np.random.default_rng(692)
    count = 0
    # Test changing steering and acceleration at 100 Hz, incl. mid-tick stops.
    for v0 in (0., .28, 1., 3.52, 4.2, 5.95, 6.62):
        for d in (.0, .03):
            n = round((.5-d)*100)
            a = rng.uniform(-6, 3, (50,n))
            delta = rng.uniform(-.45, .45, (50,n))
            a[:2] = -6
            a[2:4] = 3
            delta[:4] = np.array([.45, -.45, .45, -.45])[:,None]
            z = v0+np.cumsum(a, axis=1)*.01
            v = np.c_[np.full(len(z),v0), z - np.minimum.accumulate(np.minimum(z,0),axis=1)]
            ds = (v[:,1:]+v[:,:-1])*.005
            angle = ds*np.tan(delta)/2.8
            yaw = np.cumsum(angle,axis=1)-angle*.5
            pts = np.c_[v0*d+(ds*np.cos(yaw)).sum(1), (ds*np.sin(yaw)).sum(1)]
            for pt in pts:
                bounds=reachable(v0,pt,d)
                assert abs(pt[1]) <= bounds['max_abs_y_m']+1e-8
                assert bounds['lower_bound_m'] <= 1e-8
                for target in ([0.,0.], [2.,1.], [3.,-.5]):
                    assert reachable(v0,target,d)['lower_bound_m'] <= np.linalg.norm(pt-target)+1e-8
                count += 1
    return count


def main():
    summary = pin('gpu/summary.json', '396974c000a67d58c01d99e24afee8433f2c9bdcbc5dab136bc6cc747a591f9e')
    heads = pin('gpu/heads.json', summary['heads']['sha256'])
    assert score.hashfile(U/'0.json') == heads['source_sha']
    sequence = score.read(U/'0.json')
    assert sequence['device']=='cuda' and sequence['seed']==692 and not sequence['blind']
    assert [i['raw'] for i in sequence['steps']] == list(range(40,121,5))
    assert len(heads['rows']) == len(sequence['steps']) == 17
    assert summary['physics'] == Q
    cases = summary['short']
    assert len(cases['samples']) == len(cases['results']) == 15
    tracks, labels, poses, _, _ = score.scene(score.DATA/'t692')
    times = np.array(json.loads((ROOT/'clocks.json').read_bytes())['front_s'])
    assert tracks['sha256'] == heads.get('scene_sha',summary['audit']['source_sha256'])
    actual, intervals, age, align, speed_delta, rows = [], [], [], [], [], []
    prior = {}
    for s,h in zip(sequence['steps'],heads['rows']):
        raw = s['raw']
        f = ROOT/'full'/f'raw{raw:03d}.json'
        assert s['packet'] == h['packet'] == score.hashfile(f) and s['raw']==h['raw']
        box = json.loads(f.read_bytes())
        _, info = load(raw,ROOT/'full')
        assert info['command']==2 and info['scene_token']=='waymo-train-692'
        np.testing.assert_allclose(s['xy'],h['post'],rtol=0,atol=1e-7)
        np.testing.assert_allclose(np.array(s['native'])-sequence['offset'],s['xy'],rtol=0,atol=1e-7)
        t = info['current_timestamp'] - labels[0]['us']*1e-6
        if actual:
            intervals.append(t-actual[-1])
        actual.append(t)
        R = Rotation.from_euler('XYZ',info['ego_rot']).as_matrix()
        age.append(max(box['age_s'].values()))
        aligned = np.array([np.interp(t,times,col) for col in poses[:,:3].T])
        align.append(float(np.linalg.norm(aligned - np.asarray(info['ego_pos']))))
        assert abs(t-times[raw]-box['age_s']['FRONT'])<1e-6
        prior[raw]=s
        if raw<50:
            continue
        ctx, check, v, gt = score.sample(raw,box,labels,times,poses)
        ref = cases['results'][len(rows)]
        assert ctx==cases['samples'][len(rows)] and raw==ref['raw']
        centered = np.array([(np.interp(t+.05,times,col)-np.interp(t-.05,times,col))/.1 for col in poses[:,:3].T])
        vcenter = max(0.,float(centered@R[:,0]))
        speed_delta.append(abs(v-vcenter))
        # An oracle reference-point audit only. Never feed future poses into the model.
        yh = ctx['log']['poses'][5][2]
        turn_offset = float(2*sequence['offset'][0]*abs(math.sin(yh*.5)))
        arms={}
        for key,target in [('pre',h['pre']),('post',h['post']),('logged',gt)]:
            xy = np.asarray(target)
            roll, fit = score.track(v,xy)
            obs = check(roll)
            reach = reachable(v,xy[0])
            assert reach['lower_bound_m'] <= fit['first_error']+5.1e-5
            if key=='post':
                assert ref['bounded']=={**obs,**fit}
            arms[key]=dict(first_xy_m=xy[0].tolist(), first_error_m=fit['first_error'],
                mean_error_m=fit['tracking_error'], min_gap_m=obs['min_gap'], contact_s=obs['contact_s'],
                end_x_m=float(xy[-1,0]), **reach)
        rows.append(dict(raw=raw, v0_m_s=v, v_pose_sanity_m_s=vcenter,
            first_lever_arm_change_from_logged_yaw_m=turn_offset,
            lower_bound_zero_delay_m=reachable(v,h['post'][0],0)['lower_bound_m'],
            lower_bound_center_speed_m=reachable(vcenter,h['post'][0])['lower_bound_m'],
            identical_before_after=np.array_equal(h['pre'],h['post']), arms=arms))
    history=[]
    for raw in (70,80,90):
        snapshots = score.read(U/f'{raw}.json')['steps']
        keys = [raw-10,raw-5,raw]
        assert [s['packet']for s in snapshots]==[prior[k]['packet'] for k in keys]
        short = np.array(snapshots[-1]['xy'])
        full = np.array(prior[raw]['xy'])
        history.append(dict(raw=raw, matching_last_frames=keys, two_frame_history_first_m=short[0].tolist(),
            continuous_history_first_m=full[0].tolist(), end_delta_l2_m=float(np.linalg.norm(short[-1]-full[-1]))))
    assert max(align)<.005 and max(abs(np.array(intervals)-.5))<.001
    stats = {}
    for key in ('pre','post','logged'):
        over = [r['raw'] for r in rows if r['arms'][key]['first_error_m']>MAX]
        lower = [r['raw'] for r in rows if r['arms'][key]['guaranteed_over_limit']]
        stats[key]=dict(first_over=over, guaranteed_over=lower,
            mean_first_error_m=float(np.mean([r['arms'][key]['first_error_m'] for r in rows])),
            min_gap_m=min(r['arms'][key]['min_gap_m'] for r in rows),
            contacts=sum(r['arms'][key]['contact_s'] is not None for r in rows))
    assert stats['post']['first_over']==stats['post']['guaranteed_over']==[50,60,75,80,110,115,120]
    result=dict(verified=True, script_sha256=score.hashfile(Path(__file__)), physics=Q,
        summary_sha256=score.hashfile(ROOT/'gpu/summary.json'), pilot_sha256=heads['source_sha'],
        head_sha256=summary['heads']['sha256'], methods='frozen GPU plans, independent first-step distance lower bound',
        validation_paths=tests(), verified_decisions=15, verified_history_packets=len(sequence['steps']),
        interval_s=[min(intervals),max(intervals)], max_cam_age_s=max(age), max_aligned_error_m=max(align),
        max_abs_speed_sanity_delta_m_s=max(speed_delta), max_logged_first_lever_arm_change_m=max(
            r['first_lever_arm_change_from_logged_yaw_m'] for r in rows),
        guaranteed_over_zero_delay=[r['raw'] for r in rows if r['lower_bound_zero_delay_m']>MAX],
        guaranteed_over_pose_speed=[r['raw'] for r in rows if r['lower_bound_center_speed_m']>MAX],
        history_comparison=history, summary=stats, rows=rows)
    print(json.dumps({k:v for k,v in result.items()if k!='rows'},indent=2))
    dest=Path(__file__).with_name('audit.json')
    b=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(b)
    assert dest.read_bytes()==b


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Re-enable assertions')
    main()
