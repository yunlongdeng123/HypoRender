"""Compact, CPU-only replay audit for the 692 occupancy comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit import ROOT, U, score, reachable

HERE = Path(__file__).resolve().parent
STAGES = {'pilot': [70,80,90,96], 'short': [0]}
ARMS = ['pre','native','float']


def read(p):
    return json.loads(p.read_bytes())


def collect(base):
    inputs = read(base/'inputs.json')
    script = score.hashfile(HERE/'replay.py')
    assert inputs['runner_sha']==script
    clock = read(ROOT/'clocks.json')
    data, labels, poses, _, _ = score.scene(score.DATA/'t692')
    assert data['sha256']==clock['source']
    refs = {r['anchor']:r for r in inputs['reference']}
    report = dict(script_sha256=score.hashfile(Path(__file__)), replay_sha256=script,
                  source=clock['source'], stages={}, physics=score.PHYS, operators=ARMS,
                  description='Same input and occupancy in each trial. RGB is the pinned model baseline.')
    for mode in ['rgb','bgr']:
        for stage, ids in STAGES.items():
            folder = base/mode
            f = folder/f'{stage}.json'
            if not f.exists():
                continue
            result = read(f)
            assert result['script_sha256']==script and result['mode']==mode and result['stage']==stage
            tagged = {item['raw']:item['arms'] for item in result['trials']}
            checks = []
            steps = peak = replay_max = can_max = 0
            sources={}
            for anchor in ids:
                raw_file=folder/f'{anchor}.json'
                obj=read(raw_file)
                assert obj['script_sha256']==script and obj['mode']==mode and obj['anchor']==anchor
                p = U/f'{anchor}.json'
                ref = score.read(p)
                assert obj['ref_sha256']==score.hashfile(p)==refs[anchor]['sha']
                assert len(ref['steps'])==len(obj['steps'])==refs[anchor]['steps']
                sources[anchor] = score.hashfile(raw_file)
                peak=max(peak,obj['cuda_peak_mib'])
                for a,b in zip(ref['steps'],obj['steps']):
                    steps+=1
                    assert a['packet']==b['input_packet'] and a['history']==b['history'] and a['raw']==b['raw']
                    assert len(b['occupancy_sha256'])==64
                    err=float(np.linalg.norm(np.asarray(a['xy'])-b['paths']['native'],axis=1).max())
                    assert abs(err-b['delta_base_m'])<1e-9
                    replay_max=max(replay_max,err)
                    can_max=max(can_max,b['can_bus_delta_error'])
                    if a['history']:
                        continue
                    raw=b['raw']
                    box=read(ROOT/'full'/f'raw{raw:03d}.json')
                    _,check,v,_=score.sample(raw,box,labels,np.array(clock['front_s']),poses)
                    row=dict(raw=raw,speed_m_s=round(v,4),first_support_count_unique=b['support_native_float_count_unique'][0],
                             occupancy_sha256=b['occupancy_sha256'],arms={})
                    for arm in ARMS:
                        xy=np.array(b['paths'][arm])
                        y,fit=score.track(v,xy)
                        z=check(y)
                        report_row=dict(first_error_m=fit['first_error'],mean_error_m=fit['tracking_error'],
                            min_gap_m=z['min_gap'],contact_s=z['contact_s'],forward_m=z['end_x'])
                        assert report_row==tagged[raw][arm]
                        report_row.update(first_xy_m=np.round(xy[0],5).tolist(),lower_bound_m=round(reachable(v,xy[0])['lower_bound_m'],5))
                        row['arms'][arm]=report_row
                    checks.append(row)
            assert len(checks)==(4 if stage=='pilot' else 15) and can_max<=1e-4
            if mode=='rgb':
                assert replay_max <=.05
            groups={}
            for key in ARMS:
                rows=[r['arms'][key] for r in checks]
                groups[key]=dict(first_fails=[r['raw'] for r in checks if r['arms'][key]['first_error_m']>.5],
                    mean_fails=[r['raw'] for r in checks if r['arms'][key]['mean_error_m']>1.0],
                    contact=[r['raw'] for r in checks if r['arms'][key]['contact_s'] is not None],
                    mean_first_m=round(float(np.mean([q['first_error_m'] for q in rows])),5),
                    mean_six_m=round(float(np.mean([q['mean_error_m'] for q in rows])),5),
                    max_first_m=max(q['first_error_m'] for q in rows),
                    min_gap_m=min(q['min_gap_m'] for q in rows))
                g=groups[key]
                assert result['gates'][key]==dict(first_fails=len(g['first_fails']),mean_fails=len(g['mean_fails']),contacts=len(g['contact']))
            report['stages'][mode+'_'+stage]=dict(files_sha256=sources,score_sha256=score.hashfile(f),
                forwards=steps,peak_allocated_mib=round(peak,3),max_waypoint_diff_vs_old_rgb_m=round(replay_max,8),
                max_can_delta_error=can_max,groups=groups,rows=checks)
    assert 'rgb_pilot' in report['stages']
    return report


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    report=collect(args.folder)
    for stage,row in report['stages'].items():
        print(stage,row['forwards'],row['max_waypoint_diff_vs_old_rgb_m'],row['groups'])
    if args.out:
        payload=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
        if not args.out.exists():
            with args.out.open('xb') as file:
                file.write(payload)
        assert args.out.read_bytes()==payload
