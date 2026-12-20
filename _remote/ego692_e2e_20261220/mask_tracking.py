"""Replay the native controller on GPU masking trials. No change to physical tracks."""
import hashlib
import json
from pathlib import Path

import numpy as np

import score
from observation import BASE, load
from visibility import ANCHORS, FILL, masks


def evaluate():
    file = BASE / 'gpu/summary.json'
    data = json.loads(file.read_bytes())
    vis = data['visibility']
    assert vis['target_id'] == score.PED and vis['fill_rgb'] == [FILL]*3
    frames, rows, poses, _, _ = score.scene(score.DATA / 't692')
    assert frames['sha256'] == vis['source']
    clock = json.loads((BASE/'clocks.json').read_bytes())
    boxes = masks()
    checks, out = 0, []
    for r in vis['rows']:
        n = r['raw']
        assert boxes[n] == r['masks']
        pkt = json.loads((BASE/'full'/f'raw{n:03d}.json').read_bytes())
        s, check, v, _ = score.sample(n, pkt, rows, np.array(clock['front_s']), poses)
        assert s in data['samples']
        y = {}
        for arm in ('full','target','control'):
            steps = r['arms'][arm]['steps']
            assert [x['raw'] for x in steps] == [n-10,n-5,n]
            for step in steps:
                images, _ = load(step['raw'], BASE/'full')
                im = images['FRONT']
                if step['raw'] == n and arm != 'full':
                    l,t,right,b = boxes[n][arm]
                    im[t:b,l:right] = FILL
                assert hashlib.sha256(im.tobytes()).hexdigest() == step['front_sha256']
                checks += 1
            plan = np.asarray(steps[-1]['xy'])
            states, fit = score.track(v, plan)
            result = check(states)
            if arm == 'full':
                ref, = [a for a in data['results'] if a['raw']==n and a['model']=='uniad']
                assert {**result, **fit} == ref['bounded']
            y[arm] = dict(plan_end_x_m=float(plan[-1,0]), a0_m_s2=fit['a0'],
                speed_1s_m_s=fit['speed1'], tracked_end_x_m=result['end_x'], min_gap_m=result['min_gap'],
                contact_s=result['contact_s'], first_error_m=fit['first_error'], mean_error_m=fit['tracking_error'])
        out.append(dict(raw=n, arms=y))
    assert checks == 36 and tuple(r['raw'] for r in out)==ANCHORS
    return dict(model='UniAD', scope='current FRONT only, no change to ego or pedestrian logs',
                source_sha256=score.hashfile(file), script_sha256=score.hashfile(Path(__file__)),
                front_image_digests_checked=checks, rows=out)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    out = evaluate()
    dest = BASE/'gpu/mask_tracking.json'
    payload = (json.dumps(out, indent=2, allow_nan=False)+'\n').encode()
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(payload)
    assert dest.read_bytes() == payload
    for r in out['rows']:
        print(r['raw'], [(k,d['a0_m_s2'],d['min_gap_m'],d['tracked_end_x_m'],d['first_error_m']) for k,d in r['arms'].items()])
