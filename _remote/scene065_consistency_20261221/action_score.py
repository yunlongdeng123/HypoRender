"""Compare fixed-camera plan histories through the original scene-065 controller on CPU."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/root/autodl-tmp/_wsjob/scene065_cut_20261219')
sys.path.insert(0, str(ROOT))
import run
import world

STAGES = ('prefix', 'intervention', 'recovery', 'combined')
PINS = {'run.py': 'f5fa83a63df10023bbe6dde2a48707a85b050bad731a22f140a4ea6cf5fe4155',
        'world.py': 'b778dbdbefe1ab9b00e937859361d079d9a2d8d722e0e885b932ad64befa8e8f'}


def require(valid, why):
    if not valid:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(raw):
    return 'prefix' if raw < 39 else 'intervention' if raw <= 51 else 'recovery'


def simulate(scene, sequence):
    tracker = run.Tracker()
    ticks = {}
    for row in sequence:
        raw = row['raw']
        # Preserve two warm-up decisions, offset with the 2 Hz sampling phase.
        if raw < 10:
            continue
        pose = scene.log[raw]['ego']
        speed, _ = scene.motion(raw)
        tracker.set_plan(row['plan'], pose, speed)
        previous = scene.log[raw]
        result = []
        for i in range(raw, raw + 5):
            dt = float(scene.t[i + 1] - scene.t[i])
            cmd = tracker.command(pose, speed, scene.t[i] - scene.t[raw], dt)
            pose, speed, _ = world.advance(pose, speed, cmd['accel'], cmd['steer'], dt)
            # Keep every other actor on the original log, including a17.
            actors = dict(scene.log[i + 1], ego=pose)
            hits = world.contacts(previous, actors, scene.dims[i + 1])
            contact = [dict(actor=b if a == 'ego' else a, fraction=t)
                       for a, b, t in hits if 'ego' in (a, b)]
            previous = actors
            result.append(dict(raw=i, dt_s=dt, accel=cmd['accel'], steer=cmd['steer'],
                               pose=pose, speed=speed, contacts=contact))
        ticks[raw] = result
    return ticks


def compare(raw, native, other, baseline, variant):
    plan_delta = np.linalg.norm(np.subtract(other['plan'], native['plan']), axis=1)
    row = dict(raw=raw, stage=stage(raw), plan_05_m=plan_delta[0],
               plan_3s_m=plan_delta[-1], plan_max_m=plan_delta.max())
    a, b = baseline[raw], variant[raw]
    ac, bc = (np.array([u['accel'] for u in group]) for group in (a, b))
    sa, sb = (np.array([u['steer'] for u in group]) for group in (a, b))
    turn_a, turn_b = (np.where(abs(s) >= .01, np.sign(s), 0) for s in (sa, sb))
    displacement = np.array([np.subtract(y['pose'][:2], x['pose'][:2]) for x, y in zip(a, b)])
    d = np.linalg.norm(displacement, axis=1)
    row.update(accel_abs_max_mps2=abs(ac - bc).max(), steer_abs_max_rad=abs(sa - sb).max(),
               position_max_m=d.max(), endpoint_m=d[-1],
               speed_abs_max_mps=max(abs(x['speed'] - y['speed']) for x, y in zip(a, b)),
               yaw_abs_max_rad=max(abs(world.wrap(x['pose'][2] - y['pose'][2])) for x, y in zip(a, b)))
    events = dict(braking_sign=(ac < 0) != (bc < 0),
                  braking_05=(ac <= -.5) != (bc <= -.5),
                  braking_30=(ac <= -3) != (bc <= -3),
                  steering_side=turn_a != turn_b,
                  steering_opposite=turn_a * turn_b < 0,
                  contact=[{q['actor'] for q in x['contacts']} != {q['actor'] for q in y['contacts']}
                           for x, y in zip(a, b)])
    row['changes'] = {k:[raw + i for i, flag in enumerate(flags) if flag] for k, flags in events.items()}
    return row


def aggregate(rows):
    out = {}
    for key in STAGES:
        group = [r for r in rows if r['stage'] == key or (key == 'combined' and r['stage'] != 'prefix')]
        if not group:
            continue
        data = dict(decisions=len(group), steps=5 * len(group),
                    raws=sorted(r['raw'] for r in group))
        for name in ('plan_05_m', 'plan_3s_m', 'plan_max_m', 'accel_abs_max_mps2',
                     'steer_abs_max_rad', 'position_max_m', 'endpoint_m',
                     'speed_abs_max_mps', 'yaw_abs_max_rad'):
            worst = max(group, key=lambda r:r[name])
            data[name] = dict(max=worst[name], at_raw=worst['raw'], mean=float(np.mean([r[name] for r in group])))
        data['changes'] = {name:dict(steps=sum(len(r['changes'][name]) for r in group),
                                    decisions=sorted(r['raw'] for r in group if r['changes'][name]))
                           for name in group[0]['changes']}
        out[key] = data
    return out


def score(inputs):
    require(inputs['model'] in ('sd', 'vad', 'uniad'), 'model')
    require(all(digest(ROOT / p) == v for p, v in PINS.items()), 'changed controller or world')
    require(Path(run.__file__).resolve() == ROOT / 'run.py' and
            Path(world.__file__).resolve() == ROOT / 'world.py', 'controller import')
    scene = world.Scene()
    phases, pooled, contacts, seen = [], {}, {}, set()
    keys = set(inputs['phases'][0]['arms'])
    require({'native', 'qwen'} <= keys, 'missing required arm')
    for item in inputs['phases']:
        phase, arms = item['phase'], item['arms']
        require(type(phase) is int and phase in range(5) and phase not in seen, 'phase')
        seen.add(phase)
        require(set(arms) == keys, 'arm mismatch')
        expected = list(range(phase, 62, 5))
        tracks, comparisons = {}, {}
        for name, records in arms.items():
            require([row['raw'] for row in records] == expected, 'incomplete history')
            for r in records:
                plan = np.asarray(r['plan'], dtype=float)
                require(type(r['raw']) is int and plan.shape == (6, 2) and np.isfinite(plan).all(), 'plan')
            tracks[name] = simulate(scene, records)
            contacts.setdefault(name, []).extend(
                dict(decision=raw, step=x['raw'], contacts=x['contacts'])
                for raw, steps in tracks[name].items() for x in steps if x['contacts'])
        for name, records in arms.items():
            if name == 'native':
                continue
            rows = [compare(a['raw'], a, b, tracks['native'], tracks[name])
                    for a, b in zip(arms['native'], records) if a['raw'] >= 10]
            pooled.setdefault(name, []).extend(rows)
            comparisons[name] = dict(rows=rows, summary=aggregate(rows))
        phases.append(dict(phase=phase, controls=tracks, comparisons=comparisons))
    return dict(model=inputs['model'], phases=phases,
                summary={key:aggregate(rows) for key, rows in pooled.items()},
                contacts=contacts, pins=dict(PINS, tracks=world.TRACK, scorer=digest(__file__)),
                protocol=dict(interval=[39, 51], anchor='Original log pose and speed every decision. '
                    'Carry Tracker state within each arm and phase. First two decisions warm up only.',
                    comparison='Each arm vs native. Combined excludes prefix. Each decision runs five '
                    'timestamped command and advance steps without visual feedback. Overlapping '
                    'intervals across phases are separate probes.',
                    events='Command differences per 100 ms step. Braking sign below zero, braking_05 '
                    'and braking_30 at or below -0.5 and -3 m/s^2. Steering neutral below 0.01 rad. '
                    'Contact compares ego contact sets against logged actor boxes via world.contacts. '
                    'Steps after any contact remain diagnostic. No static obstacles.',
                    endpoint='Distance between ego centers after five steps, in metres. '
                    'Plans use right and forward metres relative to rear axle at 0.5 s intervals.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('score', type=Path)
    args = parser.parse_args()
    blob = args.result.read_bytes()
    output = score(json.loads(blob))
    output['input_sha256'] = hashlib.sha256(blob).hexdigest()
    world.write(args.score, output)
    print(args.score, digest(args.score))


if __name__ == '__main__':
    main()
