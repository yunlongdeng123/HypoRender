"""Build a media-free GPU summary, using only saved sensor packets and policy outputs.

From the experiment root run stp3/venv/bin/python -B gpu_collect.py.
No inference imports, no checkpoints, and no modifications to the source trials.
"""
import json
from pathlib import Path

import numpy as np

import independent_gpu
import score
from batch import ANCHORS, BASE, MODELS, gate, hashfile, manifest, plan_diff, read, scores
from visibility import masks, diff

GPU = BASE / 'gpu'
P = GPU / 'pilot1'
LIMITS = dict(first_error_m=.5, tracking_error_m=1., cold_replay_max_m=.05)


def get(path):
    return json.loads(path.read_bytes())


def check_probe(name, results, trials, cpu):
    folder = P / name
    receipt = get(folder / 'result.json')
    assert results == receipt['probe']['results']
    replay, blind = [read(folder / f'70_{k}.json') for k in ('replay', 'blind')]
    assert replay['device'] == blind['device'] == 'cuda' and not replay['blind'] and blind['blind']
    cold = plan_diff(trials[70], replay)
    black = plan_diff(trials[70], blind)
    assert cold == receipt['cold_replay_max_m'] and black == receipt['black_image_max_m']
    issues = gate(receipt['probe'], cold)
    assert issues == receipt['issues'] and receipt['sequence_eligible'] == (not issues)
    assert (receipt['sequence'] is not None) == (name == 'uniad') == (not issues)
    diffs = {}
    for row in cpu['results']:
        if row['model'] == name:
            file = BASE / row['source']
            assert row['sha'] == hashfile(file)
            ref = read(file)
            assert ref['device'] == 'cpu' and not ref['blind']
            diffs[row['raw']] = plan_diff(trials[row['raw']], ref)
    assert receipt['cpu_gpu_max_m'] == diffs[70]
    runs = [*trials.values(), replay, blind]
    if receipt['sequence']:
        runs.append(read(folder / '0.json'))
    return dict(cpu_gpu_max_m=max(diffs.values()), cpu_gpu_by_raw_m=diffs,
                cpu_gpu_raw070_m=diffs[70], cold_replay_max_m=cold, black_image_max_m=black,
                cuda_peak_mib=max(r['cuda_peak_mib'] for r in runs),
                issues=issues, sequence_eligible=not issues, thresholds=LIMITS,
                pilot_sha256=hashfile(folder / 'result.json'))


def controls(warm):
    result = dict(warm=warm['steps'][-1]['xy'][-1][0])
    receipt = get(P / 'vad/result.json')
    for tag, probe in [('cold', 'history_probe'), ('crop', 'crop_probe')]:
        d = get(P / 'vad' / (probe + '.json'))
        assert d['script'] == hashfile(BASE / (probe + '.py'))
        assert all(d[k] == warm[k] for k in ('model', 'device', 'adapter', 'seed'))
        assert [s['raw'] for s in d['steps']] == ([70] if tag == 'cold' else [60, 65, 70])
        for s in d['steps']:
            file = f"raw{s['raw']:03d}.json"
            assert s.get('packet', s.get('full')) == hashfile(BASE / 'full' / file)
            if tag == 'crop':
                assert s['crop'] == hashfile(BASE / 'packets' / file)
        assert receipt[probe] == d['steps'][-1]['xy']
        result[tag] = receipt[probe][-1][0]
    return result


def heads(short):
    path = P / 'uniad/0.json'
    source, h = read(path), get(GPU / 'heads.json')
    assert h['script'] == hashfile(BASE / 'head_audit.py') and h['source_sha'] == hashfile(path)
    assert len(h['rows']) == len(source['steps']) == 17
    data, frames, poses, _, _ = score.scene(score.DATA / 't692')
    clock = get(BASE / 'clocks.json')
    assert clock['source'] == data['sha256']
    out = []
    for i, (r, step) in enumerate(zip(h['rows'], source['steps'])):
        raw = step['raw']
        assert (r['raw'], r['packet']) == (raw, step['packet'])
        delta = diff(r['post'], step['xy'])['max_m']
        assert abs(delta - r['replay_delta']) < 1e-8 and delta < .05
        if i < 2:
            continue
        box = get(BASE / 'full' / f'raw{raw:03d}.json')
        context, check, v, _ = score.sample(raw, box, frames, np.array(clock['front_s']), poses)
        assert context == short['samples'][i-2]
        row = dict(raw=raw, replay_delta_m=delta, occupancy_nonzero=r['pixels'])
        for kind in ('pre', 'post'):
            xy = np.array(r[kind])
            assert xy.shape == (6, 2) and np.isfinite(xy).all()
            y, fit = score.track(v, xy)
            bounded = check(y)
            row[kind] = dict(first_xy_m=xy[0].tolist(), first_error_m=fit['first_error'],
                             min_gap_m=bounded['min_gap'], contact_s=bounded['contact_s'],
                             tracking_error_m=fit['tracking_error'], xy=xy.tolist())
            if kind == 'post' and delta == 0:
                assert {**bounded, **fit} == short['results'][i-2]['bounded']
        out.append(row)
    return dict(model='uniad', rows=out, source_sha=h['source_sha'],
                scope='Native collision optimizer replay, pre and post scored with identical bounded tracking',
                sha256=hashfile(GPU / 'heads.json'))


def vad_diag(trials):
    result = dict(sha256={}, scope='Image modes on all three frames. BEV and CAN interventions only on final frame.',
                  delta_units=['m', 'm', 'm', 'degrees'])
    history = {'baseline', 'no_bev', 'no_delta', 'no_bev_no_delta'}
    image = {'bgr', 'pad', 'rgb_std', 'rgb_std_pad', 'bgr_pad', 'neutral_rear'}
    for tag, file in [('single', 'vad_diag70.json'), ('history', 'vad_history4.json')]:
        d = get(GPU / file)
        result['sha256'][tag] = hashfile(GPU / file)
        assert d['script'] == hashfile(BASE / 'vad_diag.py')
        assert all(d[k] == trials[70][k] for k in ('model', 'device', 'adapter', 'seed'))
        pending = ({(70, m) for m in history | image} if tag == 'single'
                   else {(n, m) for n in ANCHORS for m in history})
        result[tag] = []
        for test in d['samples']:
            n, mode, steps = test['anchor'], test['mode'], test['steps']
            pending.remove((n, mode))
            assert len(steps) == 3
            for j, (s, ref) in enumerate(zip(steps, trials[n]['steps'])):
                assert (s['raw'], s['packet']) == (ref['raw'], ref['packet'])
                if mode == 'baseline' or (mode in history and j < 2):
                    assert diff(s['xy'], ref['xy'])['max_m'] <= .005
            last = steps[-1]
            assert last['has_prev_bev'] == ('no_bev' not in mode)
            assert last['input_delta'] == ([0.]*4 if 'no_delta' in mode else last['original_delta'])
            xy = last['xy']
            result[tag].append(dict(raw=n, mode=mode, first_x_m=xy[0][0], end_x_m=xy[-1][0], xy=xy,
                                    has_prev_bev=last['has_prev_bev'], input_delta=last['input_delta'],
                                    original_delta=last['original_delta'],
                                    history_end_x_m=[s['xy'][-1][0] for s in steps[:-1]]))
        assert not pending
    return result


def visibility(trials, audit):
    path = P / 'uniad/visibility.json'
    vis = get(path)
    assert vis['probe_sha256'] == hashfile(BASE / 'visibility.py')
    assert vis['source'] == audit['source_sha256'] and vis['tracks_sha256'] == audit['tracks_sha256']
    assert vis['target_id'] == score.PED and vis['forwards'] == 36
    boxes = masks()
    assert [r['raw'] for r in vis['rows']] == list(ANCHORS)
    for r in vis['rows']:
        n = r['raw']
        assert boxes[n] == r['masks'] and r['pilot_sha256'] == hashfile(P / 'uniad' / f'{n}.json')
        assert all(trials[n][k] == v for k, v in vis['pilot_contract'].items())
        ends = {}
        replays = []
        for key in ('full', 'target', 'control'):
            arm = r['arms'][key]
            assert len(arm['steps']) == 3
            for s, ref in zip(arm['steps'], trials[n]['steps']):
                assert (s['raw'], s['packet']) == (ref['raw'], ref['packet'])
                error = diff(s['xy'], ref['xy'])['max_m']
                assert abs(error - s['pilot_max_m']) < 1e-8
                if s['raw'] != n or key == 'full':
                    replays.append(error)
            ends[key] = arm['steps'][-1]['xy']
            assert arm['endpoint_m'] == ends[key][-1]
        assert max(replays) == r['max_replay_error_m'] <= .005
        for a, b in [('target', 'full'), ('control', 'full'), ('target', 'control')]:
            assert diff(ends[a], ends[b]) == r[a + '_minus_' + b]
    return dict(vis, sha256=hashfile(path))


def collect():
    cpu = get(BASE / 'cpu/results.json')
    contract = get(P / 'contract.json')
    assert contract == manifest(MODELS, False)
    assert cpu['packet_manifest'] == contract['packet_digest']
    paths = [P / m / f'{n}.json' for m in MODELS for n in ANCHORS]
    report = scores(paths)
    assert report['samples'] == cpu['samples'] and len(report['results']) == 16
    trials, diag = {}, {}
    for name in MODELS:
        ts = trials[name] = {n: read(P / name / f'{n}.json') for n in ANCHORS}
        assert all(t['model'] == name and t['device'] == 'cuda' and not t['blind'] and
                   t['anchor'] == n for n, t in ts.items())
        subset = [r for r in report['results'] if r['model'] == name]
        diag[name] = check_probe(name, subset, ts, cpu)
    for r, p in zip(report['results'], paths):
        r['source'] = p.relative_to(BASE).as_posix()
        r['warning'] = (r['bounded']['first_error'] > LIMITS['first_error_m'] or
                        r['bounded']['tracking_error'] > LIMITS['tracking_error_m'])
        steps = trials[r['model']][r['raw']]['steps']
        r['history'] = [dict(raw=s['raw'], packet=s['packet']) for s in steps]
    for n in ANCHORS:
        assert len({str(r['history']) for r in report['results'] if r['raw'] == n}) == 1
    short = get(P / 'uniad/result.json')['sequence']
    assert short == scores([P / 'uniad/0.json']) and len(short['results']) == 15
    audit = get(P / 'audit.json')
    assert audit == independent_gpu.audit(P, MODELS) and audit['steps'] == 31
    images = {str(n): hashfile(BASE / 'full' / f'raw{n:03d}_FRONT.png') for n in ANCHORS}
    assert images == cpu['images']
    report.update(controls=controls(trials['vad'][70]), images=images, tests=get(BASE / 'cpu/tests.json'),
                  packet_manifest=contract['packet_digest'], short=short, audit=audit, diagnostics=diag,
                  heads=heads(short), vad_diag=vad_diag(trials['vad']), visibility=visibility(trials['uniad'], audit),
                  script_sha256=hashfile(Path(__file__)), contract_sha256=hashfile(P / 'contract.json'),
                  observations=dict(projection='full-height-v2', source='Waymo 692 logged RGB, open loop',
                                    front=['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT'], rear='three zero-filled placeholders',
                                    blind='raw060,065,070 all forward RGB set to black. Ego state retained.',
                                    controls='VAD raw070 end x. Cold uses one frame. Warm and crop use three.',
                                    sequence='UniAD raw040 and raw045 history, raw050 through raw120 at 2 Hz'),
                  units=dict(frame='ego x forward, y left', distance='m', speed='m/s', acceleration='m/s^2',
                             time='s', angle='rad except VAD yaw delta in degrees', memory='MiB allocated by torch',
                             waypoint_dt_s=.5, horizon_s=3, min_gap='rectangle clearance at 0.01 s intervals',
                             diagnostics='max waypoint L2. Cold replay and black input at raw070. CPU pairs by raw.',
                             peak='max among pilot, replay, blind and eligible short runs'))
    return report


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions when collecting results')
    output = GPU / 'summary.json'
    payload = (json.dumps(collect(), allow_nan=False, separators=(',', ':')) + '\n').encode()
    assert len(payload) < 600000
    if not output.exists():
        with output.open('xb') as f:
            f.write(payload)
    if output.read_bytes() != payload:
        raise ValueError('Existing summary differs. Preserve the previous receipt.')
    print('Verified', output.name, len(payload), hashfile(output))
