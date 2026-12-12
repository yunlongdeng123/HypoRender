"""Audit committed scene065 stages on CPU. Never call a queue, GPU or model.

Example: python -Bu gpu_eval/audit_run.py recam --window E4_front
         python -Bu gpu_eval/audit_run.py available
         python -Bu gpu_eval/audit_run.py all
"""
import argparse
from pathlib import Path
import json
import sys

import cv2
import numpy as np

from audit_metrics import check, frame, measure, summarize
import gpu_queue as queue
import gpu_sequence as seq
from appearance import load_road
from scene import P0, NAMES, ROOT, CAMS, SHA, World, read, save, sha


HERE = Path(__file__).resolve().parent
WINDOWS = tuple(c+'_'+cam for c in ('E4', 'E5') for cam in CAMS)
STAGES = ('probe', 's1_formal', *WINDOWS)


def accepted(run, stage):
    """Resolve an accepted attempt by ticket. Never search uncommitted output."""
    folder = run/'stages'/stage
    proof = read(folder/'accepted.json')
    active = read(folder/'active.json')
    spec = active['spec']
    check(active['attempt'].isdecimal() and spec['stage']['name'] == stage and
          spec['binding_sha256'] == sha(run/'binding.json') and
          proof['request_sha256'] == sha(folder/'active.json'), 'Invalid stage ticket '+stage)
    if stage not in ('probe', 'probe_replay'):
        gate = run/'smoke_gate.json'
        check(spec['gate_sha256'] == sha(gate) and read(gate)['binding_sha256'] == spec['binding_sha256']
              and read(gate)['requirements']['paired_cuda_seconds'] >= 600, 'Invalid smoke gate')
    output = folder/active['attempt']/'out'
    check(output == output.resolve() and proof['output'] == str(output)
          and read(output.parent/'request.json') == active, 'Incorrect output '+stage)
    path = output/('pair.json' if stage.endswith('_pair') else 'complete.json')
    check(sha(path) == proof['receipt_sha256'], 'Changed receipt '+stage)
    return output, read(path), proof['metrics']


def image(path, expected, pixels):
    check(sha(path) == expected, 'Changed image '+str(path))
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    check(a is not None and a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8
          and seq.fingerprint(a[:, :, ::-1]) == pixels, 'Invalid RGB '+str(path))
    return a


def archives(path, digest, hashes):
    check(sha(path) == digest, 'Changed archive '+str(path))
    with np.load(path, allow_pickle=False) as src:
        data = dict(src)
    for key, value in data.items():
        check(seq.fingerprint(value) == hashes[key] and np.isfinite(value).all(),
              'Nonfinite or inconsistent geometry '+str(path)+'/'+key)
    return data


class Run:
    def __init__(self, run):
        self.run = run
        self.road = load_road(ROOT/'road.npz')
        self.plan = seq.load_inputs()
        self.binding = read(run/'binding.json')
        check(self.binding['folder'] == str(run) and self.binding['checkpoint'] == SHA and
              self.binding['frozen']['plan.json'] == seq.PLAN, 'Run and plan disagree')
        self.world = World(self.plan['source'])
        self.records = {r['key']: r for r in self.plan['records']}
        self.times = {k:r['request']['timestamp'] for k, r in self.records.items()}
        self.code = {n:sha(HERE/n) for n in ['audit_metrics.py', 'audit_run.py']}
        for n in ('scene.py', 'gpu_sequence.py', 'gpu_queue.py', 'road_patch.py',
                  'appearance.py', 'registry.json'):
            check(sha(ROOT/n) == self.binding['frozen'][n], 'Frozen implementation changed: '+n)

    def available(self, stage):
        return (self.run/'stages'/stage/'accepted.json').is_file()

    def sources(self, stage):
        needed = [stage]
        if stage in WINDOWS:
            needed.extend(('s1_formal', stage+'_pair'))
        if stage == 'probe' and self.available('probe_replay'):
            needed.append('probe_replay')
        return dict(binding=sha(self.run/'binding.json'), code=self.code,
                    stages={k: sha(self.run/'stages'/k/'accepted.json') for k in needed})

    def audit(self, stage):
        probe = stage == 'probe'
        video = stage in WINDOWS
        origin = 'probe' if probe else 's1_formal'
        s1, meta, metrics = accepted(self.run, origin)
        action = 'probe' if probe else 'formal_s1'
        queue.sequence_info(meta, action, self.times)
        check(meta['plan_sha256'] == seq.PLAN and meta['road_sha256'] == seq.ROAD and
              metrics['digest'] == meta['digest'] and meta['owner_codes'] == dict(NAMES, static=0, background=255),
              'Invalid geometry source')
        info = dict(stage=stage, checkpoint=SHA, anchor_raw=70, quality_verdict=None,
                    comparison='prepared S1 candidate to ReCam' if video else 'native S1 to S1 candidate')
        if video:
            case, camera = stage.split('_', 1)
            pair_dir, pair, _ = accepted(self.run, stage+'_pair')
            job = queue.Stage(stage, 'formal', stage+'_pair', case, camera, 50)
            queue.pairing(pair_dir, pair, job, s1)
            _, movie, _ = accepted(self.run, stage)
            sampler = queue.sampler(movie, job, self.binding['hardware'], pair_dir/'pair.json', None)
            info.update(case=case, camera=camera, steps=50, cuda_seconds=sampler['cuda_seconds'])
            keys, cameras = queue.steps(case), (camera,)
        else:
            check(queue.sequence(s1, meta, action, self.times) == metrics, 'Invalid S1 sequence')
            keys, cameras = seq.schedule(self.plan, 'probe' if probe else 'formal')
            check(meta['keys'] == keys, 'Unexpected S1 ordering')
        if probe:
            info.update(closure_max=meta['max_closure_error'], layer_count=meta['layer_count'],
                        restored=meta['restored'], a20_uncovered_pixels=meta['a20_uncovered_pixels'],
                        cpu_max=meta['cpu_max'], cold_replay_equal=None, pickup={})
            if self.available('probe_replay'):
                alt, replay, accepted_metrics = accepted(self.run, 'probe_replay')
                check(queue.sequence(alt, replay, 'probe', self.times) == accepted_metrics and
                      replay['digest'] == meta['digest'] and replay['layer_sha256'] == meta['layer_sha256'],
                      'Cold replay mismatch')
                info['cold_replay_equal'] = True
        rows, singles, tracks = [], {}, {}
        rig_error = 0.
        for camera in cameras:
            base = prev = last = None
            for i, key in enumerate(keys):
                folder = s1/key
                desc = folder/'receipt.json'
                check(sha(desc) == meta['receipts'][key], 'Different S1 receipt '+key)
                receipt = read(desc)
                plan = self.records['base' if key == 'base_restore' else key]
                check(receipt['key'] == key and receipt['request'] == plan['request']
                      and receipt['checkpoint'] == SHA and not plan['contacts'], 'Unexpected S1 state')
                state = self.world.compile(**receipt['request'])
                poses = {k: np.asarray(v['pose']) for k, v in state['roster'].items()}
                view = receipt['views'][camera]
                hashes = view['hashes']
                files = receipt['files']
                name = camera+'_geometry.npz'
                g = archives(folder/name, files[name], hashes)
                check(g['owner'].shape == (320, 480) and g['owner'].dtype == np.uint8 and
                      not (g['repair_mask'] & g['prior_mask']).any() and
                      view['stats']['outside_support_changes'] == 0, 'Bad S1 mask')
                for actor in P0:
                    vis = view['visibility'][actor]
                    n = int((g['owner'] == NAMES[actor]).sum())
                    check(vis['pixels'] == n and vis['active'] == (actor in poses)
                          and (not n or actor in poses), 'Actor roster disagreement')
                if base is not None:
                    expected = state['delta'] @ base['g']['T_map_camera']
                    rig_error = max(rig_error, float(abs(expected-g['T_map_camera']).max()))
                    check(np.array_equal(g['K'], base['g']['K']) and rig_error < 1.e-7, 'Rig drift')
                if video:
                    src, dst = pair['rows'][i]['source'], movie['frames'][i]
                    check(dst['index'] == dst['step'] == i and dst['timestamp_s'] == i/10
                          and dst['key'] == key, 'Wrong ReCam step')
                    before, after = [image(Path(d['path']), d['sha256'], d['rgb_sha256']) for d in (src, dst)]
                    current = (src['rgb_sha256'], dst['rgb_sha256'])
                else:
                    def load(s):
                        f = f'{camera}_{s}.png'
                        return image(folder/f, files[f], hashes[s])
                    before, after = load('native'), load('candidate')
                    check(np.array_equal(np.any(before != after, axis=2), g['changed_mask']) and
                          not (g['changed_mask'] & (g['confidence'] <= 0)).any(), 'Appearance support')
                    current = (hashes['native'], hashes['candidate'])
                if probe:
                    self.layers(info, folder, key, camera, files, view, before, poses)
                now = frame(g, poses, before, after, self.road, video)
                if base is None:
                    check(key in ('base', 'E4_000', 'E5_000') and
                          np.allclose(state['delta'], np.eye(4), atol=1.e-10), 'Expected original rig')
                    base = now
                window = not probe and key.startswith(('E4_', 'E5_'))
                sequential = window and not key.endswith('_000')
                row = measure(key, camera, now, base, prev if sequential else None)
                row.update(timestamp_s=receipt['timestamp'], gap_m=plan['gap_m'],
                           repaired_pixels=int(g['repair_mask'].sum()))
                if sequential:
                    row.update(repeat_input=current[0] == last[0], repeat_output=current[1] == last[1])
                if window:
                    tracks.setdefault(key[:2]+'_'+camera, []).append(row)
                else:
                    singles.setdefault(key, {})[camera] = dict(
                        owner_pixels={n:row['regions'][n]['pixels'] for n in P0},
                        road=row['regions']['road'], exposed_static=row['exposed_static'],
                        old_rgb=row['road_old_rgb'], gap_m=plan['gap_m'])
                rows.append(row)
                prev, last = now, current
            print(stage, camera, len(keys), flush=True)
        if probe:
            pickup = info['pickup']
            check(pickup['base'] == pickup['base_restore'] and
                  pickup['delete_a9']['visible_pixels']-pickup['base']['visible_pixels']
                  == info['a20_uncovered_pixels'] > 0, 'A20 reveal or restore differs')
        info.update(frames=len(rows), rig_error_max=rig_error, snapshots=singles,
                    windows={k:summarize(v) for k, v in tracks.items()})
        return info, rows

    @staticmethod
    def layers(info, folder, key, camera, files, view, native, poses):
        name = camera+'_layers.npz'
        data = archives(folder/name, files[name], view['layers']['hashes'])
        combined = data['environment'] + data['other']
        for n in seq.PARTS:
            combined += data[n+'_contribution']
            if n != 'static' and n not in poses:
                check(not data[n+'_alpha'].any() and not data[n+'_visible'].any(), 'Deleted layer survives')
        check(np.max(abs(combined-data['rgb_linear'])) < 1.e-5 and
              np.array_equal(native[:, :, ::-1], np.rint(data['rgb_linear'].clip(0, 1)*255).astype('uint8')),
              'Layer reconstruction mismatch')
        if camera == 'front':
            info['pickup'][key] = dict(independent_pixels=int((data['a20_alpha'] > .15).sum()),
                                       visible_pixels=int((data['a20_visible'] > .15).sum()))


def process(run, target, stage):
    folder = target/stage
    sources = run.sources(stage)
    info, rows = run.audit(stage)
    check(run.sources(stage) == sources, 'Stage changed during audit')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'frames.jsonl'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
    tmp.replace(path)
    info.update(sources=sources, frames_sha256=sha(path))
    save(folder/'summary.json', info)
    return info


def current(run, target, stage):
    path = target/stage/'summary.json'
    if path.is_file() and run.available(stage):
        info = read(path)
        if (info['sources'] == run.sources(stage) and info['stage'] == stage and
                info['frames_sha256'] == sha(path.parent/'frames.jsonl')):
            return info


def index(run, target):
    stages, picks = {}, []
    for stage in STAGES:
        data = current(run, target, stage)
        if data is None:
            continue
        stages[stage] = dict(frames=data['frames'], summary_sha256=sha(target/stage/'summary.json'),
                             windows={})
        for k, window in data['windows'].items():
            picks.extend(window['picks'])
            stages[stage]['windows'][k] = dict(
                events=len(window['events']), peaks=window['peaks'], picks=window['picks'],
                repeat_on_changed_input=len(window['changed_input_repeat_output']),
                static_input_pairs=window['unchanged_input_pairs'],
                static_output_mae_p95=window['still_output_mae_p95'])
    picks = sorted(set(picks))
    save(target/'picks.json', picks)
    out = dict(schema=1, run=run.run.name, checkpoint=SHA, stages=stages, picks=picks,
               complete=set(stages) == set(STAGES), quality_verdict=None,
               recam_frames=sum(v['frames'] for n, v in stages.items() if n in WINDOWS),
               methodology=dict(
                   coordinates='480x320 pixel centres. ReCam sampled at ((x+.5)*832/480-.5, (y+.5)*555/320-.5-38).',
                   region='S1 owner masks. Road is exposed static with fitted height-field depth agreement within .45 m.',
                   motion='Current surface to previous pose. Same owner, valid depth, 1 px interior. Context sampled every 5 px.',
                   excess='Motion-aligned RGB MAE after minus before. At least 32 pixels and 8 pairs, above max(5,median+4.5 scaled MAD).',
                   tracks='Sparse LK correspondences with <1 px round trip. A slow patch has >=3 matches, predicted >=1, input >=.75, output <.25 px.',
                   old_rgb='Former body over current road. Source distance >=20, output <20 and >=10 closer. Proxy only.',
                   dark='BT.601 luma below 40. Legitimate shadows included.',
                   interpretation='Image diagnostics only. Owner and presence come from S1, never inferred from ReCam RGB. No ground truth quality claim.'))
    save(target/'summary.json', out)
    print(json.dumps(dict(output=str(target), stages=list(stages), recam_frames=out['recam_frames'],
                          complete=out['complete'], picks=picks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('probe', 's1', 'recam', 'available', 'all'))
    parser.add_argument('--run', default='scene065_01')
    parser.add_argument('--window', action='append', choices=WINDOWS)
    args = parser.parse_args()
    check(not args.window or args.mode == 'recam', '--window requires recam')
    cv2.setNumThreads(1)
    run = Run(queue.run_dir(args.run))
    target = HERE/'results'/args.run
    if args.mode == 'probe':
        planned = ['probe']
    elif args.mode == 's1':
        planned = ['s1_formal']
    elif args.mode == 'recam':
        planned = args.window or [s for s in WINDOWS if run.available(s)]
    elif args.mode == 'available':
        planned = [s for s in STAGES if run.available(s)]
    else:
        planned = STAGES
    check(planned or args.mode == 'available', 'No accepted stages selected')
    for stage in planned:
        if args.mode != 'available' or current(run, target, stage) is None:
            process(run, target, stage)
    index(run, target)


if __name__ == '__main__':
    main()
