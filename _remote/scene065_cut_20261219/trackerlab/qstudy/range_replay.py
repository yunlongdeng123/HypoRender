"""Offline scene-065 distance factorial. No action is applied to the world.

From trackerlab/qstudy, after range_source.py preflight:
    $PY -B range_replay.py preflight
After range capture and eight Qwen admissions:
    $PY -B range_replay.py recam --gpu
    bash ../diag/run.sh cuda sd ../qstudy/range_replay range01

Select sd, vad or uniad. Use a new label for an incomplete policy run.
The ReCam input is one image held across 121 positions. This is a spatial
control, not temporal synthesis. Warm branches deliberately change a17
in one tick after the recorded prefix, which is not a physical trajectory.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import range_source as src
from inputs import CV_ORDER, triplet, sha, read
from sweep import INDEX, NAMES, measure, agree, benchmark, world
from world import write

HERE = Path(__file__).resolve().parent
J, T, A = src.J, src.T, src.A
sys.path.insert(0, str(J / 'recamguard'))
import runner as g

need = g.require
ROOT = g.D / 'runs/qstudy_range_v1'
SUMMARY = HERE / 'range_recam.json'
ARMS = ('native', 'qwen', 'native_recam', 'qwen_recam')
RAWS = (60, 70, 75, 85)
GAPS = ('gap06', 'gap12')
KEYS = [(name, i) for name in GAPS for i in RAWS]


def scope():
    need(__debug__ and g.J == J and g.D == J / 'recamguard' and HERE == T / 'qstudy',
         'unexpected interpreter or import paths')
    need(g.VENVPY.is_file() and ROOT.resolve() == ROOT, 'ReCam worker or root')
    need(sha(T / 'inputs.json') == INDEX, 'input archive')
    idx = read(T / 'inputs.json')
    need(sha(J / idx['case'] / 'rollout.json') == idx['rollout'], 'archived rollout')
    seal = read(A / 'precheck.json')
    need(seal['index'] == INDEX and sha(A / 'run.sh') == seal['launcher'], 'launcher change')
    need(all(sha(A / k) == v for k, v in seal['code'].items()), 'diagnostic code changed')
    need(all(sha(J / k) == v for k, v in seal['assets'].items()), 'adapter change')
    return dict(source=sha(src.SOURCE), ready=sha(A / 'range_ready.json'),
                replay=sha(Path(__file__)), diag=sha(A / 'precheck.json'),
                index=INDEX, recam=g.code())


def with_front(row, path, digest):
    """Same three native cameras, only the front RGB can be replaced."""
    views = row['variant']['views']
    paths = {k:(J / v['path'], v['sha256']) for k,v in views.items()}
    paths['front'] = path, digest
    candidate = triplet(paths)
    need(all(candidate['views'][k] == views[k] for k in CV_ORDER[1:]), 'side-view drift')
    return candidate


def verify_cases(rows):
    need([(r['name'], r['raw']) for r in rows] == KEYS, 'missing or repeated case')
    seq = read(T / 'inputs.json')['frames']
    for r in rows:
        i, name = r['raw'], r['name']
        frame = seq[i // 5]
        native = src.base(name, i) / 'front.png'
        sensor = read(native.parent / 'sensor.json')
        need(r['actors'] == sensor['actors'] and i == sensor['raw'] == frame['raw']
             and sensor['timestamp_us'] == r['timestamp_us'] == frame['timestamp_us']
             and sensor['checkpoint'] == g.MODEL and not sensor['diffusion'], 'wrong world')
        need(abs(r['gap_m'] - int(name[-2:])) < 1.e-6 and r['nearest_sep_axis_m'] > 0
             and r['projection']['front']['fraction'] >= .999, 'invalid range geometry')
        for k, info in sensor['views'].items():
            view = frame['rig'][k]
            need(view['exposure_s'] == info['exposure_s'] and all(np.allclose(view[t], info[t],
                 atol=1.e-8, rtol=0) for t in ('K','T_map_camera')), 'rig mismatch')
            need(info['owner_px']['a17'] == r['owner_px'][k] and
                 info['sha256'] == r['variant']['views'][k]['sha256'], 'ownership/bytes')
            if k != 'front':
                need(r['owner_px'][k] == 0 and r['variant']['views'][k]['bgr'] ==
                     frame['variants']['native']['views'][k]['bgr'], 'side visibility')
        need(with_front(r, native, sha(native)) == r['variant'], 'wrong native triplet')


def admission(r, supplied):
    """Bind the exact admitted branch and captured target mask, never the old pose."""
    i, name = r['raw'], r['name']
    need(set(supplied) == set(r) | {'qwen','recam_input'} and all(supplied[k] == v
         for k,v in r.items()), 'Qwen case mismatch')
    native = src.base(name, i) / 'front.png'
    p = src.G / name / 'probe/admitted' / src.stem(i) / 'front.png'
    path = p.parent / 'receipt.json'
    doc = read(path)
    view = read(native.parent / 'sensor.json')['views']['front']
    need(doc['approved'] and not doc['reject'] and not doc['metrics']['reject']
         and doc['metrics']['outside'] == 0 and doc['raw'] == doc['source_latest_raw'] == i
         and doc['qwen_steps'] == 8 and doc['reference_raw'] == 10 and doc['camera'] == 'front'
         and doc['sensor_sha256'] == r['sensor_sha256'] and doc['input_sha256'] == sha(native)
         and doc['output_sha256'] == sha(p), 'Qwen admission')
    root = p.parents[2]
    attempt = root / ('try%02d' % doc['attempt'])
    job, = [j for j in read(attempt / 'manifest.json')['jobs'] if j['raw'] == i]
    pred = attempt / job['output']
    binding = doc['binding']
    need(doc in read(attempt / 'decision.json')['rows'] and binding == job['new_source_binding']
         and binding['mode'] == 'production' and binding['proof'] ==
         sha(src.G / name / 'refs' / (src.stem(i) + '.json'))
         and binding['pe_sha256'] == sha(root / 'prompts' / (src.stem(i) + '.json'))
         and doc['prediction_sha256'] == sha(pred) and doc['record_sha256'] ==
         sha(pred.with_suffix('.json')), 'stale Qwen decision')
    card = dict(raw=i, case=name, timestamp_us=r['timestamp_us'], camera='front',
                sensor=r['sensor_sha256'], native=sha(native), source=sha(p), condition=sha(native),
                owner=view['owner_sha256'], admission=sha(path), attempt=doc['attempt'])
    item = dict(raw=i, source=str(p), condition=str(native), source_sha256=sha(p),
                condition_sha256=sha(native), binding=card)
    need(item == supplied['recam_input'] and with_front(r, p, sha(p)) == supplied['qwen'],
         'unexpected source/condition or camera')
    with np.load(src.mask(name, i), allow_pickle=False) as layers:
        src.validate(i, 'front', layers, view)
        m = layers['owner'] == 18
    a, b = g.rgb(native), g.rgb(p)
    need(np.any(a[m] != b[m]) and np.array_equal(a[~m],b[~m])
         and not g.frame(a, a, a, b, m)['reject'], 'source failed a17 gate')
    return item, a, b, m


def request(r, arm, item, code, folder):
    need(arm in ARMS[2:], 'ReCam arm')
    i = r['raw']
    base = src.base(r['name'], i) / 'front.png'
    need(item['raw'] == i and item['condition'] == str(base) and
         item['condition_sha256'] == sha(base), 'condition must be current native')
    if arm == 'native_recam':
        item = dict(item, source=str(base), source_sha256=sha(base),
                    binding=dict(raw=i, camera='front', case=r['name'], timestamp_us=r['timestamp_us'],
                                 sensor=r['sensor_sha256'], source=sha(base), condition=sha(base)))
    need((item['source_sha256'] == item['condition_sha256']) == (arm == 'native_recam'),
         'incorrect source intervention')
    return dict(stage='range_single_frame', arm=arm, inputs=[item], review_clip=False,
                out=str(folder / r['name'] / src.stem(i) / arm), code=code)


def checked_result(req, result):
    i = req['inputs'][0]['raw']
    need(len(req['inputs']) == 1 and not req['review_clip'] and result['request'] == req
         and (result['grid'],result['steps'],result['seed']) == (121,12,0), 'hold protocol')
    out, = result['outputs']
    need(out['position'] == 60 and out['raw'] == out['latest_input'] == i
         and not out['uses_future'], 'wrong endpoint')
    return out


def authorize(checks, variants):
    """A rejected output stays in the audit and is never sent to a detector."""
    need(set(checks) == set(ARMS[2:]) and set(variants) == set(ARMS), 'incomplete factorial')
    return {k:variants[k] for k in ARMS if k not in checks or not checks[k]['reject']}


def recam(gpu=None):
    pins = scope()
    rows = src.captured()
    verify_cases(rows)
    doc = read(src.ADMITTED)
    need(doc['schema'] == 'a17.range.admitted.v1' and doc['captured'] == sha(src.CAPTURED)
         and len(doc['rows']) == len(rows) and [doc['recam_' + k] for k in
         ('context','grid','readout','steps','seed')] == [1,121,60,12,0], 'source contract')
    pins.update(admitted=sha(src.ADMITTED), captured=sha(src.CAPTURED))
    code = dict(g.code(), range_replay=pins['replay'], source_manifest=pins['admitted'])
    folder = ROOT / g.h(json.dumps(code, sort_keys=True).encode())
    prepared = [admission(r, b) for r,b in zip(rows,doc['rows'])]
    records = []
    for r, b, (item, a, q, m) in zip(rows,doc['rows'],prepared):
        i = r['raw']
        variants = dict(native=r['variant'], qwen=b['qwen'])
        checks, images = {}, {}
        for arm in ARMS[2:]:
            req = request(r, arm, item, code, folder)
            dest = Path(req['out'])
            if not dest.exists():
                need(gpu is not None, 'missing ReCam output')
                g.worker_preflight(req)
                gpu.forward(req)
            result = g.result(req)
            out = checked_result(req, result)
            path = dest / (src.stem(i) + '.png')
            im = images[arm] = g.rgb(path)
            report = g.frame(a, a, q if arm == 'qwen_recam' else a, im, m)
            checks[arm] = dict(receipt=sha(dest / 'receipt.json'), path=str(path.relative_to(J)),
                               seconds=result['seconds'], boot=result['boot'], check=report,
                               reject=report['reject'], **out)
            variants[arm] = with_front(r, path, out['sha256'])
            if gpu is not None:print(r['name'],i,arm,report['reject'],flush=True)
        allowed = authorize(checks,variants)
        records.append(dict(raw=i,name=r['name'],checks=checks,arms=allowed,
                       complete_pair=len(allowed)==4,
                       visual=g.paired(a,q,images['native_recam'],images['qwen_recam'],m)))
    need(pins['admitted'] == sha(src.ADMITTED), 'Qwen manifest changed during inference')
    return dict(schema='range_recam.v1', pins=pins, rows=records,
                context=1, hold=121, position=60, steps=12, seed=0, temporal=False,
                closed_loop=False, applied_actions=0, complete_pairs=sum(r['complete_pair'] for r in records),
                rejected=[dict(name=r['name'],raw=r['raw'],arm=k,reasons=v['reject'])
                          for r in records for k,v in r['checks'].items() if v['reject']])



def compare(a,b):
    result = agree(a,b)
    need(a['name'] == b['name'] and a['a17']['xy_m'] == b['a17']['xy_m'], 'restore geometry')
    if 'query' in a['a17']:
        x,y = a['a17']['query'],b['a17']['query']
        need((x['candidate_id'],x['within']) == (y['candidate_id'],y['within']), 'query switch')
        if x['within']:need(abs(x['error_m'] - y['error_m']) <= .05, 'query drift')
    return dict(result,name=a['name'])


def replay(policy, rows, bank, dest=None):
    idx = read(T / 'inputs.json')
    seq = idx['frames']
    states = read(J / idx['case'] / 'rollout.json')['states']
    scene = world.Scene()
    by = {(r['name'],r['raw']):r for r in rows}
    arms = {(r['name'],r['raw']):r['arms'] for r in bank}
    need(list(by) == list(arms) == KEYS and len(bank) == len(rows) == 8, 'case roster')
    policy.reset()
    hist, obs, checks = [], [], []

    def observe(frame,state,mode,name,arm,v):
        raw = frame['raw']
        pred = policy.run(frame,v,seq[0])
        need(pred['bgr'] == v['bgr'] and pred['raw'] == raw == state['raw'], 'runtime input')
        if policy.name != 'sd':
            need(pred['prev_bev'] == (raw != 0 and mode != 'cold'), 'unexpected BEV history')
        # The actor table is used only here, after reading the model output.
        xy = benchmark.actors(scene,state)
        match = measure(pred,xy,'a17',policy.pre)
        return dict(raw=raw,mode=mode,name=name,arm=arm,bgr=pred['bgr'],a17=match,
                    plan=pred['plan'],prefix_steps=0 if mode == 'cold' else len(hist),
                    gap_m=state.get('gap_m'),prev_bev=pred['prev_bev'])

    for f in seq:
        i = f['raw']
        if i > max(RAWS):break
        need(i == 5*len(hist), 'recorded prefix')
        if i in RAWS:
            saved = policy.snapshot()
            for name in GAPS:
                state = by[name,i]
                group = arms[name,i]
                need(group['native'] == state['variant'] and 'qwen' in group, 'raw source mismatch')
                warm = None
                for mode in ('cold','warm'):
                    for arm in ARMS:
                        if arm not in group:continue
                        policy.restore(saved)
                        if mode == 'cold':policy.reset()
                        r = observe(f,state,mode,name,arm,group[arm])
                        if mode == 'warm' and arm == 'native':warm = r
                        obs.append(r)
                policy.restore(saved)
                test = observe(f,state,'restore',name,'native',group['native'])
                checks.append(compare(warm,test))
                obs.append(test)
            policy.restore(saved)
        # No branch writes the retained state. Advance with the original L1 RGB only.
        hist.append(observe(f,states[i],'history','original','actual',f['variants']['actual']))
        if dest and i in RAWS:
            write(dest / ('tick%03d.json' % i),dict(observations=obs,history=hist,controls=checks))
    need(len(hist)==18 and len(checks)==8 and len(obs)==8+2*sum(map(len,arms.values())), 'coverage')
    return dict(history=hist,observations=obs,controls=checks,forwards=len(hist)+len(obs),
                matched_cases=[dict(raw=i,name=n) for n,i in KEYS if len(arms[n,i])==4],
                closed_loop=False,applied_actions=0,temporal_recam=False,
                warm_history='actual_L1_strict_prefix_then_current_pose_jump')


def preflight():
    from precheck import Dry
    pins = scope()
    rows = src.case_source()
    verify_cases(rows)
    # In-memory path and state-routing tests. The dry markers below are not images.
    bank = []
    paths = []
    for r in rows:
        i = r['raw']
        p = src.base(r['name'],i) / 'front.png'
        entry = dict(raw=i,condition=str(p),condition_sha256=sha(p))
        req = request(r,'native_recam',entry,pins['recam'],ROOT / 'preflight')
        g.worker_preflight(req)
        paths.append(req)
        variants = {k:dict(r['variant'],bgr=world.h((k+r['variant']['bgr']).encode()))
                    for k in ARMS}
        variants['native'] = r['variant']
        bank.append(dict(name=r['name'],raw=i,arms=variants))
    dry = {}
    for n in NAMES:
        policy = Dry(n)
        test = replay(policy,rows,bank)
        need(policy.calls==test['forwards']==90 and len(policy.history)==18, 'state replay')
        need(policy.history==[(r['raw'],r['bgr']) for r in test['history']], 'branch leakage')
        for i in RAWS:
            both = [r for r in test['observations'] if r['raw']==i and r['mode']=='warm']
            need(len(both)==8 and len({r['a17']['xy_m'][1] for r in both})==2, 'changed ground truth')
            for name in GAPS:
                v = next(r for r in both if r['name']==name)
                # Offset is horizontal in world space. The full ego pose retains
                # roll/pitch, so its apparent forward component is slightly smaller.
                row = next(e for e in rows if e['raw']==i and e['name']==name)
                pose = np.asarray(read(T / 'inputs.json')['frames'][i//5]['T_map_ego'])
                delta = row['offset_m'] * world.unit(row['actors']['ego'][2])
                projected = pose[:2,:2].T @ delta
                expected = np.array([-projected[1], projected[0]])
                observed = np.subtract(v['a17']['xy_m'], test['history'][i//5]['a17']['xy_m'])
                need(np.allclose(observed, expected, atol=1.1e-5, rtol=0), 'wrong scoring target')
        dry[n] = dict(routes=policy.calls,restores=len(test['controls']))
    # Replay approved and rejected *archived* probes using the actual gates and
    # receipt loader. These are old positions and never enter the new policy bank.
    cases = {}
    for i in (60,75):
        folder = g.D / 'runs/v1/probe' / ('end%03d'%i) / 'qwen_clean'
        archive = read(folder / 'receipt.json')['request']
        result = g.result(archive)
        checked_result(archive,result)
        bar = g.binding('probe',i)
        check = g.frame(g.rgb(bar['native']),g.rgb(bar['clean']),g.rgb(bar['source']),
                        g.rgb(folder / (src.stem(i)+'.png')),bar['mask'])
        cases[i] = check['reject']
    need(cases == {60:['novel_red'],75:[]}, 'archive gate regression')
    blocked = [dict(r) for r in bank]
    audits = {a:dict(reject=cases[i]) for a,i in zip(ARMS[2:],(75,60))}
    blocked[0]['arms'] = authorize(audits,bank[0]['arms'])
    rejection = replay(Dry('sd'),rows,blocked)
    need(rejection['forwards']==88 and len(rejection['matched_cases'])==7 and
         not any((r['name'],r['raw'])==KEYS[0] and r['arm']=='qwen_recam'
                 for r in rejection['observations']), 'rejected frame leaked')
    req = paths[0]
    item = req['inputs'][0]
    for bad in (dict(req,inputs=[dict(item,source_sha256='bad')]),
                dict(req,out=str(HERE / 'outside_worker_path')),
                dict(req,inputs=[item,item])):
        try:g.worker_preflight(bad)
        except ValueError:continue
        raise AssertionError('unsafe request accepted')
    print(json.dumps(dict(pins=pins,models=dry,worker_paths=len(paths),blocked_routes=2,
         rejected_requests=3,archive_gate=cases,gpu_calls=0,model_calls=0,policy_actions=0,
         planned_recam_requests=16,hold=121,position=60,temporal=False),sort_keys=True))


def run(device, model, label):
    need(device=='cuda' and model in NAMES and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',label),
         'invalid GPU job')
    proof = recam()
    need(proof == read(SUMMARY), 'rerun ReCam verification')
    output = HERE / 'runs' / label / model
    need(output.resolve() == output and not output.exists(), 'new label required')
    output.mkdir(parents=True,exist_ok=False)
    from runtime import Policy,torch
    start = time.monotonic()
    p = Policy(model,device)
    need(p.weight==read(A / 'precheck.json')['weights'][model]['sha256'],'weight mismatch')
    report = replay(p,src.case_source(),proof['rows'],output)
    torch.cuda.synchronize()
    report.update(model=model,device=device,weight=p.weight,seconds=time.monotonic()-start,
                  peak_mib=torch.cuda.max_memory_reserved()/2**20,rejected=proof['rejected'],
                  boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  inputs_sha256=sha(SUMMARY),code=sha(Path(__file__)),mode='range')
    write(output / 'complete.json',report)
    print(model,report['forwards'],report['peak_mib'],report['seconds'],flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['preflight']:
        preflight()
    elif sys.argv[1:] == ['recam','--gpu']:
        need(Path('/dev/nvidia0').is_char_device(), 'requires attached GPU')
        gpu = g.GPU()
        try:report = recam(gpu)
        finally:gpu.close()
        write(SUMMARY,report)
        print('paired',report['complete_pairs'],'rejected',len(report['rejected']),sha(SUMMARY))
    elif len(sys.argv)==4 and sys.argv[1]=='cuda':
        run(*sys.argv[1:])
    else:
        raise SystemExit('expected preflight, recam --gpu or cuda <sd|vad|uniad> <new_label>')
