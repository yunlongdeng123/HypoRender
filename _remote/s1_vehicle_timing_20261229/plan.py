"""Scene-065. Build the proposed design using receipts only. Never start training."""
import ast
import hashlib
import json
import re
from pathlib import Path
from itertools import combinations

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
L = ROOT / 's1_vehicle_lr_20261228'
K = ROOT / 's1_vehicle_knn_20261229'
Z = ROOT / 's1_h35_20261227'
H = ROOT / 's1_d_hires_20261227'
FULL = 997952
STAGES = (5000, 10000, 20000, 25000)
# First 960 step (one-based), staged global cap, actor-frame initial scales.
ARMS = {
    'B0': (10001, False, False), 'B1': (10001, False, True),
    'B2': (10001, True, False), 'B1+B2': (10001, True, True),
    'B5': (500, False, False), 'B6': (500, True, False), 'B7': (1, True, False)
}
CELLS = {
    'early_by_staging': ['B0', 'B5', 'B2', 'B6'],
    'knn_by_staging': ['B0', 'B1', 'B2', 'B1+B2']
}
PINS = {}


def verified(path):
    data = path.read_bytes()
    PINS[path.relative_to(ROOT).as_posix()] = hashlib.sha256(data).hexdigest()
    return data


def read(path):
    return json.loads(verified(path))


def cap_function():
    # Evaluate the released B2 schedule directly, without importing a trainer.
    tree = ast.parse(verified(K / 'future/staged.py'))
    tree.body = [n for n in tree.body if isinstance(n, ast.Assign) or
                 isinstance(n, ast.FunctionDef) and n.name == 'cap']
    env = {}
    exec(compile(tree, 'staged.py', 'exec'), env)
    f = env['cap']
    assert [f(i) for i in (1, 5000, 5001, 10000, 10001, 12500, 12501, 14900)] == [
        835015, 835015, 916483, 916483, 957217, 957217, FULL, FULL]
    return f


def config(arm, step, cap):
    assert 1 <= step <= 25000
    first, staged, _ = ARMS[arm]
    return dict(phase='R' if step <= 2000 else 'SH',
                rgb=[960, 640] if step >= first else [480, 320],
                geometry=[480, 320], limit=cap(step) if staged else FULL,
                scheduled=500 < step < 15000 and step % 100 == 0)


def contrasts(values, higher=True):
    """Use paired cells on one endpoint, checkpoint and common evaluation support."""
    a = {k: v if higher else -v for k, v in values.items()}
    out = {}
    for key, names in CELLS.items():
        if set(names) <= set(a):
            base, solo, staged, both = (a[n] for n in names)
            out[key] = dict(solo_vs_base=solo-base, both_vs_staged=both-staged,
                            staged_vs_base=staged-base, both_vs_solo=both-solo,
                            interaction=(both-staged)-(solo-base),
                            beats_base_and_both_singles=both > max(base, solo, staged))
    if {'B7','B6'} <= set(a):
        out['no_warmup_with_staging'] = a['B7'] - a['B6']
    return out


def check_design(cap):
    # Compare all configured steps. A future training adapter must check executed steps too.
    for names in CELLS.values():
        assert all(sum(x != y for x, y in zip(ARMS[names[i]], ARMS[names[j]])) == 1
                   for i, j in ((0,1), (0,2), (1,3), (2,3)))
    assert ARMS['B7'][1:] == ARMS['B6'][1:]
    for arm, (first, staged, _) in ARMS.items():
        rows = [config(arm, i, cap) for i in range(1, 25001)]
        assert sum(r['rgb'][0] == 960 for r in rows) == 25001-first
        assert all(r['geometry'] == [480,320] for r in rows)
        assert [i for i,r in enumerate(rows,1) if r['scheduled']] == list(range(600,15000,100))
        assert [i for i in range(2,25001) if rows[i-1]['limit'] != rows[i-2]['limit']] == (
            [5001,10001,12501] if staged else [])
    # Positive interaction can coexist with losing to the better single.
    test = contrasts(dict(B0=10, B1=15, B2=8, **{'B1+B2':14}))['knn_by_staging']
    assert test['interaction'] == 1 and not test['beats_base_and_both_singles']
    t = contrasts(dict(B0=9, B5=6, B2=7, B6=5, B7=8), False)
    assert t['early_by_staging']['interaction'] == -1 and t['no_warmup_with_staging'] == -3
    assert t['early_by_staging']['beats_base_and_both_singles']
    high = verified(H/'dual.py').decode()
    assert "assert b.arm=='SH' and b.handoff is None" in high
    assert "low.grad[ns:]+=high.grad[ns:]" in high
    assert "START = {'low': 5000, 'high': 10000}" in verified(Z/'scale_z/train_z.py').decode()
    assert verified(K/'position_lr.py') == verified(L/'position_lr.py')
    verified(K/'actor_scale.py')


def build():
    cap = cap_function()
    check_design(cap)
    z = read(Z/'observed.json')['stages']
    rates = {s: [z['Z%02d' % s]['cuda_s']/5000] for s in (5,10)}
    refs = {}
    for key, folder, tag in [('B0',L,'L'), ('B1',K,'K')]:
        p = read(folder/'records'/(tag+'05.json'))
        a = read(folder/'records'/(tag+'10.json'))
        steps = sorted(int(re.search(r'(\d{6})\.pt$', n)[1]) for n in p['states']
                       if 'formal_' in n and re.search(r'\d{6}\.pt$', n))
        assert steps[0] == 1000
        formal = [b for b in a['billing'] if b['kind']=='formal']
        assert sorted((b['stage'],b['updates']) for b in formal) == [(5,5000),(10,5000)]
        for b in formal:
            rates[b['stage']].append(b['training_cuda_s']/5000)
        sha = a['checkpoints'][tag+'10']['sha']
        assert a['archive_verified']['formal']['states']['scale_z/10000/run/complete_010000.pt']['sha256']==sha
        refs[key] = dict(earliest_registered=steps[0], resume=10000, sha256=sha)
    hi = [z[k]['cuda_s']/z[k]['updates'] for k in ['Z15','Z20','Z25']]
    scenarios = {'fast':[min(rates[5]),min(rates[10]),min(hi)],
                 'typical_slow':[max(rates[5]),max(rates[10]),max(hi)],
                 'sensitivity':[max(rates[5]),max(rates[10]),z['H20']['cuda_s']/z['H20']['updates']]}
    pressure = read(K/'pressure_2000.json')
    assert pressure['formal'] is True
    risk = {}
    for key, parent in [('B2','L05'),('B1+B2','K05')]:
        for e in pressure[parent]['events']:
            s = e['step']
            assert e['over_cap'] == 0
            if e['post'] > cap(s):
                risk[key] = dict(parent=parent,step=s,pre_cap=e['post'],cap=cap(s),
                                 excess=e['post']-cap(s))
                break  # the trajectories have diverged
    assert [x['excess'] for x in risk.values()] == [17826,23501]
    def budget(cost):
        return dict(updates=sum(cost), low_1=cost[0], low_2=cost[1], high=cost[2],
                    rgb_pixels=(cost[0]+cost[1]+4*cost[2])*480*320,
                    cuda_h={k:round(sum(a*b for a,b in zip(cost,v))/3600,4)
                            for k,v in scenarios.items()})
    arms, totals = {}, {}
    for name,(first,staged,local) in ARMS.items():
        start = refs.get(name,{}).get('resume',0)
        arm = arms[name] = dict(first_960=first, staged=staged, actor_knn=local,
            completed_960_before_600=max(0,600-first), resume=start, checkpoints={})
        for target in STAGES:
            lo = min(first-1, target)
            cost = [max(0,min(lo,5000)-start), max(0,lo-max(5000,start)), max(0,target-max(start,first-1))]
            assert sum(cost)==max(0,target-start)
            arm['checkpoints'][target] = dict(budget(cost),
                run_rgb_pixels=(lo+4*(target-lo))*480*320)
    for target in STAGES:
        totals[target] = budget([sum(a['checkpoints'][target][c] for a in arms.values())
                                 for c in ['low_1','low_2','high']])
    assert [totals[t]['updates'] for t in STAGES]==[25000,50000,120000,155000]
    assert totals[25000]['high'] == 134002
    return dict(scene='065', status='design_only', training_started=False,
        reference='Z', baseline='B0', independent_deferred=['B3'], selection='B4',
        order=['B2','B1+B2','B5','B6','B7'], arms=arms, cells=CELLS, warmup=['B6','B7'],
        fixed=dict(first_update=1, geometry=[480,320], first_dynamic_opportunity=600,
                   last_dynamic_opportunity=14900, cap={i:cap(i) for i in (1,5001,10001,12501)},
                   holdout_views=117, crops=377, cars=15, pairs=48, stereo_beams=6359),
        receipts=refs, projected_first_overflow_only=risk, seconds_per_step=scenarios,
        incremental_to_target=totals, excludes=['smoke','replay','evaluation','IO','B3','B4','optional arms'],
        checks=dict(cpu_schedule_rows=len(arms)*25000, early_hr_adapter_ready=False,
                    blocker='R at steps 1..2000, existing dual.paired requires SH. Keep original phase boundaries.'),
        sources_sha256=dict(PINS))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    result = build()
    (HERE/'design.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['incremental_to_target'],indent=2))
