"""CPU ablation: track frozen SparseDrive relative plans with StreetWorld iLQR.

Ego feedback is real, the plans stay frozen. Local mode reattaches each
decision to the new rear axle. World mode fixes the targets in the map.
Stop after the last decision's 0.5 s, caller handles contact truncation.
"""
import sys
import runpy
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

J = Path(__file__).resolve().parents[2]
SW = J.parent / 'streetworld_recam_20261212/official/repo'
if str(J) not in sys.path:
    sys.path.insert(0, str(J))
from world import ARM, WB, advance, h, read, rot, unit


def references():
    """Pin the actual solver files independently of the simulator snapshot."""
    files = ('policy/env_input_ilqr_policy.py', 'utils/ilqr/lqr_solver.py',
             'utils/ilqr/ilqr_solver_utils.py')
    return {f: h((SW / 'streetworld' / f).read_bytes()) for f in files}


@lru_cache(maxsize=1)
def _policy():
    # The upstream parent normally attaches Bullet. Only supply the state.
    class Parent:
        def __init__(self, manager, config, enable):
            self.step_manager, self.config = manager, config

        def reset(self, controller, *args, **kwargs):
            self.controller = controller

    proxy = ModuleType('streetworld.policy.env_input_policy')
    proxy.EnvInputPolicy = Parent
    prior = sys.modules.get(proxy.__name__)
    sys.modules[proxy.__name__] = proxy
    sys.path.insert(0, str(SW))
    try:
        policy = runpy.run_path(str(SW / 'streetworld/policy/env_input_ilqr_policy.py'))
        for mod in ('lqr_solver', 'ilqr_solver_utils'):
            path = Path(sys.modules['streetworld.utils.ilqr.' + mod].__file__)
            if path.resolve() != (SW / 'streetworld/utils/ilqr' / (mod + '.py')).resolve():
                raise ImportError('Unexpected StreetWorld source: ' + str(path))
        return policy['EnvInputILQRPolicy']
    finally:
        sys.path.pop(0)
        if prior is None:
            del sys.modules[proxy.__name__]
        else:
            sys.modules[proxy.__name__] = prior


def _rear(pose):
    t = np.eye(4)
    t[:2, :2] = rot(pose[2])
    t[:2, 3] = np.asarray(pose[:2]) - ARM * unit(pose[2])
    return t


def _target(row, current, mode):
    # Recorded plan = cumulative displacement from the recorded rear axle,
    # [right, forward] in metres. Never add the sensor extrinsic translation.
    p = np.asarray(row['plan'], float)
    if p.shape != (6, 2) or not np.isfinite(p).all():
        raise ValueError('six finite waypoints expected')
    local = np.column_stack((p[:, 1], -p[:, 0]))
    if mode == 'local':
        return local
    old = _rear(row['actors']['ego'])
    points = local @ old[:2, :2].T + old[:2, 3]
    new = (points - current[:2, 3]) @ current[:2, :2]
    if not np.allclose(new @ current[:2, :2].T + current[:2, 3],
                       points, atol=1e-9, rtol=0):
        raise ArithmeticError('world target changed')
    return new


def simulate(sc, rows, mode):
    if mode not in ('world', 'local'):
        raise ValueError(mode)
    keys = [r['raw'] for r in rows if 'plan' in r and r['raw'] >= 10]
    if (not keys or keys != list(range(10, keys[-1] + 1, 5)) or
            any(r['raw'] != i for i, r in enumerate(rows))):
        raise ValueError('expected contiguous history and 2 Hz plans from raw010')
    out = [dict(ego=list(r['actors']['ego']), speed=r['speed'], applied=None)
           for r in rows[:11]]
    pose, speed = out[-1]['ego'], out[-1]['speed']
    steering = accel = 0.
    # Follow the rear axle, the same reference point used by run.Tracker.
    # The upstream solver supports this via a zero tracked-center offset.
    car = SimpleNamespace(max_steering=np.degrees(.40), FRONT_WHEELBASE=WB,
                          REAR_WHEELBASE=0., transform=_rear(pose),
                          speed=speed, steering=0.)
    clock = SimpleNamespace(step_size=20000, current_timestamp=0, key_step=True)
    agent = _policy()(clock, dict(smooth=False, max_acceleration=3.,
                                 trajectory_dt=.5, control_dt=.1))
    agent.reset(car, 0, None, None)
    # Remove only the CPU clock cutoff for deterministic offline comparisons.
    agent._solver_params = replace(agent._solver_params, max_solve_time=None)
    if agent._solver_params.max_ilqr_iterations != 100:
        raise RuntimeError('unexpected solver iteration limit')
    for i in range(10, keys[-1] + 5):
        dt = float(sc.t[i + 1] - sc.t[i])
        if abs(dt - .1) > .005:
            raise ValueError('unexpected world step')
        # Quantize only the scheduler (jitter must not skip a control update).
        # The physical integration below always uses the scene timestamps.
        clock.current_timestamp = (i - 10) * 100000
        clock.key_step = i % 5 == 0
        car.speed, car.steering, car.transform = speed, steering / .4, _rear(pose)
        if clock.key_step:
            plan = _target(rows[i], car.transform, mode)
        turn, pedal = agent.act(plan)
        if (not np.isfinite([turn, pedal]).all() or
                len(agent._cached_waypoints) != 30 - i % 5):
            raise ArithmeticError('invalid solve or skipped control')
        # Apply run.Tracker actuator limits and world.advance from the same state.
        steering = float(np.clip(turn * .4, max(-.4, steering - .35 * dt),
                                 min(.4, steering + .35 * dt)))
        accel = float(np.clip(pedal * 3., max(-6., accel - 6. * dt),
                              min(2.5, accel + 6. * dt)))
        out[-1]['applied'] = dict(accel=accel, steer=steering)
        pose, speed, _ = advance(pose, speed, accel, steering, dt)
        out.append(dict(ego=pose, speed=speed, applied=None))
    return out


if __name__ == '__main__':
    from world import Scene
    scene = Scene()
    print(references(), flush=True)
    for label in ('base', 'L1'):
        history = read(J / 'work/sd_live_native' / label / 'rollout.json')['states']
        for kind in ('local', 'world'):
            samples = simulate(scene, history, kind)
            assert len(samples) == 56 and samples[-1]['applied'] is None
            assert all(s['applied'] is None for s in samples[:10])
            for i in range(10, len(samples) - 1):
                s = samples[i]
                y, v, _ = advance(s['ego'], s['speed'], **s['applied'],
                                  dt=scene.t[i + 1] - scene.t[i])
                assert y == samples[i + 1]['ego'] and v == samples[i + 1]['speed']
            print(label, kind, samples[10]['applied'], samples[-1]['speed'],
                  scene.lane(samples[-1]['ego']), flush=True)
