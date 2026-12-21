"""Continue the accepted 692 checkpoint without changing the training method."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from launch import manifest
from network import Bank, B, packet, render
from train import digest, draw, evaluate, restore, save, step_once, write

ROOT = B / 'continuation'
SOURCE_RUN = B / 'runs/1797853824313258072'
STAGES = (5000, 10000, 20000, 35000)
BOOT = Path('/proc/sys/kernel/random/boot_id')
SAMPLES = (115, 120, 123, 124, 125, 126, 127, 129, 130)


def read(path):
    return json.loads(path.read_bytes())


def checkpoint(path, binding):
    metadata = read(path.with_suffix('.json'))
    if not (metadata['phase'] == 'formal' and metadata['binding'] == binding
            and path.stat().st_size == metadata['bytes'] and digest(path) == metadata['sha']):
        raise ValueError(f'Invalid checkpoint {path}')
    return metadata


def check_start():
    cpu = read(B / 'cpu.json')
    original = read(SOURCE_RUN / 'passed.json')
    formal = read(SOURCE_RUN / 'formal.json')
    key = manifest()['binding']
    assert cpu['verified'] and key == cpu['binding'] == original['binding'] == formal['binding']
    assert original['smoke']['seconds'] >= 600 and original['cold_updates'] == 12
    source = SOURCE_RUN / formal['run'] / 'final.pt'
    assert checkpoint(source, key)['step'] == formal['stats']['steps'] == 5000
    script = digest(Path(__file__))
    return key, source, script


def reopen(path, key):
    model = Bank().cuda()
    optimizer = model.optimizer()
    step, elapsed = restore(path, model, optimizer, key, 'formal')
    return model, optimizer, step, elapsed


@torch.no_grad()
def boundary(model, folder):
    rows = []
    for raw in SAMPLES:
        for camera in (0, 1, 2):
            data = packet(raw, camera, device='cuda', evaluation=True)
            _, _, mass, _ = render(model, data)
            _, _, removed, _ = render(model, data, delete=True)
            assert torch.isfinite(mass).all() and mass.min().item() >= -1.e-6
            assert removed.abs().max().item() == 0
            valid = data['valid']
            mask = data['mask'] & valid
            inside_guard = data['guard'] & valid
            edge = torch.zeros_like(mask)
            edge[:, :8] = True
            edge[:, -8:] = True
            total = float(mass.sum())
            off_guard = float(mass[~data['guard']].sum())
            rows.append(dict(raw=raw, camera=camera, split='val' if raw % 5 == 4 else 'train',
                mask_pixels=int(mask.sum()), guard_pixels=int(inside_guard.sum()),
                target_mass=total, mass_off_guard=off_guard, spill=off_guard/max(total,.01),
                valid_mass_off_guard=float(mass[valid & ~inside_guard].sum()),
                invalid_border_mass=float(mass[~valid].sum()), side_8px_mass=float(mass[edge].sum()),
                mean_visible=float(mass[mask].mean()) if mask.any() else None))
    write(folder / 'boundary.json', rows)


def probe(key, source, signature):
    parent = ROOT / 'probe'
    done = parent / 'passed.json'
    if done.exists():
        stamped = read(done)
        assert stamped['source'] == checkpoint(source, key)['sha']
        assert stamped['runner'] == signature and stamped['binding'] == key
        return
    attempt = parent / str(time.time_ns())
    attempt.mkdir(parents=True)
    model, optimizer, step, elapsed = reopen(source, key)
    assert step == 5000
    baseline = ROOT / 'baseline'
    baseline.mkdir(exist_ok=True)
    boundary(model, baseline)
    c = attempt / 'resume.pt'
    with torch.no_grad():
        before = evaluate(model, attempt, 'four')
    reference = read(source.parent / 'four.json')
    assert len(before) == len(reference) == 12
    eval_delta = max(abs(a['mae'] - b['mae']) for a, b in zip(before, reference))
    assert all((a['raw'],a['camera']) == (b['raw'],b['camera']) for a,b in zip(before,reference))
    assert eval_delta < 1.e-5
    first = step_once(model, optimizer, step+1, 'cuda')
    save(c, model, optimizer, step+1, key, 'formal', elapsed)
    straight = [step_once(model, optimizer, j, 'cuda') for j in range(step+2, step+13)]
    del model, optimizer
    model, optimizer, at, _ = reopen(c, key)
    assert at == step+1
    cold = [step_once(model, optimizer, j, 'cuda') for j in range(step+2, step+13)]
    assert all((a['raw'],a['cam'],a['ped_pixels']) == (b['raw'],b['cam'],b['ped_pixels'])
               for a,b in zip(straight,cold))
    error = max(abs((a[k] or 0)-(b[k] or 0)) for a,b in zip(straight,cold) for k in ('background','person'))
    assert error < .002
    write(done, dict(binding=key, runner=signature, source=checkpoint(source,key)['sha'],
        initial=5000, branch_updates=12, cold_updates=11, eval_mae_max_delta=eval_delta,
        loss_max_delta=error, first=first, engineering_only=True))


def read_trace(attempt, seed_step, last_step):
    prefix = read(attempt / 'prefix.json')
    if (attempt / 'trace.jsonl').is_file():
        for line in (attempt / 'trace.jsonl').read_text().splitlines():
            if seed_step + len(prefix) == last_step:
                break
            prefix.append(json.loads(line))
    assert [r['step'] for r in prefix] == list(range(seed_step + 1, last_step + 1))
    assert all((r['raw'],r['cam']) == draw(r['step']) and math.isfinite(r['norm']) for r in prefix)
    return prefix


def stage_run(source, start, goal, key, signature):
    folder = ROOT / str(goal)
    folder.mkdir(exist_ok=True)
    if (folder / 'ready.json').exists():
        card = read(folder / 'ready.json')
        end = checkpoint(folder / 'final.pt', key)
        assert end['step'] == goal and card['sha'] == end['sha'] and card['runner'] == signature
        assert card['from_sha'] == checkpoint(source, key)['sha']
        return folder / 'final.pt'
    seed = checkpoint(source, key)
    assert seed['step'] == start
    candidates = [(start, source, [])]
    for old in folder.glob('attempt-*'):
        stamp = read(old / 'stamp.json') if (old / 'stamp.json').exists() else {}
        if stamp.get('from_sha') != seed['sha'] or stamp.get('runner') != signature:
            continue
        for path in old.glob('*.pt'):
            try:
                saved = checkpoint(path, key)
                n = saved['step']
                assert start < n <= goal
                candidates.append((n, path, read_trace(old, start, n)))
            except (AssertionError, OSError, ValueError, KeyError):
                continue
    if (folder / 'final.json').is_file() and (folder / 'final.pt').is_file():
        try:
            data = checkpoint(folder / 'final.pt', key)
            assert data['step'] == goal
        except (AssertionError, OSError, ValueError, KeyError):
            pass
        # An interrupted evaluation already has a matching final in its attempt.
    resume, path, prefix = max(candidates, key=lambda candidate:candidate[0])
    attempt = folder / ('attempt-' + str(time.time_ns()))
    attempt.mkdir()
    write(attempt / 'stamp.json', dict(binding=key, runner=signature, from_sha=seed['sha'],
                                      checkpoint=str(path.relative_to(B)), at=resume))
    write(attempt / 'prefix.json', prefix)
    model, optimizer, step, elapsed = reopen(path, key)
    assert step == resume
    print(f'TRAIN {start} -> {goal}, restoring {resume}', flush=True)
    with (attempt / 'trace.jsonl').open('x') as trace:
        for n in range(step+1, goal+1):
            event0 = torch.cuda.Event(enable_timing=True)
            event1 = torch.cuda.Event(enable_timing=True)
            event0.record()
            row = step_once(model,optimizer,n,'cuda')
            event1.record()
            event1.synchronize()
            ms = event0.elapsed_time(event1)
            elapsed += ms / 1000
            row.update(cuda_ms=ms,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            trace.write(json.dumps(row,allow_nan=False)+'\n')
            trace.flush()
            if n % 200 == 0 and n < goal:
                save(attempt / f'rolling_{n//200%2}.pt', model,optimizer,n,key,'formal',elapsed)
            if n % 500 == 0:
                print(f'{n}/{goal} bg={row["background"]:.5f} peak={row["peak_mib"]:.1f} MiB', flush=True)
    save(attempt / 'final.pt',model,optimizer,goal,key,'formal',elapsed)
    true_trace = read_trace(attempt, start, goal)
    assert len(true_trace) == goal-start
    for label,count in [('four',12),('handoff',12),('clip',51),('validation',117)]:
        rows = evaluate(model,folder,label)
        assert len(rows) == count
        if label != 'validation':
            from PIL import Image
            for row in rows:
                with Image.open(folder / row['comparison']) as image:
                    assert image.size == (1440,320)
                    image.verify()
    boundary(model,folder)
    write(folder / 'training.json', dict(initial=start, final=goal, replayed_prefix=len(prefix),
        cuda_seconds=sum(r['cuda_ms'] for r in true_trace)/1000,
        person_updates=sum(r['ped_norm']>0 for r in true_trace),
        peak_mib=max(r['peak_mib'] for r in true_trace), boot=BOOT.read_text().strip()))
    for suffix in ('pt','json'):
        os.link(attempt/f'final.{suffix}',folder/f'.final-{attempt.name}.{suffix}')
        os.replace(folder/f'.final-{attempt.name}.{suffix}',folder/f'final.{suffix}')
    end = checkpoint(folder / 'final.pt', key)
    paths = sorted([*folder.glob('*.png'), *(folder/f'{key}.json' for key in
                   ['four','handoff','clip','validation','boundary','training','final'])])
    write(folder / 'ready.json', dict(step=goal, from_step=start, from_sha=seed['sha'],
        sha=end['sha'], binding=key, runner=signature, trace=str(attempt.relative_to(B)),
        files={p.name:digest(p) for p in paths}))
    print(f'READY {goal} {end["sha"]}', flush=True)
    return folder / 'final.pt'


def main():
    key, source, signature = check_start()
    if sys.argv[1:] == ['--check']:
        print('verified source 5000', key, signature, flush=True)
        return
    assert sys.argv[1:] == ['--execute'] and torch.cuda.is_available()
    torch.set_num_threads(2)
    ordered = list(zip(STAGES, STAGES[1:]))
    probe(key, source, signature)
    for start, goal in ordered:
        source = stage_run(source, start, goal, key, signature)


if __name__ == '__main__':
    main()
