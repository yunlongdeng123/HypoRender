"""B6. Install AFTER position_lr in each training process, including replay and extensions.
Only the dynamic point budget argument changes. No mutable schedule or new checkpoint state.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

INITIAL = 672078
FINAL = 997952
STARTS = (1, 5001, 10001, 12501)
EIGHTHS = (4, 6, 7, 8)


def cap(step):
    """Floor cumulative new capacity, never a fraction of the entire model."""
    if step < 1:
        raise ValueError('Training steps start at 1')
    stage = sum(step >= s for s in STARTS) - 1
    return INITIAL + (FINAL - INITIAL) * EIGHTHS[stage] // 8


def is_open(step, count):
    return step < 15000 and count < cap(step)


def event_due(step, count):
    return is_open(step, count) and step > 500 and step % 100 == 0


class _Budget:
    """Call-local view. The archival OmegaConf and optimizer always see their original args."""
    __slots__ = ('source', 'dynamic_densify_until_num_points')

    def __init__(self, args, step):
        self.source = args
        self.dynamic_densify_until_num_points = cap(step)

    def __getattr__(self, name):
        return getattr(self.source, name)


def _array(x):
    return x.detach().reshape(-1).cpu().numpy().copy()


def _digest(uid):
    return hashlib.sha256(uid.astype('<i8', copy=False).tobytes()).hexdigest()


def _counts(tags, actors):
    bins = np.bincount(tags, minlength=max(actors) + 1)
    rows = bins[actors].tolist()
    assert sum(rows) == len(tags)
    return rows


def _event(call, model, args, step, row):
    # The two native prune calls retire split parents and then low-alpha/oversize rows.
    # The optional third call enforces the global stable opacity cap. Observe masks only.
    assert 'prune_points' not in vars(model) and model.surgery is None
    assert model.no_time_split and not model.t_grad and model.abc_step == step
    before = row['before']
    start = int(model.research_next_uid)
    rejected = int(model.abc_rejected_births)
    actors = list(map(int, args.dynamic_actor_ids))
    prune = model.prune_points
    calls, raw = [], {}
    # Native add_densification_stats updates these in place before the first append
    # replaces both arrays. Holding references preserves the actual event denominator.
    den, acc = model.denom, model.xyz_gradient_accum

    def observe(mask):
        if not calls:
            raw.update(uid=_array(model.research_uid), owner=_array(model._actor_id),
                       birth=_array(model.abc_birth))
        elif len(calls) == 2:
            raw['alpha'] = _array(model.get_opacity)
        calls.append(_array(mask))
        return prune(mask)

    model.prune_points = observe
    try:
        changed = call()
    finally:
        del model.prune_points
    assert changed and len(calls) in (2, 3)
    uid, owner, birth = raw['uid'], raw['owner'], raw['birth']
    end = int(model.research_next_uid)
    assert len(uid) == before + end - start == len(owner) == len(birth)
    assert (uid[1:] > uid[:-1]).all() and (uid[:before] < start).all()
    assert np.array_equal(uid[before:], np.arange(start, end))
    assert (birth[:before] < step).all() and (birth[before:] == step).all()
    assert not calls[0][before:].any()
    split = int(calls[0].sum())
    boundary = end - 2 * split
    assert boundary >= start
    rows = np.arange(len(uid))
    reasons = ('split_parent', 'native_prune', 'capacity_prune')
    dropped = {}
    for reason, mask in zip(reasons, calls):
        assert mask.dtype == np.bool_ and mask.shape == rows.shape
        if reason == 'capacity_prune':
            scores = raw['alpha']
            assert len(rows) > row['cap'] and mask.sum() == len(rows) - row['cap']
            assert len(scores) == len(rows) and np.isfinite(scores).all()
            lo, hi = scores[mask].max(), scores[~mask].min()
            from prune_proxy import summarize
            row['prune_proxy'] = summarize(row, uid[rows], owner[rows], birth[rows], scores, mask, actors, start)
            assert lo <= hi
            if lo == hi:
                assert np.flatnonzero(mask & (scores == lo))[-1] < np.flatnonzero(~mask & (scores == hi))[0]
        dropped[reason] = rows[mask]
        rows = rows[~mask]
    kept = _array(model.research_uid)
    assert np.array_equal(kept, uid[rows]) and len(kept) <= row['cap']
    assert np.array_equal(_array(model._actor_id), owner[rows])
    assert np.array_equal(_array(model.abc_birth), birth[rows])
    assert not model.denom.count_nonzero().item() and not model.xyz_gradient_accum.count_nonzero().item()
    # Distinguish proposed child rows from retained children and displacement of old rows.
    def describe(ids):
        group = uid[ids]
        tags = owner[ids]
        return dict(old=_counts(tags[group < start], actors),
                    clone=_counts(tags[(group >= start) & (group < boundary)], actors),
                    split_children=_counts(tags[group >= boundary], actors))

    for key in reasons:
        dropped.setdefault(key, rows[:0])
    times, sizes = np.unique(birth[rows], return_counts=True)
    threshold = args.densify_grad_threshold * .5
    high = _array(acc / den.clamp_min(1) >= threshold)
    assert int(high.sum()) == boundary - start + split
    row.update(actors=['a'+str(i-1) for i in actors],
               uid_before=_digest(uid[:before]), uid_after=_digest(kept),
               next_uid_before=start, next_uid_after=end, first_split_uid=boundary,
               qualified=_counts(owner[:before][high], actors),
               contributing=int(den.count_nonzero().item()), denominator=int(den.long().sum().item()),
               proposed=describe(np.arange(before, len(uid))),
               pruned={key:describe(ids) for key, ids in dropped.items()}, retained=describe(rows),
               surviving_new=int((kept >= start).sum()), surviving_by_birth=dict(zip(times.tolist(), sizes.tolist())),
               confidence_rejected=int(model.abc_rejected_births)-rejected)
    return changed


def install(tr, out):
    """Use the existing B0 observer and preserve the exact native densify call."""
    if not __debug__:
        raise RuntimeError('Assertions required')
    base = tr.native.densify
    assert getattr(tr.ResearchActors.update_learning_rate, '_hooked', False)
    assert base.__name__ == 'observe' and not getattr(base, '_staged', False)
    path = Path(out) / 'capacity.jsonl'
    first = True

    def staged(model, args, step, screen, visible, radii, extent, dynamic=False):
        nonlocal first
        if not dynamic:
            return base(model, args, step, screen, visible, radii, extent, dynamic)
        assert isinstance(model, tr.ResearchActors)
        assert args.dynamic_densify_until_num_points == FINAL
        assert (args.densify_from_iter, args.densification_interval, args.dynamic_densify_until_iter) == (500, 100, 15000)
        n = len(model.get_xyz)
        assert n <= cap(step) and (step != 1 or n == INITIAL)
        def call():
            return base(model, _Budget(args, step), step, screen, visible, radii, extent, dynamic)
        event = event_due(step, n)
        report = first or step in STARTS or (step <= 15000 and step % 100 == 0)
        if report:
            row = dict(step=step, cap=cap(step), before=n, collecting=is_open(step, n), event=event)
        changed = _event(call, model, args, step, row) if event else call()
        assert bool(changed) == event and len(model.get_xyz) <= cap(step)
        if report:
            row.update(after=len(model.get_xyz), next_uid=int(model.research_next_uid),
                       denom_after=int(model.denom.long().sum().item()))
            with path.open('a') as f:
                f.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        first = False
        return changed

    staged._staged = True
    tr.native.densify = staged
