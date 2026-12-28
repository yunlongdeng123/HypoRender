"""B3 actor admission for B0. Install after position_lr.install(tr,out) only.

Fresh test_R and formal_R create their own actor_quota.json at first growth.
Pass quota_path=<that file> on every continuation, including SH, cold replay and
extensions. origin means the parent training stream ('engineering' or 'formal').
Keep actor_budget.jsonl from the parent stage alongside its native checkpoint.
No checkpoint schema, process settings or learning-rate changes.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

INITIAL = 672078
CAP = 997952
FIRST = 600
SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ORIGINS = {'engineering': 'test_R', 'formal': 'formal_R'}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def _publish(path, data):
    """No overwrites, including races. The training SSD supports hard links."""
    temp = path.with_name('.' + path.name + '.' + str(os.getpid()))
    with temp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temp.chmod(0o444)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def _load(path):
    assert path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o222 == 0
    return path.read_bytes()


def _append(path, event):
    with path.open('ab') as f:
        f.write(_encode(event))
        f.flush()
        os.fsync(f.fileno())


def _readlog(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def _parent_log(out, fallback):
    # Current 5K launcher uses request.json, extension uses request_z.json.
    for file, key in (('request_z.json', 'parent'), ('request.json', 'anchor')):
        path = out / file
        if path.exists():
            anchor = json.loads(path.read_bytes()).get(key)
            if anchor and str(anchor) != 'None':
                stage = Path(anchor).parent
                if stage.name == 'rolling':
                    stage = stage.parent
                return stage / 'actor_budget.jsonl'
    return fallback


def _array(x):
    return x.detach().reshape(-1).cpu().numpy().copy()


def _ints(a):
    return np.asarray(a, dtype=np.int64)


def _hash(a):
    return _digest(np.asarray(a, dtype='<i8').tobytes())


def _counts(tags, ids):
    n = np.bincount(tags, minlength=max(ids) + 1)[ids]
    assert n.sum() == len(tags)
    return n


def _state(model):
    uid = _array(model.research_uid)
    tags = _array(model._actor_id)
    born = _array(model.abc_birth)
    roots = _array(model._sgcm_lineage_ids)
    assert len(uid) == len(tags) == len(born) == len(roots) == len(model.get_xyz)
    assert (uid[1:] > uid[:-1]).all() and uid[0] >= 0 and uid[-1] < model.research_next_uid
    return dict(n=len(uid), next_uid=int(model.research_next_uid), generation=int(model.research_generation),
                uid=_hash(uid), actor=_hash(tags), birth=_hash(born), lineage=_hash(roots))


def credit(delta, split):
    # Binary split can add at most one net row per removed parent. Count no vetoed
    # proposals and never spend extra prune requests on replacements or incumbents.
    return np.maximum(0, _ints(delta) - _ints(split))


def ceilings(seed, first_q):
    seed, q = _ints(seed), _ints(first_q)
    assert len(q) == len(seed) and np.all(seed > 0) and np.all(q >= 0)
    assert int(seed.sum()) == INITIAL and CAP >= INITIAL
    w = np.sqrt(q / seed)
    share = w / w.sum() if w.sum() else np.full(len(q), 1. / len(q))
    return np.ceil((CAP - INITIAL) * (1. / len(seed) + share)).astype(np.int64)


def choose(uid, tags, start, grad, denom, parent_tags, ids, drop):
    """Return live row mask. Only surviving fresh clones may be removed."""
    off = uid - start
    fresh = (off >= 0) & (off < len(grad))
    assert np.array_equal(tags[fresh], parent_tags[off[fresh]])
    assert len(grad) == len(denom) == len(parent_tags)
    assert np.isfinite(grad).all() and (denom > 0).all() and (drop >= 0).all()
    out = np.zeros(len(uid), bool)
    for actor, n in zip(ids, drop):
        if not n:
            continue
        rows = np.flatnonzero(fresh & (tags == actor))
        assert len(rows) >= n
        k = off[rows]
        # Descending mean gradient, descending observation count, smaller UID.
        order = np.lexsort((k, -denom[k], -grad[k]))
        out[rows[order[-n:]]] = True
    assert not (out & ~fresh).any() and out.sum() == drop.sum()
    return out


def _scope(out, origin, path):
    assert origin in ORIGINS
    root = ORIGINS[origin]
    assert path.name == 'actor_quota.json' and path.parent.name == root
    if out.name in ('test_R', 'formal_R', 'test_SH', 'formal_SH', 'replay'):
        assert path.parent.parent == out.parent
        assert origin == ('engineering' if out.name in ('test_R', 'test_SH', 'replay') else 'formal')
    else:
        assert origin == 'formal'  # extension tests also resume formal checkpoints
    return dict(schema='vehicle_quota.v1', origin=origin, first_stage=str(path.parent),
                source=SOURCE, initial=INITIAL, cap=CAP, step=FIRST)


def _resume(data, side, scope, ids, prior, step, state):
    assert step > FIRST and data['scope'] == scope and data['actors'] == ids
    assert data['ceilings'] == ceilings(data['seed'], data['q']).tolist()
    assert data['q'] == credit(_ints(data['native_before_cap']) - data['seed'], data['split']).tolist()
    digest = _digest(_encode(data))
    assert digest == side
    rows = [x for x in _readlog(prior) if x['step'] < step]
    assert rows and all(x['quota_sha256'] == side for x in rows)
    assert rows[-1]['state'] == state, 'UID / owner / lineage mismatch on B3 restore'
    if step == FIRST + 1:
        assert data['first_state'] == state
    return digest


def install(tr, out, *, origin, quota_path=None, parent_log=None):
    """Only modify this process's dynamic actor method and wrap the B0 observer.

    parent_log defaults to the anchor directory in the stage request. Supply it
    explicitly if resuming from a relocated checkpoint without a request file.
    """
    if not __debug__:
        raise RuntimeError('B3 requires invariant checks')
    import torch
    out = Path(out).resolve()
    path = Path(quota_path).absolute() if quota_path is not None else out/'actor_quota.json'
    scope = _scope(out, origin, path)
    log = out/'actor_budget.jsonl'
    cls = tr.ResearchActors
    base = tr.native.densify
    native = cls.densify_and_prune
    assert base.__name__ == 'observe' and getattr(cls.update_learning_rate, '_hooked', False)
    assert not getattr(native, '_b3', False)
    assert not getattr(getattr(cls, 'canonicalize', None), 'local_scale', False)
    saved = None
    digest = None
    if quota_path is None:
        assert out.name == ORIGINS[origin] and not path.exists()
    else:
        raw = _load(path)
        saved = json.loads(raw)
        digest = _digest(raw)
        assert saved['scope'] == scope
    first_call = True
    frame = None

    def filtered(model, threshold, *rest):
        nonlocal saved
        assert frame is not None and frame['model'] is model
        ids, step = frame['ids'], frame['step']
        assert model.surgery is None and model.no_time_split and not model.t_grad
        assert model.abc_step == step and len(rest) == 4
        assert abs(float(threshold) - .000085) < 1.e-12
        assert float(rest[0]) == .005 and model.percent_dense == .01
        extent = rest[1]
        start, rejected = int(model.research_next_uid), int(model.abc_rejected_births)
        tags = _array(model._actor_id)
        before = _counts(tags, ids)
        # These are the same normalized confidence-gated accumulators that B0
        # reads after the current training view and before they are reset.
        g = (model.xyz_gradient_accum / model.denom.clamp_min(1)).flatten()
        high = g >= threshold
        factor = (model.get_xyz.norm(dim=1)*extent-1).clamp_min(1)
        assert bool((factor == 1).all())
        div = high & (model.get_scaling.amax(1) > model.percent_dense*extent*(factor/extent))
        clone = high & ~div
        grad, den = _array(g[clone]), _array(model.denom.flatten()[clone])
        parent_tags = tags[_array(clone)]
        split = _counts(tags[_array(div)], ids)
        if saved is None:
            assert step == FIRST and start == INITIAL and np.array_equal(_array(model.research_uid), np.arange(INITIAL))
        result = native(model, threshold, *rest)
        assert int(model.research_next_uid) == start + len(grad) + 2*int(split.sum())
        uid, tags_now = _array(model.research_uid), _array(model._actor_id)
        pre = _counts(tags_now, ids)
        q = credit(pre - before, split)
        survivors = _counts(tags_now[(uid >= start) & (uid < start + len(grad))], ids)
        assert (q <= survivors).all()
        if saved is None:
            saved = dict(scope=scope, actors=ids, seed=before.tolist(), seed_tags_sha256=_hash(tags),
                         q=q.tolist(), split=split.tolist(), native_before_cap=pre.tolist(),
                         ceilings=ceilings(before,q).tolist())
        assert ids == saved['actors']
        excess = np.maximum(pre - saved['seed'] - _ints(saved['ceilings']), 0)
        drop = np.minimum(q, excess)
        reject = choose(uid, tags_now, start, grad, den, parent_tags, ids, drop)
        if reject.any():
            assert (_array(model.abc_birth)[reject] == step).all()
            model.prune_points(torch.from_numpy(reject).to(model.research_uid.device))
            assert np.array_equal(_array(model.research_uid), uid[~reject])
            assert np.array_equal(_array(model._actor_id), tags_now[~reject])
        frame['row'] = dict(step=step, kind='event', start_uid=start, first_split_uid=start + len(grad),
            before=before.tolist(), split=split.tolist(), proposed_clone=_counts(parent_tags,ids).tolist(),
            native_clone=survivors.tolist(), confidence_veto=int(model.abc_rejected_births)-rejected,
            native_before_cap=pre.tolist(), credit=q.tolist(), refused=drop.tolist(),
            refused_uid_sha256=_hash(uid[reject]), before_global=(pre-drop).tolist(),
            protected_excess=(excess-drop).tolist())
        return result

    def by_actor(model, args, step, screen, visible, radii, extent, dynamic=False):
        nonlocal first_call, digest, frame
        if not dynamic:
            return base(model,args,step,screen,visible,radii,extent,dynamic)
        assert isinstance(model,cls) and frame is None
        assert (args.dynamic_densify_until_num_points, args.densify_from_iter,
                args.densification_interval, args.dynamic_densify_until_iter) == (CAP,500,100,15000)
        assert args.ablation_spatial and args.ablation_densify_confidence == .55
        n = len(model.get_xyz)
        assert n <= CAP
        due = 500 < step < 15000 and step % 100 == 0 and n < CAP
        if first_call or due:
            ids = list(map(int,args.dynamic_actor_ids))
        if first_call:
            if saved is not None:
                src = Path(parent_log) if parent_log else _parent_log(out, path.parent/'actor_budget.jsonl')
                state = _state(model)
                _resume(saved, digest, scope, ids, src, step, state)
                _append(log,dict(kind='resume',step=step-1,state=state,quota_sha256=digest,parent_log=str(src)))
            else:
                assert 1 <= step <= FIRST and n == INITIAL
            first_call = False
        if due:
            frame = dict(model=model,ids=ids,step=step)
        try:
            changed = base(model,args,step,screen,visible,radii,extent,dynamic)
            assert bool(changed) == due and len(model.get_xyz) <= CAP
            if due:
                row = frame['row']
                state = _state(model)
                if digest is None:
                    assert step == FIRST and saved is not None
                    saved['first_state'] = state
                    raw = _encode(saved)
                    _publish(path,raw)
                    digest = _digest(raw)
                final = _counts(_array(model._actor_id),ids)
                global_drop = _ints(row['before_global'])-final
                assert np.all(global_drop>=0)
                assert global_drop.sum() == max(0,sum(row['before_global'])-CAP)
                row.update(state=state,after=final.tolist(),global_pruned=global_drop.tolist(),
                           quota_sha256=digest,free=CAP-state['n'])
                _append(log,row)
            return changed
        finally:
            frame = None

    filtered._b3 = True
    cls.densify_and_prune = filtered
    tr.native.densify = by_actor
