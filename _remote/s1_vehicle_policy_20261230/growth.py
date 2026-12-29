"""Scene 065 dynamic refinement. The native checkpoint owns all mutable evidence."""
from pathlib import Path
import hashlib
import json
import numpy as np
import observations

SWITCH = 500
MIN_RAWS = 2
MIN_OBSERVATIONS = 2
CORE = 8
METHOD = "B6-guarded"
HERE = Path(__file__).resolve().parent


def source_pins():
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("growth.py", "observations.py", "observations.json")}


def allocate(owner, uid, avg, count, split, actors, distinct, threshold, room):
    """Select at most one net new row per admitted parent, before random splitting.

    Reserve up to eight existing rows per vehicle from replacement by splits.
    Clones never retire parents. Native opacity, size and confidence filters stay active.
    """
    if room < 0 or threshold <= 0 or len(actors) != len(distinct):
        raise ValueError("Invalid budget or threshold")
    if not all(x.shape == owner.shape for x in (uid, avg, count, split)):
        raise ValueError("Mismatched point arrays")
    if not np.isfinite(avg).all() or not np.isfinite(count).all() or (count < 0).any():
        raise ValueError("Invalid observation statistics")
    if len(uid) and not (uid[1:] > uid[:-1]).all():
        raise ValueError("Native UID order changed")
    index = np.asarray(actors, dtype=np.int64)
    def by_vehicle(mask):
        n = np.bincount(owner[mask], minlength=int(index.max())+1)[index]
        if int(n.sum()) != int(mask.sum()):
            raise ValueError("Unknown vehicle")
        return n
    population = by_vehicle(np.ones(len(uid), dtype=bool))
    ready = np.zeros(int(index.max())+1, dtype=bool)
    ready[index] = np.asarray(distinct) >= MIN_RAWS
    raw = avg >= threshold
    repeated = raw & (count >= MIN_OBSERVATIONS)
    eligible = repeated & ready[owner]
    ids = np.flatnonzero(eligible)
    # Shrink noisy short-window averages toward zero by two observations.
    # Equal scores prefer the more frequently seen point, then its stable UID.
    support = count[ids].astype(np.float64)
    score = avg[ids] * support / (support + MIN_OBSERVATIONS)
    ranked = ids[np.lexsort((uid[ids], -support, -score))]
    allowed = np.ones(len(ranked), dtype=bool)
    for key, n in zip(index, population):
        positions = np.flatnonzero(split[ranked] & (owner[ranked] == key))
        allowed[positions[max(0, int(n)-CORE):]] = False
    ranked = ranked[allowed]
    selected = np.zeros(len(owner), dtype=bool)
    # One supported proposal for each vehicle when possible. Redistribute
    # all spare slots to the strongest remaining points across the scene.
    if len(ranked) > room:
        _, first = np.unique(owner[ranked], return_index=True)
        leaders = ranked[np.sort(first)]
        selected[leaders[:room]] = True
        remaining = room - int(selected.sum())
        if remaining:
            selected[ranked[~selected[ranked]][:remaining]] = True
    else:
        selected[ranked] = True
    proposed = by_vehicle(selected)
    splitting = by_vehicle(selected & split)
    assert int(proposed.sum()) <= room
    assert np.all(splitting <= np.maximum(0, population-CORE))
    report = dict(room=int(room), threshold=float(threshold), distinct_raw=list(map(int, distinct)),
                  raw_qualified=by_vehicle(raw).tolist(), repeated=by_vehicle(repeated).tolist(),
                  eligible=by_vehicle(eligible).tolist(), split_deferred=int((~allowed).sum()),
                  selected=proposed.tolist(), split=splitting.tolist(),
                  admitted_uid_sha256=hashlib.sha256(uid[selected].astype("<i8").tobytes()).hexdigest())
    return selected, report


def as_array(x):
    return x.detach().reshape(-1).cpu().numpy()


def install(tr, out):
    """Wrap only the training child. No cached observation prefix is needed on resume."""
    import torch
    import staged
    obs = observations.load()
    base = tr.native.densify
    grid = tr._timing_rgb
    assert base._uid_ledger and base._staged and grid.first == SWITCH
    assert Path(staged.__file__).resolve().parent == HERE
    assert Path(observations.__file__).resolve().parent == HERE
    pins = source_pins()
    assert pins["observations.json"] == obs.sha256
    assert not getattr(base, "_guarded", False)
    path = Path(out) / "growth_binding.json"
    binding = dict(method=METHOD, sources=pins, draws=obs.draw_sha256)
    if path.exists():
        if json.loads(path.read_bytes()) != binding:
            raise ValueError("Growth policy binding changed")
    else:
        with path.open("x") as f:
            json.dump(binding, f, sort_keys=True)

    def refined(model, args, step, screen, visible, radii, extent, dynamic=False):
        if not dynamic:
            return base(model, args, step, screen, visible, radii, extent, dynamic)
        camera = model.abc_camera
        obs.check(step, int(camera.raw), camera.camera_name)
        before = len(model.get_xyz)
        if step < SWITCH or not staged.is_open(step, before):
            return base(model, args, step, screen, visible, radii, extent, True)
        assert not torch.is_grad_enabled()
        current, _, hi, stats = grid.pending
        assert current == step and hi.shape == (before, 2)
        if step == SWITCH:
            # Low-resolution optimization survives. Only evidence for dynamic
            # topology starts afresh, before the first high-resolution sample.
            stats["warmup_observations"] = int(model.denom.sum().item())
            model.xyz_gradient_accum.zero_()
            model.t_gradient_accum.zero_()
            model.denom.zero_()
            model.max_radii2D.zero_()
        # The native confidence filter applies after this intersection. Count
        # actual 960 RGB screen gradients, never camera opportunities alone.
        supported = visible & (hi != 0).any(dim=1) & torch.isfinite(hi).all(dim=1)
        if not staged.event_due(step, before):
            return base(model, args, step, screen, supported, radii, extent, True)

        # At the first event no reset occurred at the preceding interval.
        start = SWITCH if step == 600 else max(SWITCH, step - args.densification_interval + 1)
        history = obs.at(step, start=start)
        actors = list(map(int, args.dynamic_actor_ids))
        assert tuple(actors) == observations.ACTOR_IDS
        distinct = [history[name]["raws"] for name in obs.actors]
        cap = staged.cap(step)
        native_add = model.add_densification_stats
        assert "add_densification_stats" not in vars(model)
        def admit(viewspace, active):
            native_add(viewspace, active)
            # The accumulator and denominator are native tensors restored in
            # complete checkpoints. Window diagnostics can be partial on replay.
            avg = model.xyz_gradient_accum / model.denom.clamp_min(1)
            split = model.get_scaling.amax(1) > model.percent_dense
            chosen, report = allocate(as_array(model._actor_id), as_array(model.research_uid),
                                      as_array(avg), as_array(model.denom), as_array(split),
                                      actors, distinct, args.densify_grad_threshold * .5, cap-before)
            report.update(first=start, last=step, actors=list(obs.actors), method=METHOD)
            # Keep the no-RGB diagnostic BEFORE rejecting or ranking parents.
            # A restored prefix contains only combined gradients and cannot be decomposed.
            if not grid.windows.prefix_may_contain_hr:
                raw = avg.flatten() >= report["threshold"]
                minus = grid.windows.no_hr / model.denom.flatten().clamp_min(1) >= report["threshold"]
                owner = as_array(model._actor_id)
                def grouped(mask):
                    return np.bincount(owner[as_array(mask)], minlength=max(actors)+1)[actors].tolist()
                stats["pre_budget_rgb"] = dict(gained=grouped(raw & ~minus), lost=grouped(minus & ~raw),
                                               no_rgb=grouped(minus))
            stats["growth_policy"] = report
            drop = torch.from_numpy(~chosen).to(device=avg.device)
            # Restrict both native and no-RGB diagnostics to the same admitted
            # pool. The pre-gate population remains in raw_qualified.
            model.xyz_gradient_accum[drop] = 0
            grid.windows.no_hr[drop] = 0

        model.add_densification_stats = admit
        try:
            changed = base(model, args, step, screen, supported, radii, extent, True)
        finally:
            del model.add_densification_stats
        decision = stats["growth_policy"]
        assert changed and stats["dynamic_grid_window"]["qualified"] == decision["selected"]
        assert len(model.get_xyz) <= before + sum(decision["selected"]) <= cap
        assert stats["vehicle_lineage"]["retired"][2] == 0
        return changed

    refined._uid_ledger = refined._staged = refined._guarded = True
    tr.native.densify = refined
