"""Scene 065, CPU SMART. One JSON line is a complete, stateless decision."""
import hashlib
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    output = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # Includes native and third-party diagnostics.

import numpy as np
import torch
import history
from windows import create
from intent_sample import candidates
from continuity import sat

CONTROL = ("ego", "a3", "a17")
K = 128

def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()

def lane_offset(path, lane):
    """Positive means left. Both scene lane centerlines run east."""
    return path[..., 1] - np.interp(path[..., 0], lane[:, 0], lane[:, 1])

def intent_rank(seed, raw, row, tracks, world, opts, scores, tokens, lanes):
    """Rerank learned a17 motions only. No endpoint interpolation."""
    n = len(world[0])
    dims = np.asarray([t["dims"] for t in tracks])
    prev = np.asarray(tracks[row]["states"][-1])
    pred = np.zeros((len(opts), 5, n, 4))
    pred[:, :, :, :2] = world[:, :, :2]
    pred[:, :, :, 3] = world[:, :, 2]
    pred[:, :, row, :2] = opts[:, :, :2]
    pred[:, :, row, 3] = opts[:, :, 2]
    a, b = np.triu_indices(n, 1)
    hits = sat(pred.reshape(-1, n, 4), dims)[:, (a == row) | (b == row)]
    blocked = hits.reshape(len(opts), 5, n - 1).any(axis=(1, 2))
    # Project the current measured ego, never its requested future trajectory.
    ego = np.asarray(tracks[0]["states"][-1])
    gap = prev[0] - ego[0] - .5 * (dims[row, 0] + dims[0, 0])
    estimated = gap + min(prev[4] - ego[4], 0.) * 1.5
    lateral = lane_offset(prev, lanes[182])
    # Before entering the ego lane, a closing rear gap can veto the goal.
    wait = bool(estimated < 2. and lateral < -1.65)
    lane = lanes[186 if wait else 182]
    end = opts[:, -1]
    heading = np.arctan2(lane[-1, 1] - lane[0, 1], lane[-1, 0] - lane[0, 0])
    yaw = end[:, 2] - heading
    prefix = np.broadcast_to(prev[:2], (len(opts), 1, 2))
    vel = np.diff(np.concatenate([prefix, opts[:, :, :2]], axis=1), axis=1) * 10
    initial = np.broadcast_to(prev[4:6], (len(opts), 1, 2))
    acc = np.linalg.norm(np.diff(np.concatenate([initial, vel], axis=1), axis=1), axis=-1) * 10
    d = lane_offset(end, lane)
    drift = d + .75 * np.linalg.norm(vel[:, -1], axis=-1) * np.sin(yaw)
    rng = np.random.default_rng(np.random.SeedSequence([seed, raw, tracks[row]["id"], 182]))
    prior = scores[0] - scores - rng.gumbel(size=2048)[tokens]
    loss = d**2 + drift**2 + 1.5 * (1 - np.cos(yaw)) + .025 * prior
    loss += .01 * (.5 * np.mean(acc**2, axis=1) + .5 * np.max(acc, axis=1)**2)
    idx = None if blocked.all() else int(np.argmin(np.where(blocked, np.inf, loss)))
    mode = "all_blocked_native" if idx is None else (
        "hold_or_abort" if wait else "settle" if abs(lateral) < .45 else "merge")
    return idx, dict(intent="left_cut_in", mode=mode, target_lane=182,
                     active_lane=186 if wait else 182, rear_gap_m=float(gap),
                     projected_gap_m=float(estimated), offset_m=float(lateral),
                     blocked=int(blocked.sum()), fallback=bool(idx is None))

class Engine:
    def __init__(self):
        torch.set_num_threads(1)
        self.scene = history.load_scene()
        self.names = history.aliases(self.scene)
        self.model = create("bosch", "cpu", seed=17)
        if self.names[0] != "ego" or torch.cuda.is_initialized():
            raise RuntimeError("Unexpected mapping or CUDA use")

    def window(self, req):
        seq = req["history"][-11:]
        raw = seq[-1]["raw"]
        if type(raw) is not int or raw % 5 or not 10 <= raw <= 195:
            raise ValueError("Expected raw010,015,...195")
        if [fr["raw"] for fr in seq] != list(range(raw - 10, raw + 1)):
            raise ValueError("Need 11 consecutive states ending at decision raw")
        # Dynamic log is sliced BEFORE building any per-tick scene observations.
        scene = dict(features=self.scene["features"], frames=[None] * (raw - 10) +
                     self.scene["frames"][raw - 10:raw + 1])
        h = history.build(scene, raw)
        missing = []
        active = []
        for t in h["tracks"]:
            name = self.names[t["id"]]
            if name in CONTROL:
                xyh = np.asarray([fr["actors"][name] for fr in seq], dtype=float)
                if xyh.shape != (11, 3) or not np.all(np.isfinite(xyh)):
                    raise ValueError("Bad pose for " + name)
                if np.linalg.norm(xyh[-1, :2] - t["states"][-1][:2]) > 200:
                    raise ValueError("Expected absolute map coordinates for " + name)
                velocity = np.diff(xyh[:, :2], axis=0, prepend=xyh[:1, :2]) * 10
                for j, state in enumerate(t["states"]):
                    x, y, yaw = xyh[j].tolist()
                    t["states"][j] = [x, y, state[2], yaw, *velocity[j].tolist()]
            if t["states"][5] is None and t["states"][9] is None:
                missing.append(name)
            else:
                active.append(t)
        h["tracks"] = active
        return raw, h, missing

    def step(self, req):
        level = req["level"]
        seed = req.get("seed", 17)
        if level not in ("L2", "L3") or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected L2 or L3, uint32 seed")
        raw, h, missing = self.window(req)
        f = self.scene["features"]
        ids = [t["id"] for t in h["tracks"]]
        roster = [self.names[i] for i in ids]
        if not set(CONTROL).issubset(roster):
            raise ValueError("Missing mandatory actor in SMART context")
        names = ["a3"] if level == "L2" else ["a3", "a17"]
        rows = [roster.index(s) for s in names]
        p = self.model
        p.seed = seed
        p.calls = (raw - 10) // 5
        logits = []
        handle = p.model.encoder.agent_encoder.token_predict_head.register_forward_hook(
            lambda m, a, y: logits.append(y.detach().clone()))
        try:
            plans = p.step(h, f)
        finally:
            handle.remove()
        if len(logits) != 1 or not torch.isfinite(logits[0]).all():
            raise RuntimeError("Expected one finite SMART token prediction")
        weights = logits[0][rows].log_softmax(-1).topk(K)
        options = candidates(p, h, f, ids, rows, weights.indices)
        world = np.stack([plans[i] for i in ids], axis=1)
        lanes = {t["id"]: np.asarray(t["points"]) for t in h["lanes"] if t["id"] in (182, 186)}
        paths, info = {}, {}
        for k, (name, row) in enumerate(zip(names, rows)):
            opts = options[k]
            native = np.max(np.abs(opts[:5] - world[:, row]), axis=(1, 2))
            if np.min(native) > .001:
                raise RuntimeError("Cannot match native token " + name)
            native_idx = int(np.argmin(native))
            tokens = weights.indices[k].cpu().numpy()
            scores = weights.values[k].cpu().numpy()
            idx = native_idx
            detail = dict(intent=None, mode="native", candidates=5)
            paths[name] = world[:, row]
            if name == "a17":
                chosen, detail = intent_rank(seed, raw, row, h["tracks"], world, opts,
                                             scores, tokens, lanes)
                detail["candidates"] = K
                if chosen is not None:
                    idx = chosen
                    paths[name] = opts[idx]
                detail["end_offset_m"] = float(lane_offset(paths[name][-1], lanes[182]))
            info[name] = dict(**detail, rank=idx + 1, token=int(tokens[idx]),
                              native_token=int(tokens[native_idx]), logp=float(scores[idx]),
                              logits_sha256=hashlib.sha256(logits[0][row].cpu().numpy().tobytes()).hexdigest())
        steps = [dict(raw=raw + i + 1, actors={key: v[i].tolist() for key, v in paths.items()})
                 for i in range(5)]
        return dict(ok=True, raw=raw, level=level, seed=seed, decision_seed=seed + (raw - 10) // 5,
                    history_range=[raw - 10, raw], history_sha256=sha(h),
                    steps=steps, steps_sha256=sha(steps), decisions=info,
                    observed=len(roster), unanchored=missing, model_sha256=p.sha256,
                    device="cpu", cuda_initialized=torch.cuda.is_initialized())

if __name__ == "__main__":
    engine = Engine()
    if sys.argv[1:] == ["--check"]:
        from check import check
        print(json.dumps(check(engine), allow_nan=False), file=output)
        sys.exit(0)
    for line in sys.stdin:
        try:
            result = json.dumps(engine.step(json.loads(line)), allow_nan=False, separators=(",", ":"))
        except Exception as exc:
            result = json.dumps(dict(ok=False, reason=str(exc), error=type(exc).__name__))
        print(result, file=output)
