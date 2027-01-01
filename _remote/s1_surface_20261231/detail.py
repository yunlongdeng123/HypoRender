"""Matched interior texture on native RGB crops. Run under drivingeditor -IBu."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
READER = HERE.parent / "s1_mechanism_20261231"
GROUPS = ("left_only", "left_paired")
MODELS = ("G10", "Omni40")
PROTOCOL = (
    "960x640 unmasked RGB, Y=.299R+.587G+.114B. High pass h=Y-Gauss(Y), "
    "9x9 sigma 1.5 px. Score only original physical core pixels with the full "
    "9x9 window in the same valid vehicle mask. Energy=mean(h^2), rms_ratio="
    "sqrt(energy/gt_energy). Corr=Pearson with GT. Gain=dot(h,gt)/dot(gt,gt) "
    "(no intercept). RMSE is against GT, orth_rmse against gain*GT, in 8-bit "
    "luma units. Group and actor means weight observations equally. Wins count "
    "strictly better paired observations, ties excluded from wins."
)


def _highpass(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 RGB")
    y = rgb @ np.array([.299, .587, .114])
    return y - cv2.GaussianBlur(y, (9, 9), sigmaX=1.5, sigmaY=1.5)


def measure(gt, predictions, body, core):
    """Filter raw crops first. Reject support touching another actor or image border."""
    body = np.asarray(body, dtype=bool)
    core = np.asarray(core, dtype=bool)
    if body.shape != gt.shape[:2] or core.shape != body.shape or (core & ~body).any():
        raise ValueError("Invalid core or body")
    if any(p.shape != gt.shape for p in predictions.values()):
        raise ValueError("Mismatched crop")
    high = _highpass(gt)
    pred = {k: _highpass(v) for k, v in predictions.items()}
    inside = cv2.erode(body.astype("uint8"), np.ones((9, 9), "uint8"),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    keep = core & (inside > 0)
    x = high[keep]
    if len(x) < 2 or np.std(x) < 1e-10:
        raise ValueError("Insufficient GT signal")
    energy = float(np.mean(x*x))
    out = dict(n=int(x.size), gt_energy=energy)
    for name, field in pred.items():
        z = field[keep]
        power = float(np.mean(z*z))
        gain = float(np.mean(x*z)/energy)
        corr = float(np.corrcoef(x, z)[0, 1]) if np.std(z) > 1e-10 else None
        mse = float(np.mean((z-x)**2))
        residual = float(np.mean((z-gain*x)**2))
        assert abs(mse - ((1-gain)**2*energy + residual)) < 1e-8
        out[name] = dict(energy=power, rms_ratio=float(np.sqrt(power/energy)), corr=corr,
                         gain=gain, rmse=mse**.5, orth_rmse=residual**.5)
    return out


def summary(rows):
    assert rows and all(r[k]["corr"] is not None for r in rows for k in MODELS)
    out = dict(views=len(rows), pixels=sum(r["n"] for r in rows),
               gt_energy=float(np.mean([r["gt_energy"] for r in rows])))
    for k, other in (MODELS, MODELS[::-1]):
        out[k] = {f: float(np.mean([r[k][f] for r in rows])) for f in rows[0][k]}
        out[k]["wins_corr"] = sum(r[k]["corr"] > r[other]["corr"] for r in rows)
        out[k]["wins_rmse"] = sum(r[k]["rmse"] < r[other]["rmse"] for r in rows)
    return out


def main():
    sys.path.insert(0, str(READER))
    from score_probes import maps, e, view, space, ROOT, K, cores

    assert sys.argv[1:] in ([], ["--verify"])
    space()
    keys = ROOT / "cohort/keys.json"
    assert e.sha(keys) == K
    ctx = maps.data()
    os.sched_setaffinity(0, {cores[-1]})
    cv2.setNumThreads(1)
    rows = []
    for r in e.read(keys):
        if r["group"] not in GROUPS:
            continue
        actor, raw = r["actor"], r["raw"]
        assert r["camera"] == "CAM_FRONT_LEFT"
        gt, pred, body, core, _, _ = view(ctx, actor, raw)
        result = measure(gt, {k: pred(k) for k in MODELS}, body, core)
        rows.append(dict(group=r["group"], actor=actor, raw=raw, **result))
    rows.sort(key=lambda r: (r["group"], r["actor"], r["raw"]))
    assert len({(r["actor"], r["raw"]) for r in rows}) == len(rows) == 150
    groups = {}
    for group in GROUPS:
        sub = [r for r in rows if r["group"] == group]
        assert len(sub) == 75
        groups[group] = {"all": summary(sub)}
        for actor in sorted({r["actor"] for r in sub}):
            groups[group][actor] = summary([r for r in sub if r["actor"] == actor])
        print(group, groups[group]["all"], flush=True)
    doc = dict(protocol=PROTOCOL, keys=K, source=e.sha(Path(__file__)),
               reader=e.sha(READER / "score_probes.py"), manifests=ctx[-1]["manifests"],
               masks=ctx[-1]["masks"], inputs=ctx[-1]["inputs"], rows=rows, summary=groups)
    path = HERE / "detail.json"
    space()
    if "--verify" in sys.argv:
        assert path.is_file()
    data = (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    assert path.resolve() == path
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as f:
            f.write(data)
    print(path.name, len(data), e.sha(path))


if __name__ == "__main__":
    main()
