"""Local diagnostic using the selected 35K PNGs, raw owner masks and scene-065 tracks.

python -Bu single/reveal_check.py
No remote data, GPU, network or model tensors are needed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import reveal as r


ROOT = r.HERE.parents[2]
ART = Path("D:/worldsim_artifacts/scene065_edit_20261213/single")
TRACKS = ROOT / "_remote/hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz"
VIEWS = ROOT / "_remote/S1_full_scene_retrain_20261206/raw/prepared/views.json"


def validate(folder, out, tracks, views):
    frames = sorted(int(p.name[3:]) for p in (folder / "owner").glob("raw???") if p.is_dir())
    boxes = r.boxes(tracks)
    rows = {v["raw"]:v for v in r.read(views) if v["camera"] == "CAM_FRONT"}
    assert sorted(rows) == list(range(199)) and 119 in frames
    records, references, evidence = {}, {}, {}
    out.mkdir(exist_ok=True, parents=True)
    for raw in frames:
        key = f"raw{raw:03d}"
        paths = [folder / "evidence" / f"{key}_{name}.png" for name in ("base", "native", "candidate")]
        paths.extend(folder / "owner" / key / f"{name}.png" for name in ("base_owner", "owner"))
        evidence[key] = {str(p.relative_to(folder)):r.sha(p) for p in paths}
        images = [r.pixel(p, r.sha(p), "RGB" if i < 3 else "L") for i, p in enumerate(paths)]
        b, n, t, before, after = images
        mask, same = r.mask_fields(before, after)
        assert not (after == 8).any() and not (mask & same).any() and np.array_equal(t[mask], n[mask])
        K = np.array(rows[raw]["K"])
        K[:2, 2] -= .5
        T = np.array(rows[raw]["T_source_world_from_camera"])
        T[:3, 3] += r.OFFSET
        H = None
        if boxes[raw] is not None:
            H = r.homography(boxes[raw], K, T)
            observations = r.reference(b, n, before, after, H)
            # Non-a13 pixels, including the original a7, cannot supply paint.
            b2, n2 = b.copy(), n.copy()
            b2[~same], n2[~same] = [0, 255, 255], [255, 0, 0]
            assert np.array_equal(observations, r.reference(b2, n2, before, after, H))
            references[raw] = observations
        records[raw] = (*images, H)
    prior = r.Prior(list(references.values()))

    def save(raw, name, image):
        target = out / f"{raw:03d}_{name}.png"
        Image.fromarray(image).save(target)
        _, _, original, before, after, H = records[raw]
        new, _ = r.mask_fields(before, after)
        assert np.array_equal(original[~new], image[~new])
        if H is None or name == "input":
            return
        replay = r.refine(original, before, after, H, prior, name)
        assert np.array_equal(replay, image)
        assert np.array_equal(r.refine(original, after, after, H, prior, name), original)
        assert np.array_equal(r.refine(original, before, after, None, prior, name), original)
        assert np.array_equal(image, r.pixel(target, r.sha(target), "RGB"))

    report = r.evaluate(frames, records.get, prior, save)
    # Estimate held-out same-actor conditional mean error before native residuals.
    # This evaluates predictable colour on observed surfaces, not hidden-side truth.
    holdout, errors = {}, {"profile":[], "symmetric":[]}
    for raw, observed in references.items():
        train = [obs for j, obs in references.items() if abs(raw-j) > 12]
        if len(observed) < 16 or sum(map(len, train)) < 256:
            continue
        test = r.Prior(train)
        holdout[raw] = dict(n=len(observed), train_rows=test.count)
        for name in errors:
            predicted = test.sample(getattr(test, name), observed[:, 0], observed[:, 1])
            delta = np.abs(predicted-observed[:, 2:]).mean(axis=1)
            errors[name].append(delta)
            holdout[raw][name] = round(float(delta.mean()), 3)
    report.update(evidence=evidence, views_sha256=r.sha(views), tracks_sha256=r.sha(tracks),
                  code_sha256=r.sha(Path(r.__file__)), test_sha256=r.sha(Path(__file__)),
                  scope="sparse observed raw samples only; overlap delta is not consecutive-frame flicker",
                  holdout=dict(metric="RGB MAE on observed same-a13 samples excluding +/-12 raw training frames",
                               per_raw=holdout, counts=sum(rec["n"] for rec in holdout.values()),
                               means={k:round(float(np.concatenate(v).mean()), 3) for k,v in errors.items()}),
                  controls=dict(changed_outside=0, isolated_references=True, replay_exact=True,
                                missing_track_preserved=True, no_reveal_preserved=True))
    payload = (json.dumps(report, allow_nan=False, indent=1)+"\n").encode()
    (out/"audit.json").write_bytes(payload)
    print(json.dumps(dict(frames=frames, references=prior.count, totals=report["totals"],
                          holdout=report["holdout"]["means"], sha256=hashlib.sha256(payload).hexdigest())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ART)
    p.add_argument("--out", type=Path, default=ART/"reveal_check")
    p.add_argument("--tracks", type=Path, default=TRACKS)
    p.add_argument("--views", type=Path, default=VIEWS)
    a = p.parse_args()
    validate(a.folder, a.out, a.tracks, a.views)
