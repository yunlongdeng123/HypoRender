"""CPU-only audit of the migrated scene-065 evaluation inputs, without a renderer.

Run with python -B youyun/baseline_sweep.py --output checks/<new-name>.json.
The original 35K model and all training state stay unopened.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import PIL
from PIL import Image
from evaluation import baseline as b
from evaluation.ped31_eval import _expand
from core.edge import extra


# Archived copies: continuation/step_035000.json and ped31 checks/manifest.json.
OLD_MANIFEST = "3fae7267bd9ad9ece9f036894fdcdd87c90978a8fd6d1f45694a37888f44aeed"
RUNTIME_MANIFEST = "41677c0b918185b56d92395f1cf8ddb5323271926ee6b6def7dc891916591ee0"


def require(ok, label):
    if not ok:
        raise ValueError(label)


@lru_cache(maxsize=3)
def valid_mask(path, digest):
    with Image.open(BytesIO(b._read(path, digest))) as image:
        pixels = np.asarray(image) > 0
    require(pixels.shape == b.SIZE and pixels.any(), f"Invalid camera mask {path}")
    return pixels


def heldout_scores(row, packet, old):
    ref = packet["reference"]
    mask = valid_mask(row["valid"], row["input_sha256"]["valid"])
    require(sha256(ref.tobytes()).hexdigest() == old["gt_rgb_sha"], "Held-out RGB changed")
    require(sha256(mask.tobytes()).hexdigest() == old["valid_sha"]
            and int(mask.sum()) == old["valid_pixels"], "Held-out mask changed")
    delta = packet["before"][mask].astype(np.float64) - ref[mask]
    mae = float(np.abs(delta).mean())
    psnr = -10 * math.log10(max(float(np.square(delta).mean()) / 255**2, 1e-12))
    error = abs(mae - old["mae"]), abs(psnr - old["psnr"])
    require(max(error) < 1e-9, f"Old 35K score changed {error}")
    return mae, psnr, *error


def sweep():
    require(not sys.flags.optimize, "Keep assertions enabled for core.edge")
    lock = json.loads(b._read(ROOT / "runtime/manifest.json", RUNTIME_MANIFEST))
    inputs = ["core/edge.py", "evaluation/__init__.py", "evaluation/baseline.py",
              "evaluation/ped31_eval.py", "observations/metrics.json", "observations/train.npz",
              "observations/val.npz", "occlusion/extra_train.npz", "occlusion/extra_val.npz"]
    for name in inputs:
        b._read(ROOT / name, lock["files"][name])
    b._read(b.MEDIA / "manifest.json", OLD_MANIFEST)
    manifest = b._manifest()
    views, _, observations = b._index()
    expected = {(raw, cam) for raw in range(4, 199, 5) for cam in b.CAMERAS}
    old = {(x["raw"], x["camera"]): x for x in manifest["heldout"]}
    require(set(old) == expected and len(manifest["heldout"]) == 117, "Old 35K holdout")
    counts = {s: {c: Counter(views=0, roi=0, negative=0, unknown=0, supported_pixels=0,
                              edge_pixels=0) for c in b.CAMERAS} for s in ("train", "val")}
    legacy = set()
    previous = None
    metrics = []
    digest = sha256()
    for raw in range(199):
        split = "val" if raw % 5 == 4 else "train"
        timestamps = {views[raw, c]["frame_timestamp_us"] for c in b.CAMERAS}
        timestamp = min(timestamps)
        require(len(timestamps) == 1 and (previous is None or previous < timestamp),
                f"Frame time mismatch at raw{raw:03}")
        previous = timestamp
        for cam in b.CAMERAS:
            row = views[raw, cam]
            try:
                # views.json comes from an earlier 140/59 experiment. The 35K
                # and pedestrian folds are both defined by raw rather than that flag.
                if row["train"] != (split == "train"):
                    require(split == "train", "Legacy flag includes a held-out view")
                    legacy.add(raw)
                require((row["H"], row["W"]) == b.SIZE
                        and row["sha256"] == row["input_sha256"]["image"], "Calibration index")
                packet = b.get(raw, cam, edges=True)
                for key in ("reference", "before"):
                    rgb = packet[key]
                    require(rgb.dtype == np.uint8 and rgb.shape == (*b.SIZE, 3), key)
                    digest.update(rgb.tobytes())
                mask, support = packet["mask"], packet["support"]
                require(np.isfinite(support).all() and support.min() >= 0
                        and support.max() <= 1, "Invalid support")
                if support.any():
                    require(mask is not None and mask.any() and not support[~_expand(mask)].any(),
                            "LiDAR outside projected pedestrian region")
                status = "unknown" if mask is None else "roi" if mask.any() else "negative"
                stats = counts[split][cam]
                stats["views"] += 1
                stats[status] += 1
                n = int(np.count_nonzero(support))
                stats["supported_pixels"] += n
                base = observations["frames"][raw]["views"][cam[4:].lower()].get("accepted", 0)
                stats["edge_pixels"] += n - base
                if split == "val":
                    metrics.append(heldout_scores(row, packet, old[raw, cam]))
            except Exception as exc:
                raise RuntimeError(f"raw{raw:03} {cam}: {exc}") from exc

    for split, total in (("train", 160), ("val", 39)):
        require(all(x["views"] == total for x in counts[split].values()), f"Coverage {split}")
        require(counts[split]["CAM_FRONT"]["edge_pixels"] == len(extra(split)["raw"]),
                f"Edge count {split}")
    mae, psnr, mae_err, psnr_err = np.array(metrics).T
    return dict(status="BASELINE_SWEEP_PASSED", time_utc=datetime.now(timezone.utc).isoformat(),
                scope="Native 35K and observation inputs only", gpu_launches=0, optimizer_updates=0,
                checkpoint_opened=False, new_model_evaluated=False,
                binding=lock["binding"], runtime_manifest_sha256=RUNTIME_MANIFEST,
                checked_runtime_files=inputs, code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                python=sys.version.split()[0], numpy=np.__version__, pillow=PIL.__version__,
                checkpoint_id=b.MODEL, old_manifest_sha256=OLD_MANIFEST,
                views_sha256=b.VIEW_PIN, tracks_sha256=b.TRACK_PIN,
                frame_count=len(manifest["frames"]), cameras=b.CAMERAS,
                reference_views=len(views), paired_rgb_sha256=digest.hexdigest(),
                split="val iff raw % 5 == 4", unused_legacy_train_flag_diff_raw=sorted(legacy),
                counts=counts, heldout=dict(views=len(metrics), mae_8bit=float(mae.mean()),
                psnr_db=float(psnr.mean()), max_mae_error=float(mae_err.max()),
                max_psnr_error_db=float(psnr_err.max())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    report = sweep()
    payload = json.dumps(report, allow_nan=False, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as target:
        target.write(payload + "\n")
    print(report["status"], report["reference_views"], report["heldout"], output)


if __name__ == "__main__":
    main()
