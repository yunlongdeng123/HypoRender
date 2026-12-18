"""Windows CPU audit of already available original S1 images and metadata.

Run python -B -m evaluation.local_baseline_check in scene065_ped31_20261219.
No remote calls or generated pedestrian channels. Output is JSON to stdout.
"""
import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from . import baseline as b
from .ped31_eval import STAGES, _roi, _delta, _rgb


def run(media):
    work = b.ROOT.parents[1]
    previous = "S1_front3_vehicle_box_only_20261210"
    manifest = json.loads((work / "deliverables/research" / previous /
                           "continuation/step_035000.json").read_bytes())
    views = json.loads(b._read(b.JOBS/"S1_full_scene_retrain_20261206/raw/prepared/views.json",
                               b.VIEW_PIN))
    frames = json.loads(gzip.decompress(b._read(
        b.JOBS/"hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz",
        b.TRACK_PIN)))["frames"]
    obs = json.loads((b.OBS/"full.json").read_bytes())
    b._check(obs["verified"] and obs["stage"] == "full" and obs["views"] == b.VIEW_PIN
             and obs["track_id"] == b.PED, "Pedestrian identity")
    roster = json.loads((b.JOBS/"scene065_edit_20261213/candidates.json").read_bytes())
    b._check(all(roster["aliases"][k] == v for k,v in b.IDS.items()), "Vehicle aliases")
    b._check(manifest["sha256"] == b.MODEL and tuple(manifest["cameras"]) == b.CAMERAS
             and not manifest["engineering"], "Baseline")
    root = media / previous / "three_view"
    photos = media / "scene065_edit_20261213/progressive/right10_review_20261218"
    by_view = {(v["raw"], v["camera"]): v for v in views}
    heldout = {(d["raw"],d["camera"]): d["gt_rgb_sha"] for d in manifest["heldout"]}
    selected = set(STAGES["four"] + STAGES["sequence"] + STAGES["a27"] + (39,))
    checks = []
    real = {"train": 0, "heldout": 0}
    counts = {"roi": 0, "unknown": 0, "negative": 0}
    total = 0
    for raw in range(199):
        spec = manifest["frames"][raw]
        b._check(spec["raw"] == raw and obs["frames"][raw]["raw"] == raw == frames[raw]["raw"],
                 "Frame clock")
        native = b._rgb(b._read(root/"step_035000"/spec["file"], spec["sha256"]), 1440)
        held = raw % 5 == 4
        if held:
            triplet = b._rgb((root/"truth_holdout"/spec["file"]).read_bytes(), 1440)
        boxes = {r["track_id"]:r for r in frames[raw]["boxes"]}
        for j,c in enumerate(b.CAMERAS):
            total += 1
            view = by_view[raw, c]
            info = obs["frames"][raw]["views"][c[4:].lower()]
            region = b._person(info)
            cars = {alias: b._vehicle(boxes.get(tid), view) for alias, tid in b.IDS.items()}
            counts["unknown" if region is None else ("roi" if region.any() else "negative")] += 1
            if held:
                photo = triplet[:, j*480:(j+1)*480]
                b._check(sha256(photo.tobytes()).hexdigest() == heldout[raw,c], "Held-out RGB")
            elif c == "CAM_FRONT" and raw in (51,58):
                photo = b._rgb(b._read(photos/f"photo_{raw:03}.png", view["sha256"]), 480)
            else:
                continue
            split = "heldout" if held else "train"
            real[split] += 1
            if raw not in selected:
                continue
            errors = _delta(_rgb(photo), _rgb(native[:, j*480:(j+1)*480]))
            regions = {"ped31":region, **cars}
            metrics = {k: {f:stat[f] for f in ("pixels","mae")}
                       for k,r in regions.items() if r is not None and r.any()
                       for stat in [_roi(errors, None, r)]}
            if metrics:
                checks.append(dict(raw=raw, camera=c, split=split, regions=metrics))
    b._check(total == 597 and real == {"heldout": 117, "train": 2}, "Reference coverage")
    return dict(scope="original S1 35K native views only", checkpoint=b.MODEL,
                views_sha256=b.VIEW_PIN, tracks_sha256=b.TRACK_PIN, verified_native=total,
                verified_reference=real, pedestrian_regions=counts,
                units="8bit RGB MAE inside projected rectangles, including background",
                selected_nonempty=checks, new_model_evaluated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", type=Path, default=Path("D:/worldsim_artifacts"))
    print(json.dumps(run(parser.parse_args().media), allow_nan=False, indent=2))
