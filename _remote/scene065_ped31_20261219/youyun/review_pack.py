"""Summarize completed native reviews, including any later inspect_*/review_*.

python -B youyun/review_pack.py --run runs/<attempt>/sh_5k --output <new-dir>
Use --job <ped31-job> if a new renderer reuses the original scene observations.
Only metrics, small evidence files and selected four-panel strips are read.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


STAGES = ("four", "holdout", "edge", "edge_val", "a27", "sequence", "edge_clip")
LAYOUT = ["real", "old35k", "new", "delete31"]
WIDTH, HEIGHT = 480, 320
FRONT = "CAM_FRONT"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(maxsize=2)
def font(size):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def crop_box(box):
    """An integer magnification and identical source window for every panel."""
    left, top, right, bottom = box
    for scale in (8, 6, 4, 3, 2, 1):
        w, h = 384 // scale, 312 // scale
        if right - left + 8 <= w and bottom - top + 8 <= h:
            x = max(0, min(WIDTH - w, (left + right - w) // 2))
            y = max(0, min(HEIGHT - h, (top + bottom - h) // 2))
            return [x, y, x + w, y + h], scale
    raise ValueError("Projected ROI exceeds the comparison window")


def compose(strip, row, step):
    """Draw markers only on context thumbnails. Never draw over the enlarged pixels."""
    box = row["roi_xyxy"]
    crop, scale = crop_box(box)
    out = Image.new("RGB", (1596, 662), "#0b131e")
    pen = ImageDraw.Draw(out)
    header = (f"{row['target']}    raw{row['raw']:03}    {row['camera']}    {row['split']}    "
              f"{row['stage']}    projected box    {scale}x nearest")
    pen.text((12, 10), header, font=font(19), fill="#a8d5ef")
    for i, label in enumerate(("Real camera", "Original 35K", f"Step {step:,}", "Remove person 31")):
        x = 12 + i * 396
        pen.text((x, 42), label, font=font(20), fill="#73e4c2" if i >= 2 else "#e3eef6")
        native = strip.crop((i * WIDTH, 0, (i + 1) * WIDTH, HEIGHT))
        out.paste(native.resize((384, 256), Image.Resampling.LANCZOS), (x, 72))
        marker = [x + int(.8 * box[0]) - 2, 72 + int(.8 * box[1]) - 2,
                  x + int(.8 * box[2]) + 2, 72 + int(.8 * box[3]) + 2]
        pen.rectangle(marker, outline="#ffcd66", width=2)
        out.paste(native.crop(crop).resize((384, 312), Image.Resampling.NEAREST), (x, 338))
    return out, crop, scale


def projected_box(mask):
    if mask is None or not mask.any():
        return None
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def projection(b, raw, cam, target):
    views, boxes, obs = b._index()
    if target == "a27":
        return projected_box(b._vehicle(boxes[raw].get(b.IDS["a27"]), views[raw, cam]))
    meta = obs["frames"][raw]["views"][cam[4:].lower()]
    if meta.get("xyxy") is not None and meta["status"] not in ("outside_fov", "no_track"):
        return projected_box(b._box(meta["xyxy"]))
    return None


def preview(b, folder, row, step, output):
    raw, cam = row["raw"], row["camera"]
    path = folder / f"{raw:03}_{cam}.png"
    if not path.is_file():
        row["preview_status"] = "missing_strip"
        return
    blob = path.read_bytes()
    row["strip_sha256"] = sha256(blob).hexdigest()
    with Image.open(BytesIO(blob)) as strip:
        check(strip.mode == "RGB" and strip.size == (4 * WIDTH, HEIGHT), "Unexpected strip layout")
        # Match real and 35K panels to this camera and timestamp before displaying the edit.
        view = b._index()[0][raw, cam]
        real = b._rgb(b._read(view["image"], view["input_sha256"]["image"]), WIDTH)
        offset = b.CAMERAS.index(cam) * WIDTH
        old = b._strip(raw)[:, offset:offset + WIDTH]
        check(np.array_equal(np.asarray(strip)[:, :2 * WIDTH], np.concatenate((real, old), axis=1)),
              f"Real or 35K image mismatch at {path}")
        result, crop, scale = compose(strip, row, step)
    relative = f"images/{row['stage']}_raw{raw:03}_{cam}.png"
    dest = output / relative
    with dest.open("xb") as stream:
        result.save(stream, format="PNG")
    saved = dest.read_bytes()
    row.update(preview=relative, crop_xyxy=crop, zoom=scale, preview_status="ready",
               preview_bytes=len(saved), preview_sha256=sha256(saved).hexdigest())


def load_stage(run, name, expected, cameras):
    # core.review writes metrics last. An interrupted recheck has no metrics to supersede a prior one.
    places = [run] + sorted((p for p in run.glob("inspect_*") if p.name[8:].isdigit()),
                            key=lambda p: int(p.name[8:]))
    files = [base / ("review_" + name) / "metrics.json" for base in places]
    found = [p for p in files if p.is_file()]
    summary = dict(available=False, frames=0, expected=len(expected) * len(cameras),
                   engineering_ok=None, splits=None, temporal=None, missing=None)
    if not found:
        return summary, [], None
    path = found[-1]
    blob = path.read_bytes()
    data = json.loads(blob)
    check(data["stage"] == name and data["layout"] == LAYOUT, f"Wrong stage or layout at {path}")
    rows = data["rows"]
    keys = {(r["raw"], r["camera"]) for r in rows}
    known = {(raw, cam) for raw in expected for cam in cameras}
    check(len(rows) == data["frames"] == len(keys) and keys <= known, f"Bad camera index at {path}")
    check(data["expected"] == len(known) and sorted(known - keys) == sorted(map(tuple, data["missing"])),
          f"Bad coverage at {path}")
    check(data["engineering_ok"] == (keys == known and not any(r["failures"] for r in rows)),
          f"Bad engineering result at {path}")
    summary.update({k: data[k] for k in ("step", "frames", "engineering_ok", "splits", "temporal",
                                          "decision", "missing")})
    summary.update(available=True, source=path.relative_to(run).as_posix(),
                   metrics_sha256=sha256(blob).hexdigest(), previous_reports=len(found) - 1)
    return summary, rows, path.parent


def selected_raws(name, expected):
    if name not in ("sequence", "edge_clip"):
        return set(expected)
    return {expected[i] for i in (0, 4, 8, 12, 16)}


def pack(run, output, job):
    sys.path.insert(0, str(job))
    from evaluation import baseline as b
    from evaluation.ped31_eval import STAGES as frames

    check(b.ROOT == job, "Wrong scene evaluation module")
    stages, rows, steps = {}, [], set()
    for name in STAGES:
        summary, records, folder = load_stage(run, name, frames[name], b.CAMERAS)
        stages[name] = summary
        if folder is None:
            continue
        steps.add(summary["step"])
        for r in records:
            raw, cam = r["raw"], r["camera"]
            check(r["split"] == ("heldout" if raw % 5 == 4 else "train")
                  and r["size_hw"] == [HEIGHT, WIDTH], f"Wrong split or dimensions in {folder}")
            target = "a27" if name == "a27" else "ped31"
            box = projection(b, raw, cam, target)
            state = "not_selected" if box is not None else "no_projected_box"
            rows.append(dict(r, stage=name, target=target, roi_xyxy=box, crop_xyxy=None,
                             preview=None, preview_sha256=None, preview_status=state))
    check(rows and len(steps) == 1, "Need at least one review and a single common step")
    step = steps.pop()
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    for row in rows:
        stage = row["stage"]
        if row["roi_xyxy"] is None or row["raw"] not in selected_raws(stage, frames[stage]):
            continue
        if stage != "a27" and row["camera"] != FRONT:
            continue
        preview(b, (run / stages[stage]["source"]).parent, row, step, output)
    report = dict(schema="scene065.review.v1", run=run.name, attempt=run.parent.name, step=step,
                  layout=LAYOUT, cameras=b.CAMERAS, native_size_wh=[WIDTH, HEIGHT],
                  coordinate_system="native pixels, xyxy, exclusive right and bottom",
                  old35k=b.MODEL, track_id=b.PED, mae_units="8bit RGB", visual_acceptance=None,
                  previews=sum(r["preview"] is not None for r in rows),
                  preview_bytes=sum(r.get("preview_bytes", 0) for r in rows),
                  stages=stages, rows=rows)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(json.dumps(dict(run=run.name, step=step, rows=len(rows), previews=report["previews"],
                          missing_strips=sum(r["preview_status"] == "missing_strip" for r in rows),
                          summary_sha256=sha256((output / "summary.json").read_bytes()).hexdigest())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--job", type=Path, help="Scene job with evaluation and observations")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    job = args.job or next((p for p in run.parents if (p / "evaluation/baseline.py").is_file()),
                           Path(__file__).resolve().parents[1])
    pack(run, args.output, job.resolve(strict=True))


if __name__ == "__main__":
    main()
