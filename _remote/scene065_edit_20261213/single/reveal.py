"""Offline RGB-only a13 reveal controls for the front a7 removal.

python -Bu single/reveal.py single/r1/native/a7_delete/front IN_CANDIDATE OUT_DIR

Only new dominant a13 pixels previously dominated by a7 may change. No new
silhouette, depth, pose or actor is created. All priors use this same a13.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = Path("/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/data/physics/map_tracks.json.gz")
TRACK_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
OFFSET = np.array([-.07320941034027466, -.052908530124498504, .5287864887962024])
LUMA = np.array([.2126, .7152, .0722])
METHODS = ("chroma", "profile", "symmetric")


def check(test, msg):
    if not test:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, doc):
    raw = (json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if path.exists():
        check(path.read_bytes() == raw, f"Use a new output for changed inputs {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_bytes(raw)
        temp.replace(path)


def boxes(path):
    check(sha(path) == TRACK_SHA, "Wrong scene-065 physical data")
    data = json.loads(gzip.decompress(path.read_bytes()))
    aliases = read(HERE.parent / "candidates.json")
    binding = read(HERE.parent / "registry.json")
    reg = binding["aliases"]
    tid = aliases["aliases"]["a13"]
    check(binding["catalog_sha"] == aliases["sha256"] and reg["a7"]["tag"] == 8
          and reg["a13"]["tag"] == 14 and reg["a13"]["renderable"]
          and reg["a13"]["object_id"] == data["track_indices"][tid] + 1, "Unbound a13")
    return {f["raw"]: next((b for b in f["boxes"] if b["track_id"] == tid), None)
            for f in data["frames"]}


def homography(box, k, camera):
    """Box rear plane only supplies coarse coordinates. No image warp for output."""
    r = np.asarray(camera)[:3, :3]
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    length, width, height = box["dimensions"]
    center = np.array(box["xyz"]) + OFFSET - np.array([c, s, 0]) * length / 2
    # u in [-1,1] from camera-left to camera-right; v in [0,1] from roof down.
    axes = np.column_stack(([s * width / 2, -c * width / 2, 0],
                            [0, 0, -height], center + [0, 0, height/2] - np.asarray(camera)[:3, 3]))
    return np.asarray(k) @ r.T @ axes


def mapped(matrix, x, y):
    p = matrix @ np.vstack((x, y, np.ones_like(x)))
    return p[0] / p[2], p[1] / p[2]


def mask_fields(before, after):
    return (before == 8) & (after == 14), (before == 14) & (after == 14)


def red(rgb):
    r, g, b = rgb.T
    return (r > 1.6 * g) & (r > 1.45 * b) & (r >= 65)


def cold(rgb):
    r, g, b = rgb.T
    return ((b - r > 55) & (g - r > 36)) | (b - r > 80)


def reference(base, native, before, after, H):
    _, seen = mask_fields(before, after)
    y, x = np.where(seen)
    u, v = mapped(np.linalg.inv(H), x, y)
    rgb = native[y, x].astype(float)
    stable = np.max(abs(base[y, x].astype(float) - rgb), axis=1) <= 14
    good = (stable & (abs(u) <= 1.03) & (v >= -.04) & (v <= 1.03) &
            ~cold(rgb) & (rgb @ LUMA <= 125) & (rgb @ LUMA >= 2))
    return np.column_stack([abs(u[good]), v[good], rgb[good]])


class Prior:
    """Coarse conditional means, never textures. Position bins pool all exposures."""
    def __init__(self, references):
        self.nx, self.ny = 13, 33
        data = np.concatenate(references)
        check(len(data) >= 256, "Too little same-actor evidence")
        self.count = len(data)
        ix = np.clip(np.rint(data[:, 0]*(self.nx-1)).astype(int), 0, self.nx-1)
        iy = np.clip(np.rint(data[:, 1]*(self.ny-1)).astype(int), 0, self.ny-1)
        key = iy * self.nx + ix
        rgb = data[:, 2:]
        self.red_count = int(red(rgb).sum())

        def hist(w):
            return np.bincount(key, weights=w, minlength=self.nx*self.ny).reshape(self.ny, self.nx)

        def smooth(n, sigma):
            return np.exp(-.5 * ((np.arange(n)[:, None] - np.arange(n)) / sigma)**2)

        def moments(w, vx, vy):
            sx, sy = smooth(self.nx, vx), smooth(self.ny, vy)
            mass = sy @ hist(w) @ sx
            sums = np.stack([sy @ hist(w*values) @ sx for values in rgb.T], axis=2)
            return sums / np.maximum(mass[..., None], 1.e-8), mass

        # Limit red spill into unobserved central paint. A red lamp is only an
        # optional, explicitly inferred bilateral colour cue, never a light state.
        self.profile, _ = moments((~red(rgb)).astype(float), 200., 1.4)
        bilateral, counts = moments(np.ones(len(rgb)), .88, .76)
        confidence = counts / (counts + .0015 * len(data))
        self.symmetric = self.profile + confidence[..., None] * (bilateral-self.profile)

    def sample(self, field, u, v):
        a = np.clip(abs(u), 0, 1) * (self.nx-1)
        b = np.clip(v, 0, 1) * (self.ny-1)
        i = np.minimum(a.astype(int), self.nx-2)
        j = np.minimum(b.astype(int), self.ny-2)
        x, y = (a-i)[:, None], (b-j)[:, None]
        return ((1-y)*((1-x)*field[j, i]+x*field[j, i+1]) +
                y*((1-x)*field[j+1, i]+x*field[j+1, i+1]))


def refine(image, before, after, H, prior, method):
    mask, _ = mask_fields(before, after)
    out = image.copy()
    if not mask.any() or H is None:
        return out
    y, x = np.where(mask)
    u, v = mapped(np.linalg.inv(H), x, y)
    rgb = image[y, x].astype(float)
    active = (abs(u) <= 1.15) & (v >= -.08) & (v <= 1.08) & ~red(rgb)
    extreme = cold(rgb)
    if method == "chroma":
        active &= extreme
        # Luminance-preserving desaturation is the deliberately weak control.
        tone = (rgb @ LUMA)[:, None]
        corrected = tone + .2 * (rgb - tone)
    else:
        check(method in ("profile", "symmetric"), "Unknown colour model")
        mu = prior.sample(getattr(prior, method), u, v)
        error = rgb - mu
        light = (error @ LUMA)[:, None]
        # Keep a bounded portion of the native local light and colour differences.
        residual = (11 * np.tanh(light / 32.) +
                    4 * np.tanh((error-light) / 22.))
        corrected = mu + residual * np.where(extreme[:, None], .24, 1.)
    out[y[active], x[active]] = np.clip(np.rint(corrected[active]), 0, 255).astype(np.uint8)
    return out


def metrics(image, before, after, H):
    mask, seen = mask_fields(before, after)
    rgb = image[mask].astype(float)
    y = rgb @ LUMA
    edge = []
    light = image.astype(float) @ LUMA
    for direction in (-1, 1):
        for axis in (0, 1):
            overlap = mask & np.roll(seen, direction, axis)
            edge.extend(abs(light[overlap] - np.roll(light, direction, axis)[overlap]).tolist())
    info = dict(cold_px=int(cold(rgb).sum()), crushed_px=int((y < 8).sum()),
                bright_px=int((y > 105).sum()), red_px=int(red(rgb).sum()),
                edge_n=len(edge), edge_abs_y=round(sum(edge), 3),
                mean_y=round(float(y.mean()), 2) if len(y) else None)
    grid = np.full((33, 37), np.nan)
    if H is not None:
        v, u = np.indices(grid.shape)
        px, py = mapped(H, (u.ravel()-18)/18, v.ravel()/32)
        x, yy = np.rint(px).astype(int), np.rint(py).astype(int)
        ok = (x >= 0) & (x < 480) & (yy >= 0) & (yy < 320)
        ii = np.flatnonzero(ok)
        ii = ii[mask[yy[ii], x[ii]]]
        grid.ravel()[ii] = light[yy[ii], x[ii]]
    return info, grid


def evaluate(frames, get, prior, store=None):
    history, results = {}, []
    for i in frames:
        _, _, image, before, after, H = get(i)
        mask, seen = mask_fields(before, after)
        row = dict(raw=i, newly_exposed=int(mask.sum()), retained_a13=int(seen.sum()), methods={})
        for name in ("input",) + METHODS:
            out = image if name == "input" else refine(image, before, after, H, prior, name)
            diff = np.any(out != image, axis=2)
            check(not np.any(diff & ~mask), "Leaked colour adjustment")
            record, grid = metrics(out, before, after, H)
            record["changed_px"] = int(diff.sum())
            if name in history:
                prev, old = history[name]
                delta = abs(old-grid)
                record.update(previous_raw=prev, overlap_samples=int(np.isfinite(delta).sum()),
                              abs_luma_delta=round(float(np.nansum(delta)), 3))
            history[name] = (i, grid)
            row["methods"][name] = record
            if store is not None:
                store(i, name, out)
        results.append(row)
    totals = {}
    for name in ("input",) + METHODS:
        all_rows = [r["methods"][name] for r in results]
        accu = {key:sum(r.get(key, 0) for r in all_rows)
                for key in ("cold_px", "crushed_px", "bright_px", "red_px", "changed_px",
                            "edge_n", "edge_abs_y", "overlap_samples", "abs_luma_delta")}
        accu["mean_edge_abs_y"] = round(accu["edge_abs_y"] / max(1, accu["edge_n"]), 3)
        accu["mean_overlap_abs_y"] = round(accu["abs_luma_delta"] / max(1, accu["overlap_samples"]), 3)
        totals[name] = accu
    return dict(references=prior.count, red_reference_pixels=prior.red_count, frames=len(results),
                newly_exposed=sum(r["newly_exposed"] for r in results), changed_outside=0,
                totals=totals, rows=results)


def pixel(path, expected, mode):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, f"Source mismatch {path}")
    with Image.open(io.BytesIO(raw)) as im:
        check(im.format == "PNG" and im.mode == mode and im.size == (480, 320), f"Bad image {path}")
        return np.array(im)


def run(folder, source, output, mode, method, tracks):
    boxes_by_raw = boxes(tracks)
    native = read(folder / "complete.json")
    src = read(source / "complete.json")
    check(output != source and output != folder, "Use a separate output folder")
    for doc in (src, native):
        check(doc["case"] == "a7_delete" and doc["camera"] == "front" and doc["checkpoint"] == MODEL
              and [r["raw"] for r in doc["rows"]] == list(range(199)), "Wrong sequence")
    check(native["probe"] is False and src["method"] == "candidate", "Need a completed candidate")
    output.mkdir(parents=True, exist_ok=True)
    proof = dict(code_sha256=sha(Path(__file__)), source_sha256=sha(source / "complete.json"),
                 native_sha256=sha(folder / "complete.json"), tracks_sha256=TRACK_SHA, mode=mode,
                 method=method, camera="front", checkpoint=MODEL, case="a7_delete")
    write(output / "binding.json", proof)

    def get(i):
        row = native["rows"][i]
        entry = folder / f"raw{i:03}"
        check(read(entry / "receipt.json") == row and row["gold_error"] == 0 and
              row["edit"] == dict(actor="a7", remove=True), "Incorrect native edit")
        def frame(k, mode="RGB"):
            return pixel(entry / k, row["files"][k], mode)
        raw = src["rows"][i]
        base, current = frame("base.png"), frame("native.png")
        image = pixel(Path(raw["path"]), raw["sha256"], "RGB")
        before, after = frame("base_owner.png", "L"), frame("owner.png", "L")
        b = boxes_by_raw[i]
        H = None if b is None else homography(b, row["K"], row["camera"])
        return base, current, image, before, after, H

    references = []
    for i in range(199):
        base, current, _, before, after, H = get(i)
        if H is not None:
            references.append(reference(base, current, before, after, H))
    prior = Prior(references)
    rows = []
    def store(i, name, out):
        if name != mode:
            return
        target = output / f"raw{i:03d}.png"
        if not target.exists():
            tmp = target.with_suffix(".tmp.png")
            Image.fromarray(out).save(tmp, compress_level=3)
            tmp.replace(target)
        digest = sha(target)
        check(np.array_equal(pixel(target, digest, "RGB"), out), "Output mismatch")
        rows.append(dict(raw=i, path=str(target), sha256=digest))
    report = evaluate(range(199), get, prior, store)
    report.update(proof, gating="base owner a7, new owner a13, observed a13 physical box",
                  scope="offline colour only, no new geometry, symmetry is inferred, RGB diagnostics only",
                  cold="B-R>55 and G-R>36, or B-R>80", luma="Rec.709 RGB8 coefficients",
                  temporal="absolute luma difference at common samples on a projected box rear plane")
    write(output / "audit.json", report)
    write(output / "complete.json", dict(proof, audit_sha256=sha(output / "audit.json"), rows=rows))
    print(json.dumps(dict(mode=mode, count=len(rows), totals=report["totals"],
                          sha256=sha(output / "complete.json"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for param in ("native", "candidate", "output"):
        p.add_argument(param, type=Path)
    p.add_argument("--tracks", type=Path, default=SOURCE)
    p.add_argument("--mode", choices=METHODS, default="symmetric")
    p.add_argument("--method", default="candidate")
    a = p.parse_args()
    run(a.native.resolve(), a.candidate.resolve(), a.output.resolve(), a.mode, a.method, a.tracks)
