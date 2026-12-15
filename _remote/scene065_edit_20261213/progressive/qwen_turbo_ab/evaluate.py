"""CPU comparison of five fixed-reference Qwen edits across four exposures.

Run from metric/progressive with drivingeditor Python. --baseline-only checks
the archived 40-step predictions and both native and display-grid composites.
All writes are beside this script, never in the original experiment.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path.cwd().resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

import lateral_assess as shaft
import lateral_qwen_compose as background
import lateral_qwen_vehicle as car
from tri_audit import processed
from tri_cost import KEEP
from tri_observation import MODEL, NATIVE, Scene, digest, png, read, require, sha

cv2.setNumThreads(1)
RAW = (39, 58, 77, 145)
BASE = ROOT / "quick_qwen01"
COMPOSITE = "a2dbcfa63081405b959776a7ed1d65ebdfbd1a70b9e51f94d0122a006e4e7cf3"
SAMPLING = dict(negative_prompt=None, output_resolution=1024, use_kv_cache=True, true_cfg_scale=1.)
SIGMAS = [1., .978453, .95418, .926626, .89508, .845148, .704534, .414568]
VERSIONS = {
    "base": (BASE, 40, "Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3"),
    "turbo": (OUT / "turbo", 8, "Qwen/Qwen-Image-2.1-Turbo", "fc13ba1986fcb905854dc8de2f52eee395f49b5b"),
}


def pixels(a):
    return digest(a.tobytes())


def export(files, name, a):
    dest = OUT / "media" / (name + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.open("xb") as stream:
            Image.fromarray(a).save(stream, "PNG")
    h = sha(dest)
    w, height = a.shape[1], a.shape[0]
    require(np.array_equal(a, png(dest, h, size=(w, height))), "Changed media " + name)
    files[dest.relative_to(OUT).as_posix()] = dict(sha256=h, rgb_sha256=pixels(a),
        width=w, height=height, bytes=dest.stat().st_size)


def prediction(name, old, layers, raw, layer):
    """Bind both runs to the previously verified primary/reference and prompt."""
    root, steps, model, revision = VERSIONS[name]
    tag = "vehicle" if layer == "a10" else "static"
    reference = old[tag]["inference"]
    folder = root / reference["run"]
    plan = read(folder / "manifest.json", reference["manifest_sha256"] if name == "base" else None)
    job, = [j for j in plan["jobs"] if j["raw"] == raw and j["layer"] == layer]
    src = layers[tag]
    require(job["group"] == "C" and job["bypass"] is None and plan["history_disabled"]
            and plan["checkpoint_sha256"] == src["checkpoint"] == MODEL
            and job["prompt"] == src["prompt"] and plan["seed"] == 42
            and plan["num_inference_steps"] == steps and plan["sampling"] == SAMPLING,
            f"Unexpected manifest {name} {raw} {layer}")
    recipe = plan["model_recipe"]
    require(recipe["model"] == model and recipe["revision"] == revision, "Model identity")
    primary, fixed = job["primary"], plan["references"][layer]
    image = folder / job["output"]
    meta = image.with_suffix(".json")
    receipt = read(meta, reference["receipt_sha256"] if name == "base" else None)
    call = receipt["effective_call"]
    ordered = [dict(role="current_geometry", path=primary), dict(role="fixed_appearance", path=fixed)]
    require(receipt["status"] == "prediction_complete" and receipt["raw_prediction_before_postprocessing"]
            and call["job"] == receipt["job"] == job and call["prompt"] == job["prompt"]
            and call["ordered_images"] == ordered and call["seed"] == 42
            and not call["history_candidates"] and not call["history_fallback_to_C"]
            and call["sampling"] == SAMPLING and call["model_recipe"] == recipe
            and call["num_inference_steps"] == receipt["num_steps"] == len(receipt["timesteps"]) == steps
            and np.isfinite(receipt["timesteps"]).all() and np.all(np.diff(receipt["timesteps"]) < 0),
            "Unverified Qwen call " + str(meta))
    if name == "turbo":
        require(np.allclose(receipt["timesteps"], np.array(SIGMAS) * 1000, atol=.001, rtol=0),
                "Turbo schedule")
    require(image == folder / f"groups/C/{layer}/raw{raw:03d}.png", "Unexpected output")
    input_sha = reference["primary_sha256"]
    fixed_sha = reference["reference_sha256"]
    binding = job["new_source_binding"]
    require(sha(folder / primary) == binding["input_sha256"] == input_sha
            and sha(folder / fixed) == binding["fixed_reference_sha256"] == fixed_sha
            and binding["camera"] == "front_left"
            and binding["proof"] == (car.PIN if layer == "a10" else background.PIN),
            "Changed primary or reference")
    with Image.open(folder / primary) as inp, Image.open(folder / fixed) as ref, Image.open(image) as pred:
        size = (768, 384) if layer == "a10" else (1536, 1024)
        require(inp.size == pred.size == size and pred.mode == "RGBA" and pred.format == "PNG"
                and call["actual_image_metadata"] == [dict(mode=x.mode, size=list(x.size)) for x in (inp, ref)],
                "Unexpected input or output dimensions")
        a, b, c = (np.array(x.convert("RGB")) for x in (inp, ref, pred))
        alpha = list(pred.getchannel("A").getextrema())
    if name == "base":
        require(sha(image) == reference["prediction_sha256"] and pixels(c) == reference["rgb_sha256"],
                "Archived prediction changed")
    entries = [json.loads(x) for x in (folder / "session/memory.jsonl").read_text().splitlines() if x]
    mem, = [r for r in entries if r["raw"] == raw and r["layer"] == layer]
    require(mem["receipt_sha256"] == sha(meta) and mem["status"] == "prediction_complete"
            and mem["steps"] == mem["transformer_forwards"] == steps
            and mem["vae_inputs"] == 2 and mem["kv_released_bytes"] > 0, "KV or VAE profile")
    common = dict(primary_sha256=input_sha, reference_sha256=fixed_sha,
                  primary_rgb=pixels(a), reference_rgb=pixels(b), ordered_roles=[i["role"] for i in ordered],
                  prompt_sha256=digest(call["prompt"].encode()), input_metadata=call["actual_image_metadata"],
                  inputs_vae=receipt["condition_vae"], runtime=receipt["runtime"]["versions"],
                  cache={k: mem[k] for k in ("mode", "cache_hits", "cache_misses", "text_calls")})
    trace = dict(manifest_sha256=sha(folder / "manifest.json"), receipt_sha256=sha(meta),
                 prediction_sha256=sha(image), rgb_sha256=pixels(c), discarded_alpha=alpha)
    return a, b, c, common, trace


def delta(a, b, mask):
    """RGB errors and local SSIM only where the full Gaussian window is inside the mask."""
    diff = a[mask].astype(float) - b[mask]
    mse = np.mean(diff ** 2)
    inner = cv2.erode(mask.astype("uint8"), np.ones((11, 11), "uint8"),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    x, y = a.astype(float), b.astype(float)
    def g(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)
    u, v = g(x), g(y)
    c1, c2 = 2.55 ** 2, 7.65 ** 2
    s = ((2*u*v + c1) * (2*(g(x*y)-u*v) + c2)) / (
         (u*u+v*v+c1) * (g(x*x)-u*u + g(y*y)-v*v + c2))
    return dict(pixels=int(mask.sum()), mae=shaft.rnd(np.abs(diff).mean()),
                psnr_db=shaft.rnd(10*math.log10(255**2/mse)) if mse else None,
                ssim_pixels=int(inner.sum()), ssim_rgb=round(float(s[inner].mean()), 6) if inner.any() else None)


def gradient(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    magnitude = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 8
    return shaft.rnd(magnitude[mask].mean())


def pole_scores(display):
    """Same raw058 input images and ROI as quick_patch_measure, with no downstream predictions."""
    source = read(ROOT / "lateral_actual01/right025/front_left/0/pair.json")
    pair = read(KEEP / "pairs/keep/CAM_FRONT_LEFT/w000_120.json", source["keep_pair_sha256"])
    ref = pair["rows"][58]
    require(ref["raw"] == 58 and ref["source"] == source["rows"][58]["source"]
            and source["rows"][58]["condition"]["rgb_sha256"] == pixels(display["native"]),
            "Pole input mismatch")
    images = dict(display, photo=shaft.pixels(ref["source"]), unshifted=shaft.pixels(ref["condition"]))
    x, y, w, h = 32, 112, 224, 160
    original = shaft.Y
    try:
        shaft.Y = np.arange(4, h-4)
        tracks = {k: shaft.tracks(a[y:y+h, x:x+w], 155-x) for k, a in images.items()}
    finally:
        shaft.Y = original
    photo = tracks["photo"][0]
    target = tracks["native"][0]
    nominal = target - tracks["unshifted"][0]
    use = np.isfinite(nominal + photo) & (abs(nominal) > 4)
    def med(v):
        return shaft.rnd(np.median(v)) if len(v) else None
    result = dict(roi_xywh=[x,y,w,h], target_dx_px=med(nominal[use]))
    for k, (p, width) in tracks.items():
        ok = use & np.isfinite(p)
        dx = (p-photo)[ok]
        result[k] = dict(rows=int(ok.sum()), dx=med(dx), retained=med(dx/nominal[ok]),
                         axis_error=med(abs(p[ok]-target[ok])), width=med(width[ok]))
    return result


def main(baseline_only):
    names = ["base"] if baseline_only else ["base", "turbo"]
    prior = read(BASE / "composite/complete.json", COMPOSITE)
    layers = dict(static=read(BASE / "static/complete.json", background.PIN),
                  vehicle=read(BASE / "vehicle/manifest.json", car.PIN))
    require(prior["verified"] and prior["recam"] is False and prior["checkpoint"] == MODEL
            and [r["raw"] for r in prior["rows"]] == list(RAW)
            and layers["static"]["reference_raw"] == 70 and layers["vehicle"]["reference_raw"] == 146,
            "Four-frame baseline")
    report = dict(case="right025", camera="front_left", checkpoint=MODEL, baseline_only=baseline_only,
                  recam=False, seed=42, sampling=SAMPLING, composite_sha256=COMPOSITE,
                  versions={k: dict(steps=VERSIONS[k][1], model=VERSIONS[k][2], revision=VERSIONS[k][3])
                            for k in names}, code_sha256=sha(__file__), rows=[], files={},
                  native_wh=[480,320], display_wh=[832,480], static_reference_raw=70,
                  vehicle_reference_raw=146, static_mask="native 35K owner == 0",
                  ssim="RGB, 11x11 Gaussian sigma=1.5, full support inside static mask",
                  gradient="Mean grayscale Sobel magnitude / 8 over the static mask",
                  comparison="base is a model reference. Photo metrics only at raw145.")
    files = report["files"]
    scene = Scene("right025")
    for old in prior["rows"]:
        raw = old["raw"]
        key = f"{raw:03d}"
        folder = car.RAW / ("raw" + key)
        receipt = read(folder / "receipt.json")
        scene.calibration(raw, "front_left", receipt)
        same = np.linalg.norm(receipt["edit"]["ego_delta"]) < 1e-8
        require(same == old["identity_pose"] == (raw == 145), "Exposure pose")
        native = png(folder / "native.png", old["native_sha256"], size=NATIVE)
        owner = png(folder / "owner.png", receipt["files"]["owner.png"], True, NATIVE)
        mask = owner == 0
        row = dict(raw=raw, same_pose=bool(same), inputs={}, static={}, vehicle={},
                   static_pixels=int(mask.sum()), protected_pixels=int((~mask).sum()))
        composite = {"native": native}
        for layer in (["static","a10"] if raw == 145 else ["static"]):
            label = "car" if layer == "a10" else layer
            traces = {}
            for name in names:
                primary, ref, pred, common, traces[name] = prediction(name, old, layers, raw, layer)
                if name == "base":
                    row["inputs"][label] = common
                    export(files, key + "/" + label + "_native", primary)
                    export(files, label + "_ref", ref)
                require(common == row["inputs"][label], "Changed conditions or cache " + key + "/" + label)
                export(files, key + "/" + label + "_" + name, pred)
                if layer == "static":
                    composite[name], info = background.compose(raw, pred)
                    require(np.array_equal(composite[name][~mask], native[~mask]), "Static layer spill")
                    if name == "base":
                        require(info["composite_rgb"] == old["static"]["composite_rgb"], "Static replay")
                    row["static"][name] = info
                else:
                    composite[name], info = car.compose(composite[name], pred)
                    require(info["outside"] == 0, "Vehicle spill")
                    row["vehicle"][name] = info
            row["inputs"][label]["predictions"] = traces

        display = {k: processed(a) for k, a in composite.items()}
        archived = png(old["source"]["path"], old["source"]["sha256"])
        require(pixels(display["native"]) == old["condition"]["rgb_sha256"]
                and pixels(composite["base"]) == old["native_composite_rgb_sha256"]
                and pixels(display["base"]) == old["source"]["rgb_sha256"]
                and np.array_equal(display["base"], archived), "40-step replay mismatch " + key)
        row["base_replay_exact"] = True
        row["native_rgb_sha256"] = {k:pixels(a) for k, a in composite.items()}
        for name, a in display.items():
            export(files, key + "/" + name, a)
        row["static_vs_base"] = {k:delta(a, composite["base"], mask)
                                 for k, a in composite.items() if k != "base"}
        row["static_gradient"] = {k:gradient(a, mask) for k, a in composite.items()}
        if raw == 58:
            report["pole"] = pole_scores(display)
        if raw == 145:
            source = scene.photos[145, "front_left"]
            photo = png(source["image"], source["input_sha256"]["image"], size=NATIVE)
            export(files, key + "/photo", processed(photo))
            row["static_vs_photo"] = {k:delta(a, photo, mask) for k, a in composite.items()}
            row["static_gradient"]["photo"] = gradient(photo, mask)
            report["a10"] = dict(native=row["vehicle"]["base"]["native"],
                                 photo=row["vehicle"]["base"]["photo"],
                                 **{k:row["vehicle"][k]["output"] for k in names})
        report["rows"].append(row)
        print("verified", raw, row["static_vs_base"], row["static_gradient"], flush=True)
    report["verified"] = True
    destination = OUT / ("quality_baseline.json" if baseline_only else "quality.json")
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(destination)
    print(destination, sha(destination), len(files), report["pole"], report["a10"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    main(parser.parse_args().baseline_only)
