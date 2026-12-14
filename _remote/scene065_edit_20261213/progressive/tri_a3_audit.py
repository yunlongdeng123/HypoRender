"""Read-only CPU check of the paired a3 deletion and six frozen C predictions.

    python -B tri_a3_audit.py gpu_runs/delete_a3_full01

All original assets and metadata remain untouched. Prints JSON on stdout.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

import a3_reference as ref
from a3_reference import CASE, CAMERAS, adapter, c, q, read, require, sha, pixels, rgb8
import a3_pair
import a3_sequence
from line_audit import measure
import schedule as s
import tri_a3_surface as surface
from recam_bridge import prep

# The original root also has a capture.py with a different state convention.
spec = importlib.util.spec_from_file_location("progressive_capture", Path(__file__).with_name("capture.py"))
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def inputs(root):
    pin = capture.manifest(root, CASE, False)
    sequence = a3_sequence.run(root)
    require(sequence["native_sha256"] == pin and not sequence["changed"]["front_left"]
            and not sequence["original_visible"]["front_left"]
            and s.MODEL == q.SHA, "Changed left control, run or 35K model")
    table = {cam:read(root/"native"/CASE/cam/"complete.json")["rows"] for cam in CAMERAS}
    tag = str(adapter._catalog()["a3"])
    counts = {}
    for cam, rows in table.items():
        active = [r for r in rows if r["source"][tag]["n"]]
        require(all(r["changed"] for r in active), "Unexpected no-op in visible frames")
        counts[cam] = dict(qwen=len(active), native=len(rows)-len(active),
            supplement=sum("layers.npz" not in r["files"] for r in active),
            native_with_changed_rgb=sum(bool(r["changed"] and not r["source"][tag]["n"]) for r in rows))
    return sequence, table, counts


def proposal(out, job, layers):
    delta = c.aligned_delta(q.rgb(out / job["output"]), q.rgb(out / job["primary"]))
    full, _ = c.visible_transfer(layers, delta)
    require(np.isfinite(full).all(), "Invalid visible C composite")
    return rgb8(full)


def composite(entry, row, cam, out, job):
    """Compute original visible C in this camera, then restrict its support."""
    raw = row["raw"]
    tag = adapter._catalog()["a3"]
    native, layers = ref.validate_layers(entry, row, tag)
    require(layers is not None and job["raw"] == raw, "Ineligible prediction")
    binding = job["new_source_binding"]
    require(binding["camera"] == cam and binding["case"] == CASE and binding["raw"] == raw
            and binding["timestamp"] == row["exposure"] and binding["checkpoint_sha256"] == q.SHA
            and binding["static_rgb_sha256"] == q.pixel_sha(rgb8(layers["static_rgb"]))
            and binding["fixed_reference_sha256"] == q.FIXED, "Foreign static prediction")
    full = proposal(out, job, layers)
    static = layers["static_visible"]
    base = pixels(entry/"base.png", "RGB")
    was = pixels(entry/"base_owner.png", "L") == tag
    target = pixels(entry/"owner.png", "L")
    dynamic = (target != 0) | (layers["alpha"] - static > .01) | (static <= 0)
    blocked, radius = surface.support_geometry(raw, cam)
    edited, stats = surface.refine(base, native, full, blocked, radius, was=was, dynamic=dynamic)
    changed = (edited != native).any(axis=-1)
    require((edited[dynamic] == native[dynamic]).all() and (full[static<=0] == native[static<=0]).all()
            and not stats["added_bright_pixels"] and not stats["beyond_envelope"]
            and not stats["protected_changed"], "Foreground leakage or new bright marking")
    stats.update(peer_changed=int((changed & blocked).sum()), dynamic_changed=int((changed & dynamic).sum()),
                 peers_in_full=int(((full != native).any(axis=-1) & blocked).sum()),
                 target_a3_pixels=int((target == tag).sum()), visible_a3_before=row["source"][str(tag)]["n"])
    if cam == "front_right" and raw == 90:
        mask = measure(base,native,full,return_mask=True)
        stats.update(original_white_band=int(mask.sum()), retained_white_band=int(changed[mask].sum()))
    # Test the actual resize/crop entry; the final ReCam windows have separate receipts.
    target = prep.processed(Image.fromarray(edited))
    require(target.mode == "RGB" and target.size == (832,480), "ReCam input transform")
    return edited, dict(stats, visible_c_rgb=q.pixel_sha(full), refined_rgb=q.pixel_sha(edited),
                        recam_input_rgb=prep.rgb_sha(target))


def audit(root, sequence, table, counts):
    probe = root.parent/"delete_a3_probe01"
    require(read(root/"binding.json")["previous"] == sha(probe/"complete.json"), "Wrong native probe")
    previous = a3_pair.audit(probe)
    checks = []
    for pair in previous["pairs"]:
        raw = pair["raw"]
        for cam in CAMERAS:
            row = table[cam][raw]
            entry = root/"native"/CASE/cam/c.key(raw)
            out = probe/a3_pair.FOLDERS[cam][raw]
            job, = [j for j in read(out/"manifest.json")["jobs"] if j["raw"] == raw]
            # NPZ archives can have different byte timestamps. Float data must match.
            old = probe/"native"/CASE/cam/c.key(raw)
            with np.load(entry/"layers.npz",allow_pickle=False) as x, np.load(old/"layers.npz",allow_pickle=False) as y:
                require(all(np.array_equal(x[n],y[n]) for n in capture.STATIC), "Foreign visible contribution")
            require(all(row["files"][name] == sha(old/name) for name in
                        ("base.png","native.png","owner.png","base_owner.png","static.png")),
                    "Probe and full capture disagree")
            _, stats = composite(entry,row,cam,out,job)
            ref_rgb = pair[cam]["qwen"]
            require(stats["visible_c_rgb"] == ref_rgb["rgb_sha256"], "Original composite not reproduced")
            checks.append(dict(camera=cam, raw=raw, prediction_rgb=ref_rgb["prediction_rgb_sha256"],
                               primary_rgb=ref_rgb["primary_rgb_sha256"], **stats))
    by_key = {(r["camera"],r["raw"]):r for r in checks}
    line = by_key["front_right",90]
    ok = (line["original_white_band"] > 0 and line["retained_white_band"] == 0 and
          all(r["dark_refined"] < r["dark_native"] for r in (by_key["front",70],line)))
    return dict(case=CASE, checkpoint=q.SHA, verified=ok, paired_frames=sequence["paired_frames"],
                native_sha256=sequence["native_sha256"], original_visible=sequence["original_visible"],
                original_paired=sequence["originally_visible_in_both"], counts=counts, results=checks,
                fixed_reference=q.FIXED, old_calls=previous["qwen_calls"], new_calls=0, recam=False,
                mask="source dominant a3 owner, before the 0.15 alpha filter",
                checks="Exact 35K visible-C replay, protected peers, raw090 marking, raw070/090 dark pixels",
                human_verdict=None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    folder = p.parse_args().root.resolve(strict=True)
    doc = audit(folder, *inputs(folder))
    print(json.dumps(doc, allow_nan=False))
    require(doc["verified"], "Diagnostic check failed")

