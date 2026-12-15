"""Verified actual-camera sources and repaired 35K conditions for scene-065.

The caller owns the sampler identity and pair.json. This adapter can only
prepare the condition PNGs of the two original 121-frame windows.
"""
from pathlib import Path

import numpy as np
from PIL import Image

import lateral_sample as original
from tri_observation import Scene, NATIVE, CANVAS, digest, png, read, sha, require


def surface_pair(base, st, files=False, prepare=False):
    """Return a dict. prepare=False never writes. files=True also audits the sensor and ownership."""
    case, cam = "right025", "front_left"
    here = original.HERE
    base = Path(base)
    require(type(st) is int and st in (0, 78) and __debug__, "Expected a full lateral window")
    require(base == here/"lateral_surface02"/case/cam and base.resolve() == base, "Unexpected destination")
    source = here/"lateral_surface01"/case/cam
    manifest = source/"complete.json"
    pin = "7a5441f15b09ba3e3efa7d31056cd80f11301cb15bc1016fb10866d41468dcc9"
    require(manifest.resolve(strict=True) == manifest, "Unexpected repair location")
    release = read(manifest, pin)
    review = source.parents[1]/"review.json"
    require(release["review"] == str(review) and review.resolve(strict=True) == review and
            release["script_sha256"] == sha(here/"lateral_surface.py"), "Repair provenance")
    audit = read(review, release["review_sha256"])
    pair = original.material(case, cam, st, files)
    root = here/"gpu_runs"/"right025_full01"
    native = root/"native"/case/cam
    prior = read(native/"complete.json", release["native_sha256"])
    require(audit["verified"] and release["verified"] and not release["recam"] and
            release["method"] == "lateral_surface" and release["case"] == case and release["camera"] == cam
            and audit["checkpoint"] == release["checkpoint"] == pair["checkpoint_sha256"] == original.MODEL
            and release["script_sha256"] == audit["script_sha256"]
            and release["native_sha256"] == pair["native_capture_sha256"]
            and len(release["rows"]) == release["frames"] == 199 and release["fps"] == pair["fps"] == 10
            and pair["root"] == str(root) and pair["frame_count"] == len(pair["rows"]) == 121
            and pair["code"] == original.code(), "Unverified surface or source")
    old_inputs = original.key_folder(case, cam, st)/"inputs"
    sensor = original.KEEP/"prepared/keep/CAM_FRONT_LEFT/source"
    dest = base/str(st)/"conditions"
    require(dest.resolve() == dest, "Unexpected conditions directory")
    scene = Scene(case) if files else None
    rows = []
    for j, row in enumerate(pair["rows"]):
        i = st+j
        rec, old = release["rows"][i], prior["rows"][i]
        name = f"raw{i:03d}"
        path = source/(name+".png")
        out = dest/(name+".png")
        photo = sensor/(name+".png")
        render = old_inputs/"frames"/(name+".png")
        image = native/name/"native.png"
        require(row["key"] == name and row["raw"] == rec["raw"] == old["raw"] == i and
                rec["native_sha256"] == row["input_sha256"] == old["files"]["native.png"]
                and rec["native_rgb_sha256"] == old["rgb"] and rec["path"] == str(path)
                and row["source"]["path"] == str(photo) and row["condition"]["path"] == str(render)
                and all(p.resolve(strict=True) == p for p in (image, path, photo, render))
                and out.resolve() == out and not out.is_symlink(), "Wrong exposure, path or capture")
        repaired = png(path, rec["sha256"], size=NATIVE)
        require(digest(repaired.tobytes()) == rec["rgb_sha256"], "Repaired pixel mismatch")
        expected = original.prep.processed(Image.fromarray(repaired))
        expected_hash = original.window.rgb_sha(expected)
        if prepare and not out.exists():
            temp = out.with_suffix(".partial.png")
            require(not temp.exists() and not temp.is_symlink(), "Occupied temporary PNG")
            original.prep.save_checked(expected, out)
        require(out.resolve(strict=True) == out and out.is_file(), "Missing prepared condition")
        encoded = sha(out)
        actual = png(out, encoded, size=CANVAS)
        require(np.array_equal(actual, np.asarray(expected)) and digest(actual.tobytes()) == expected_hash
                and expected_hash != row["source"]["rgb_sha256"], "Incorrect ReCam condition")
        unchanged = rec["route"] == "native"
        require(unchanged == (rec["changed"] == 0) == (rec["sha256"] == rec["native_sha256"])
                and (not unchanged or expected_hash == row["condition"]["rgb_sha256"]),
                "Native fallback changed")
        if files:
            require(rec["timestamp_us"] == scene.timestamps[i], "Exposure clock mismatch")
            v = scene.photos[i, cam]
            rgb = png(v["image"], v["input_sha256"]["image"], size=NATIVE)
            require(original.window.rgb_sha(original.prep.processed(Image.fromarray(rgb)))
                    == row["source"]["rgb_sha256"], "Source is not the original measured image")
            before = png(image, rec["native_sha256"], size=NATIVE)
            changed = np.any(repaired != before, axis=2)
            require(digest(before.tobytes()) == rec["native_rgb_sha256"]
                    and int(changed.sum()) == rec["changed"], "Repair support changed")
            if not unchanged:
                owner = png(image.parent/"owner.png", old["files"]["owner.png"], True, NATIVE)
                require((rec["route"] == "pole" and np.all(owner[changed] == 0))
                        or (rec["route"] == "vehicles" and np.isin(owner[changed],
                            [scene.owner_ids["a10"], scene.owner_ids["a1"]]).all()), "Foreign owner changed")
        target = dict(path=str(out), sha256=encoded, rgb_sha256=expected_hash,
                      width=CANVAS[0], height=CANVAS[1])
        rows.append(dict(row, condition=target, input_sha256=rec["sha256"]))
    require(sha(manifest) == pin and sha(old_inputs/"pair.json") == pair["edited_pair_sha256"],
            "Input changed during preparation")
    return dict(pair, surface_sha256=pin, route="scene065_lateral_surface_v2",
                method="actual_to_surface_35k", rows=rows)
