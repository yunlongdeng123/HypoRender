"""Build a local, network-independent CPU inspection panel from scene-065 receipts.

Run after generating profiles.json, causal.json and geometry.json. Re-run after
the CPU frame receipt and its selected PNGs have been transferred and verified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAGE = ROOT / "deliverables/research/scene065_edit_20261213/ego"
MAP = ROOT / "_remote/hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz"
MAP_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
MODEL_SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAMS = ("front_left", "front", "front_right")
RAW = 70


def require(predicate, details):
    if not predicate:
        raise ValueError(details)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {k: pack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(v) for v in value]
    return value


def road_data():
    """Crop Waymo road boundaries to a local plotting window; preserve line breaks."""
    require(sha(MAP) == MAP_SHA, MAP)
    data = json.loads(gzip.decompress(MAP.read_bytes()))
    roads = []
    for feature in data["features"]:
        line = feature.get("road_line", feature.get("road_edge"))
        if not line:
            continue
        kind = line["type"]
        pts = []
        for point in [*line["polyline"], None]:
            if point and 2200 < point["x"] < 2370 and 1335 < point["y"] < 1399:
                pts.append([round(point["x"], 3), round(point["y"], 3)])
            else:
                if len(pts) > 1:
                    roads.append([kind, [*pts[:-1:2], pts[-1]]])
                pts = []
    frames = data["frames"]
    require(len(frames) == 199 and len(roads) > 5, "Missing local map")
    times = [(f["timestamp_us"] - frames[0]["timestamp_us"]) / 1e6 for f in frames]
    return roads, times


def video(page):
    # Keep the original clip linked to the previous report. No RGB is synthesized.
    root = page.parent / "gpu/single/media"
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(manifest["checkpoint"] == MODEL_SHA, "Wrong baseline")
    src = manifest["cases"]["a9_speed"]["videos"]["base"]["front"]
    require([src[k] for k in ("raw_start", "frames", "fps", "width", "height")]
            == [0, 199, 10, 832, 480] and src["input_size"] == [480, 320], "Video geometry")
    require(sha(root / src["path"]) == src["sha256"], "Original clip checksum")
    return "../gpu/single/media/" + src["path"]


def cpu_media(page, names):
    receipt = page / "checks/cpu.json"
    if not receipt.is_file():
        return {}, {}
    data = json.loads(receipt.read_bytes())
    require(data["raw"] == RAW and data["verified"] is True
            and data["checkpoint"] == MODEL_SHA, "CPU receipt provenance")
    require(data["restored"] is True, "CPU restoration check")
    for what in ("profiles", "causal"):
        require(data["plans"][what] == sha(page / "checks" / (what+".json")), "Stale CPU stills")
    lookup = {(x["case"], x["camera"]): x for x in data["images"]}
    require(len(lookup) == len(data["images"]) == 3*len(names), "CPU view count")
    paths = {}
    for name in names:
        paths[name] = {}
        for cam in CAMS:
            path = page / "media" / f"{name}_{cam}.png"
            slot = lookup[name, cam]
            require(path.name == slot["file"] and sha(path) == slot["sha256"], path)
            with Image.open(path) as im:
                im.load()
                require(im.size == (480, 320) and im.format == "PNG", path)
            paths[name][cam] = path.relative_to(page).as_posix()
    return paths, {n: lookup[n, "front"]["a9_pixels"] for n in names}


def clips(page, names):
    receipt = page / "checks/video.json"
    if not receipt.is_file():
        return {}, {}
    data = json.loads(receipt.read_bytes())
    from clips import verify_index
    verify_index(data, page / "media", all_groups=False)
    require(data["camera"] == "front" and data["checkpoint"] == MODEL_SHA, "CPU sequence source")
    origins = {}
    for group in data["groups"].values():
        for what in ("profiles", "causal"):
            require(group["binding"][what] == sha(page / "checks" / (what+".json")),
                    "Stale video inputs")
        for name, info in group["sources"].items():
            flags = []
            for interval in info["intervals"]:
                source = interval["source"]
                require(interval["start_raw"] == len(flags) and source in ("cpu", "archived_gpu"),
                        "Source interval")
                flags.extend([int(source == "cpu")] * (interval["end_raw"] - len(flags) + 1))
            require(len(flags) == 199 and sum(flags) == info["cpu"] == 199-info["archived_gpu"],
                    "Source count")
            origins[name] = flags
    paths = {}
    for row in data["videos"]:
        name = row["case"]
        require((name in names or name in {"triplet", "counterfactual"}) and name not in paths, name)
        path = page / "media" / row["file"]
        paths[name] = path.relative_to(page).as_posix()
    require(set(origins) == set(paths) - {"triplet", "counterfactual"}, "Video origin list")
    return paths, origins


def collect(page):
    def read(name):
        return json.loads((page / "checks" / (name + ".json")).read_bytes())

    profiles, causal, geo = (read(n) for n in ("profiles", "causal", "geometry"))
    audit = read("causal_check")
    require(audit["all_passed"] is True and
            audit["plan_sha256"] == sha(page / "checks/causal.json"), "Causal verification")
    for record in (profiles, causal, geo):
        require(record["tracks_sha256"] == MAP_SHA and record["checkpoint_sha256"] == MODEL_SHA,
                "Inconsistent scene provenance")
    for name in ["causal.json", "profiles.json"]:
        require(geo["plans"][name] == sha(page / "checks" / name), "Stale geometry")
    require(not set(profiles["branches"]) & set(causal["branches"]), "Repeated branch")
    names = {**profiles["branches"], **causal["branches"]}
    require(set(names) == set(geo["cases"]), "Geometry cases")
    roads, times = road_data()
    require([f["raw"] for f in geo["traffic"]] == list(range(199)), "Traffic clock")
    media, pixels = cpu_media(page, names)
    videos, origins = clips(page, names)
    owner = {}
    if (page / "checks/replay.json").is_file():
        replay = read("replay")
        require(replay["checkpoint"] == MODEL_SHA and replay["verified"], "Stale replay")
        for name in origins:
            owner[name] = replay["cases"][name]["a9_owner_pixels"]
            require(len(owner[name]) == 199, "Unpaired visibility")
    output = dict(roads=roads, times=times, traffic=[r["boxes"] for r in geo["traffic"]],
                  previous=geo["previous_a9_speed"],
                  effect=audit["paired_effects"], control=audit["development"],
                  profiles=list(profiles["branches"]), causal=list(causal["branches"]),
                  video=video(page), raw=RAW, media=media, pixels=pixels,
                  videos=videos, origins=origins, owner=owner, branches={})
    for key, spec in names.items():
        geometry = geo["cases"][key]
        require(len(spec["rows"]) == len(geometry["rows"]) == 199, key)
        rows = []
        for i, (s, g) in enumerate(zip(spec["rows"], geometry["rows"])):
            require(i == s["raw"] == g["raw"], f"{key} clock")
            require(abs(s["gap_m"] - g["ego_to_a9_m"]) < .02, f"{key} gap at {i}")
            require(len(g["a9_xyxy_px"]) == 4, f"{key} projection at {i}")
            rows.append([s["ego_speed_mps"], s["a9_speed_mps"], g["ego_to_a9_m"],
                         s["ego_longitudinal_delta_m"], s["a9_longitudinal_delta_m"],
                         g["a0_to_ego_m"], g["a9_xyxy_px"], g["ego_box"], g["a9_box"]])
        out = dict(label=spec["label"], rows=rows, geometry=geometry["summary"],
                   summary=spec["summary"])
        if key in output["causal"]:
            out.update(delay=spec["delay_frames"], policy=spec["policy"],
                       intervention=spec["intervention"])
        output["branches"][key] = out
    return pack(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify data.js without writing")
    args = p.parse_args()
    data = collect(PAGE)
    payload = ("window.egoData=" + json.dumps(data, ensure_ascii=False, allow_nan=False,
                                              separators=(",", ":")) + ";\n").encode()
    path = PAGE / "data.js"
    if not args.check:
        path.write_bytes(payload)
    require(path.read_bytes() == payload, path)
    print(json.dumps(dict(sha256=sha(path), cases=len(data["branches"]),
                          cpu_images=3 * len(data["media"]), bytes=len(payload))))


if __name__ == "__main__":
    main()
