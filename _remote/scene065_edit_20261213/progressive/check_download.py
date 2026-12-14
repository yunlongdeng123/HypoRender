"""Verify downloaded reviews offline. Run again after receiving more files.

The immutable input hashes are checked on every pass. Only a new or changed
video, verifier or FFmpeg binary requires another full RGB and YUV decode.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

import gpu_review as review
from schedule import CAM, CHECKS, MODEL, require

PAGE = CHECKS.parent / "gpu"
sha = review.sha


def items(path, doc):
    case = doc["case"]
    require(doc["verified"] is True and case in review.KEYS and doc["checkpoint"] == MODEL,
            "Unverified manifest " + path.name)
    if path.name.startswith("qwen_"):
        require(case == "delete_a3" and doc["camera"] in ("front", "front_right")
                and doc.get("seed", 42) == 42 and doc.get("num_inference_steps", 40) == 40,
                "Qwen recipe")
        for row in doc["rows"]:
            require(row["raw"] in review.KEYS[case], "Unexpected Qwen frame")
            if row["route"] != "native_no_dominant_a3":
                require(row["route"] == "static_c", "Unexpected Qwen route")
                yield row["file"], row["sha256"]
        return
    require(type(doc["probe"]) is bool and type(doc["recam"]) is bool
            and type(doc["baseline"]) is bool and doc["training"] == 0, "Invalid capture metadata")
    phase = "probe" if doc["probe"] else "full"
    require(re.fullmatch(case + "_" + phase + r"[0-9]+\.json", path.name), "Wrong run " + path.name)
    if doc["probe"]:
        for row in doc["rows"]:
            for prefix in ("", "log_"):
                yield row[prefix+"file"], row[prefix+"sha256"]
    else:
        require(doc["probe_replay_matches"] == len(review.KEYS[case])*len(CAM), "Probe replay")
        if doc["recam"]:
            window = doc["windows"]
            require(window["first_of_second"] == 99 and len(window["overlap_mae"]) == 43
                    and set(window["formal"]) == {"0", "78"} and window["cuda_smoke_s"] >= 600,
                    "ReCam window receipt")
        for v in doc["videos"]:
            yield v["file"], v["sha256"]


@contextmanager
def cached_decoders(cache, digests):
    """Keep review.check's normal manifest, SHA, dimensions and stream checks."""
    original = review.CLIPS

    def adapter(lib):
        def decode(exe, path, width):
            key = digests[path.name]
            if key not in cache:
                print("Decoding", path.name, flush=True)
                report = lib.decode(exe, path, width)
                cache[key] = dict(width=width, height=lib.H, **report)
            entry = cache[key]
            require((entry["width"], entry["height"]) == (width, lib.H), "Cached dimensions")
            return {name: entry[name] for name in ("decoded_yuv_sha256", "decoded_rgb_sha256")}
        return SimpleNamespace(W=lib.W, H=lib.H, decode=decode)

    review.CLIPS = {k: adapter(lib) for k, lib in original.items()}
    try:
        yield
    finally:
        review.CLIPS = original


def verify(page=PAGE, ffmpeg=None):
    checks = page/"checks"
    media = (page/"media").resolve(strict=True)
    require(media.drive.upper() == "D:" and media.is_dir() and checks.is_dir(), "Expected D: media")
    target = checks/"decoded.json"
    exe = review.native.ffmpeg_path(ffmpeg)
    tools = dict(ffmpeg=review.native.ffmpeg_version(exe), binary=sha(Path(exe)),
                 checker=sha(Path(__file__)), review=sha(Path(review.__file__)),
                 clips=sha(Path(review.native.__file__)), schedule=sha(Path(review.s.__file__)))
    previous = review.read(target) if target.exists() else {}
    if previous.get("tools") != tools or previous.get("verified") is not True:
        previous = {}
    cache = previous.get("streams", {})
    results, digests, manifests = {}, {}, {}
    with cached_decoders(cache, digests):
        for path in sorted(checks.glob("*.json")):
            if path == target or path.name.startswith("tri_"):
                continue
            raw = path.read_bytes()
            doc = json.loads(raw)
            if not isinstance(doc, dict) or "case" not in doc or "rows" not in doc:
                continue
            digest = review.native.sha(raw)
            manifests[path.name] = digest
            assets = set()
            for name, expected in items(path, doc):
                require(re.fullmatch(r"[a-zA-Z0-9_.-]+\.(png|mp4)", name), "Unsafe media path")
                source = media/name
                if name not in digests:
                    require(source.is_file() and not source.is_symlink(), "Missing " + name)
                    digests[name] = sha(source)
                require(digests[name] == expected, "Changed media " + name)
                assets.add(name)
            old = previous.get("reviews", {}).get(path.name, {})
            if old.get("verified") is True and old.get("review_sha256") == digest:
                results[path.name] = old
                continue
            print("Checking", path.name, len(assets), "files", flush=True)
            if path.name.startswith("qwen_"):
                for name in assets:
                    require(name.endswith(".png"), "Expected Qwen PNG")
                    review.image(media/name)
                result = dict(case=doc["case"], verified=True, review_sha256=digest,
                              decoded={}, pngs=len(assets))
            else:
                with tempfile.TemporaryDirectory(prefix="review_", dir=media.parent) as tmp:
                    folder = Path(tmp)
                    (folder/"review.json").write_bytes(raw)
                    for name in assets:
                        os.link(media/name, folder/name)
                    result = review.check(folder, exe)
            results[path.name] = result
        path=checks/"tri_delivery.json"
        if path.exists():
            raw=path.read_bytes()
            tri=json.loads(raw)
            require(tri["checkpoint"]==MODEL,"Wrong 35K release")
            manifests[path.name]=review.native.sha(raw)
            streams={}
            for case,scenario in tri["cases"].items():
                require(case in review.KEYS,"Unexpected scene")
                for cam,v in scenario["streams"].items():
                    name=v["file"]
                    require(cam in CAM and name==f"{case}_{cam}_recam.mp4" and v["source"]=="ReCam"
                            and v["frames"]==199 and v["fps"]==10 and v["camera"]==cam and v["case"]==case
                            and v["receipt"]==f"tri_stream_{case}_{cam}.json"
                            and sha(checks/v["receipt"])==v["stream_sha256"],"Unknown ReCam stream")
                    require(not (media/name).is_symlink() and sha(media/name)==v["sha256"]
                            and digests.setdefault(name,v["sha256"])==v["sha256"],"ReCam SHA")
                    stats=review.CLIPS["recam"].decode(exe,media/name,832)
                    require(all(v[k]==v["local_decoded"][k]==x for k,x in stats.items()),"ReCam decode drift")
                    streams[name]=dict(rgb_exact=True,**stats)
            results[path.name]=dict(verified=True,review_sha256=manifests[path.name],decoded=streams)
            for case,scenario in tri["cases"].items():
                alt=checks/f"tri_aligned_{case}.json"
                if not alt.exists():
                    continue
                doc=review.read(alt)
                require(doc["case"]==case and doc["checkpoint"]==MODEL and doc["accepted"] and
                    doc["raw_audit_sha256"]==scenario["audit"]["sha256"] and doc["verified"]
                    and doc["sync_pass"] and doc["cross_view_pass"],"Unbound correction")
                manifests[alt.name]=sha(alt)
                streams={}
                for cam in CAM:
                    v=doc["videos"][cam]
                    name=v["file"]
                    require(name==f"{case}_{cam}_aligned.mp4" and v["method"]=="aligned" and
                            v["frames"]==199 and v["fps"]==10 and v["camera"]==cam and v["case"]==case and
                            not (media/name).is_symlink() and sha(media/name)==v["sha256"] and
                            digests.setdefault(name,v["sha256"])==v["sha256"],"Aligned video mismatch")
                    stats=review.CLIPS["recam"].decode(exe,media/name,832)
                    require(all(v[k]==x for k,x in stats.items()),"Aligned decode drift")
                    streams[name]=dict(rgb_exact=True,**stats)
                results[alt.name]=dict(verified=True,review_sha256=manifests[alt.name],decoded=streams)
    require(results and all(sha(checks/name) == digest for name, digest in manifests.items()),
            "Missing or changed review. Retry after download")
    videos = {name: digest for name, digest in digests.items() if name.endswith(".mp4")}
    decoded = {name: row for result in results.values() for name, row in result["decoded"].items()}
    require(set(decoded) == set(videos), "Incomplete decode")
    summary = dict(manifests=len(results), pngs=len(digests)-len(videos), videos=len(videos),
                   frames=199*len(videos), yuv_exact=len(decoded),
                   rgb_exact=sum(v["rgb_exact"] for v in decoded.values()))
    receipt = dict(verified=True, checkpoint=MODEL, tools=tools, summary=summary, reviews=results,
                   streams={key: cache[key] for key in videos.values()})
    if receipt != previous:
        review.save(target, receipt)
    print(target, summary, flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=PAGE)
    parser.add_argument("--ffmpeg")
    args = parser.parse_args()
    verify(args.page, args.ffmpeg)
