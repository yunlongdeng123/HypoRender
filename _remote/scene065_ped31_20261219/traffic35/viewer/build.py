"""Build one local, offline HTML page. Never copy, transform or embed camera files.

python -B build.py --out path/to/report
python -B build.py --out path/to/report --manifest .../manifest.json --media .../media
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
BRANCHES = ("plain", "yield")
VIEWS = ("left", "front", "right", "observer")
ACTORS = ("a9", "a20", "ped31")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def tracks(pair, road):
    """Use the project's map frame for BEV only. Raw world poses stay in pair.json."""
    require((pair["fps"], pair["raw_start"]) == (10, 70), "Expected scene-065 at 10 Hz")
    require((pair["seed"], pair["draw"]) == (113, 0), "Expected published sample")
    require(pair["bev_origin_xy"] == road["origin"], "Map projection mismatch")
    require([pair["dims"][a][:2] for a in ACTORS] == road["dims"], "Different actor dimensions")
    result = {}
    for branch in BRANCHES:
        record = pair["branches"][branch]
        require(record["first_contact"] == (68 if branch == "plain" else None), "Unexpected contact timing")
        frames = record["frames"]
        require(len(frames) == 81, "Expected 81 matched states")
        rows = []
        for index, f in enumerate(frames):
            require((f["step"], f["raw"]) == (index, index + 70) and
                    math.isclose(f["t"], index / 10, abs_tol=1e-5), "Trajectory frame mismatch")
            dx, dy = [delta - origin for delta, origin in zip(f["map_offset"], road["origin"])]
            row = []
            for label in ACTORS:
                actor = f[label]
                row.append([round(actor["x"] + dx, 5), round(actor["y"] + dy, 5),
                            round(actor["yaw"], 5), round(actor["speed"], 4),
                            round(actor["distance"], 4)])
            rows.append(row)
        result[branch] = rows
    for a, b in zip(result["plain"], result["yield"]):
        require(math.dist(a[2][:2], b[2][:2]) < .001, "Different pedestrian tracks")
    return result


def local_url(path, output):
    try:
        rel = os.path.relpath(path, output)
    except ValueError:  # Different Windows drives without a directory junction.
        return path.absolute().as_uri()
    return quote(Path(rel).as_posix(), safe="/-._~")


def find_media(media, relpath, out, digest):
    """Support a JPEG/WebP delivery with the same directory and stem as native PNG."""
    relpath = Path(relpath)
    require(not relpath.is_absolute() and ".." not in relpath.parts, "Unsafe media name")
    for ext in dict.fromkeys([".jpg", ".webp", ".jpeg", relpath.suffix]):
        path = media / relpath.with_suffix(ext)
        if path.is_file() and path.stat().st_size:
            if ext == ".png" and digest:
                require(sha256(path.read_bytes()).hexdigest() == digest, f"Digest mismatch {path}")
            return local_url(path, out)
    return None


def views(args, pair_digest):
    items, reused = {}, {}
    counts = {b: {v: 0 for v in VIEWS} for b in BRANCHES}
    if args.manifest is None:
        require(not args.media, "--media requires --manifest")
        return dict(items=items, counts=counts)
    media = args.media or args.manifest.parent
    m = read(args.manifest)
    require(m["inputs"]["states"] == pair_digest, "Wrong physics pair")
    require(m["mode"] in ("s1_native", "projection_only"), "Unknown render mode")
    if m["mode"] == "projection_only":
        return dict(items=items, counts=counts, projection=sha256(args.manifest.read_bytes()).hexdigest())
    require(m["checkpoint"]["sha256"] == m["checkpoint_digest"], "Checkpoint differs from binding")
    for item in m["rows"]:
        b, i = item["branch"], item["step"]
        require(b in BRANCHES and 0 <= i <= 80 and item["raw"] == 70 + i and
                math.isclose(item["t"], i / 10, abs_tol=1e-5), "Mismatched render clock")
        key = f"{b}/{i}"
        require(key not in items, f"Duplicate render {key}")
        if item["phase_reused"]:
            reused[str(i)] = item["body_pose_source"]
        items[key] = row = {}
        for v in VIEWS:
            if v not in item["views"]:
                continue
            view = item["views"][v]
            filename = view["path"]
            require(Path(filename).with_suffix("").as_posix() == f"{b}/{v}/raw{i+70:03d}",
                    f"Unexpected image path {filename}")
            url = find_media(media, filename, args.out, view.get("sha256"))
            if url:
                counts[b][v] += 1
            ped = view["actors"]["ped31"]
            ratio = ped["visible_fraction"]
            require(ratio is None or 0 <= ratio <= 1, "Visibility outside [0,1]")
            row[v] = dict(src=url, box=ped["box"], visible=ped["visible_box"],
                          fraction=ratio, pixels=ped["visible_pixels"],
                          width=view.get("width", m["width"]), height=view.get("height", m["height"]))
    return dict(items=items, counts=counts, stage=m["stage"], checkpoint=m["checkpoint_digest"],
                step=m["checkpoint"]["step"], reused=reused,
                width=m["width"], height=m["height"],
                manifest=sha256(args.manifest.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, default=HERE.parent / "physics" / "pair.json")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--media", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Directory for index.html")
    parser.add_argument("--pending-label", default="35K 已完成 · 三目媒体保留在优云")
    args = parser.parse_args()
    road = read(HERE / "road.json")
    pair = read(args.pair)
    digest = sha256(args.pair.read_bytes()).hexdigest()
    data = dict(geometry=road["geometry"], dims=road["dims"], tracks=tracks(pair, road),
                contact=pair["branches"]["plain"]["first_contact"],
                pending=args.pending_label, pair=digest, **views(args, digest))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "index.template.html").read_text(encoding="utf-8")
    page = template.replace("/*STYLE*/", (HERE / "style.css").read_text(encoding="utf-8"))
    page = page.replace("/*SCRIPT*/", (HERE / "replay.js").read_text(encoding="utf-8"))
    require(page.count("/*DATA*/") == 1, "Missing data slot")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "index.html"
    tmp = path.with_suffix(".html.tmp")
    tmp.write_bytes(page.replace("/*DATA*/", payload).encode("utf-8"))
    tmp.replace(path)
    print(json.dumps(dict(output=str(path), counts=data["counts"], pair=digest, bytes=path.stat().st_size)))


if __name__ == "__main__":
    main()
