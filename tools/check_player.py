"""Verify the public scene package from the gh-pages branch using Python 3 and ffprobe."""
import hashlib
import json
from pathlib import Path
import subprocess

site = Path(__file__).resolve().parents[1]
assets = site / "assets"


def check(file, digest):
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, file


def js(name, variable):
    s = name.read_text(encoding="utf8").strip()
    prefix = "window." + variable + "="
    assert s.startswith(prefix) and s.endswith(";")
    return json.loads(s[len(prefix):-1])


def video(file, n, size):
    info = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=pts_time,width,height", "-of", "json", str(file)])
    rows = json.loads(info)["frames"]
    assert len(rows) == n, file
    for i, f in enumerate(rows):
        assert [f["width"], f["height"]] == size
        assert abs(float(f["pts_time"]) * 10 - i) < 0.001, (file, i)


study = json.loads((site / "results.json").read_bytes())
assert js(site / "data.js", "STUDY") == study
sync = study["sync_player"]
p = assets / "drive"
check(p / "frames.js", sync["frames_sha256"])
data = js(p / "frames.js", "DRIVING")
entries = data["episodes"]
boxes = 0
for key, row in sync["episodes"].items():
    clip = p / (key + ".mp4")
    check(clip, row["sha256"])
    check(p / (key + ".webp"), row["poster"])
    video(clip, row["n"], [row["width"], row["height"]])
    frames = entries[key]["frames"]
    assert len(frames) == row["n"]
    for frame in frames:
        assert frame["g"] > 0 and frame["v"] >= 0
        assert set(frame["p"]) <= set(entries[key]["actors"])
        for actor, projections in frame["b"].items():
            assert (actor in frame["p"]) == bool(projections)
            for k, x, y, u, v in projections:
                assert 0 <= x < u <= 416 and 0 <= y < v <= 240 and k in range(3)
                boxes += 1
assert boxes == 1020
assert entries["approach"]["frames"][70] == entries["follow"]["frames"][0] == entries["brake"]["frames"][0]
a, b = (entries[key]["frames"] for key in ("follow", "brake"))
delta = [abs(u["p"]["rear"][0] - v["p"]["rear"][0]) for u, v in zip(a, b)]
assert delta.index(max(delta)) == 52 and abs(max(delta) - sync["braking"]["rear_delta_m"]) < 0.001
pair = data["paired"]
assert pair["0"]["first"] == 68 and pair["1"]["first"] is None
for i, arm in enumerate(sync["traffic"]["summary"]):
    trial = pair[str(i)]
    assert trial["sha"] == arm["trial_sha256"][0] and len(trial["frames"]) == 81
    assert arm["cases"] == 64 and arm["contacts"] == [64, 0][i]
assert all(u[2] == v[2] for u, v in zip(pair["0"]["frames"], pair["1"]["frames"]))
for cut in study["video_study"]["clips"]:
    f = assets / "gallery" / (cut["id"] + ".mp4")
    check(f, cut["sha256"])
    video(f, cut["frame_count"], study["video_study"]["frame_size"])
    for side, digest in cut["poster_sha256"].items():
        check(f.with_name(f.stem + "-" + side + ".webp"), digest)
folder = assets / "frames"
sums = json.loads((folder / "checksums.json").read_bytes())
camera_dir = folder / "actual"
comparison = study["video_study"]["comparison"]
assert comparison["columns"] == ["actual", "keep", "remove"]
camera = json.loads((site / comparison["actual_checksums"]).read_bytes())
assert camera["camera"] == study["video_study"]["camera"] == "CAM_FRONT"
assert camera["size"] == [832, 480]
photos = camera["frames"]
expected = set()
for cut in study["video_study"]["clips"]:
    first, last = cut["frame_range_inclusive"]
    pairs = [f"{n:03d}.webp" for n in range(first, last+1)]
    expected.update(pairs)
    for i, name in enumerate(pairs):
        ref = photos[name]
        path = camera_dir / name
        check(path, ref["sha256"])
        assert path.stat().st_size == ref["bytes"]
        if i:
            assert 0.08 < ref["timestamp_s"] - photos[pairs[i-1]]["timestamp_s"] < 0.12
    hashes = sums[cut["id"]]
    assert set(hashes) == set(pairs + [cut["id"] + ".webp"])
    assert len(set(hashes.values())) == len(hashes)
    for name, digest in hashes.items():
        check(folder / name, digest)
assert expected == set(photos) == {p.name for p in camera_dir.glob("*.webp")}
assert len(expected) == comparison["actual_frame_count"]
assert len({r["original_sha256"] for r in photos.values()}) == len(expected)
print(f"Verified {len(expected)} camera references, frame pairs, scrub sheets, source clips, ten-Hz timing, 1,020 projections and paired traffic.")
