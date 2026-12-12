"""Rebuild the synchronized edit gallery from two verified 10 Hz front streams.

Usage: python prepare_assets.py --workspace PATH --output DIRECTORY
Requires ffmpeg, ffprobe and NumPy. No network or GPU access.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


PROJECT = "deliverables/research/S1_front3_recam199_20261211"
PUBLIC = ("https://github.com/yunlongdeng123/Motion-Proj/blob/"
          "8dbd00547ed5258de6e424c1ea4f3a78db882f80/" + PROJECT)
CUTS = [("junction", 119, 150), ("approach", 4, 28)]
MANIFEST = "bc468091856565f8d41b0a19359b0ed64c35baa1bc6f822257c5e8817188071e"
SUMMARY = "6a04f820085e118e255076a6186f9121ab327d8130917472c86b0c10daa22955"
FF = ["ffmpeg", "-v", "error", "-xerror", "-nostdin"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_video(path, width, count):
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_frames",
        "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate:frame=pts_time",
        "-of", "json", str(path),
    ]))
    stream, = meta["streams"]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (width, 480)
    assert stream["r_frame_rate"] == "10/1" and len(meta["frames"]) == count
    for i, frame in enumerate(meta["frames"]):
        assert abs(float(frame["pts_time"]) - i / 10) < 1e-6


def read_luma(path, width, first, n):
    raw = subprocess.check_output(FF + [
        "-i", str(path), "-vf", f"trim=start_frame={first}:end_frame={first+n},extractplanes=y",
        "-frames:v", str(n), "-an", "-f", "rawvideo", "-",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, 480, width).astype(np.int16)


def verify_alignment(rendered, source, first):
    n = len(rendered)
    reference = read_luma(source, 832, first - 1, n+2)
    errors = [np.abs(rendered - reference[k:k+n]).mean(axis=(1, 2)) for k in (0, 1, 2)]
    delta = np.minimum(errors[0], errors[2]) - errors[1]
    assert errors[1].max() < 1.5 and delta.min() > 0
    return dict(verified_frames=n, luma_mae_max=round(float(errors[1].max()), 5),
                min_mae_margin_vs_adjacent=round(float(delta.min()), 5))


def build_clip(output, paths, study, name, start, end):
    count = end - start + 1
    video = output / f"{name}.mp4"
    select = f"trim=start_frame={start}:end_frame={end+1},setpts=PTS-STARTPTS"
    graph = f"[0:v]{select}[l];[1:v]{select}[r];[l][r]hstack=inputs=2[out]"
    subprocess.run(FF + [
        "-y", "-i", str(paths["keep"]), "-i", str(paths["remove"]),
        "-filter_complex", graph, "-map", "[out]", "-frames:v", str(count),
        "-map_metadata", "-1", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "slow", "-threads", "4", "-crf", "14", "-g", "5",
        "-movflags", "+faststart", str(video),
    ], check=True)
    verify_video(video, 1664, count)
    payload = video.read_bytes()
    assert 0 < payload.index(b"moov") < payload.index(b"mdat")
    pair = read_luma(video, 1664, 0, count)
    posters, verification = {}, {}
    for side, label in enumerate(("keep", "remove")):
        x = side*832
        verification[label] = verify_alignment(pair[:, :, x:x+832], paths[label], start)
        poster = output / f"{name}-{label}.webp"
        subprocess.run(FF + [
            "-y", "-i", str(video), "-vf", f"crop=832:480:{x}:0,format=bgra",
            "-frames:v", "1", "-c:v", "libwebp", "-lossless", "1", "-compression_level", "6",
            "-map_metadata", "-1", str(poster),
        ], check=True)
        assert poster.read_bytes()[8:16] == b"WEBPVP8L"
        posters[label] = sha(poster)
    def average(branch):
        rows = study["recam"][branch]["pairs"]
        values = [row["rear"] for row in rows if start < row["raw"] <= end]
        assert len(values) == count - 1
        return round(float(np.mean(values)), 6)
    return dict(id=name, frame_range_inclusive=[start, end], frame_count=count, fps=10,
                stages={"keep": "media/keep/CAM_FRONT", "remove": "media/temporal_auto_20261212"},
                sha256=sha(video), poster_sha256=posters, duration_s=count/10,
                source_qwen_native_actor_frames=[i for i in study["preexisting_fallback"] if start <= i <= end],
                remove_tail_rgb_mae=dict(before=average("before"), after=average("after"), pairs=count-1),
                verification=verification)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve() / PROJECT
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    summary = root / "temporal_auto_20261212/summary.json"
    assert sha(manifest) == MANIFEST and sha(summary) == SUMMARY
    previous, study = [json.loads(f.read_bytes()) for f in (manifest, summary)]
    assert study["checkpoint"] == previous["contract"]["checkpoint_sha256"]
    assert study["passed"] and not study["errors"] and study["cut"] == [98, 99]
    assert study["qwen_cold_equal"] and study["recam_cold_equal"]
    paths = dict(keep=root / "media/keep/CAM_FRONT/result_199_10hz.mp4",
                 remove=root / "media/temporal_auto_20261212/result_199_10hz.mp4")
    sources = {}
    for label, path in paths.items():
        relative = path.relative_to(root).as_posix()
        if label == "keep":
            entry, = [r for r in previous["artifacts"] if r["file"] == relative]
        else:
            entry, = [r for r in study["media"] if r["name"] == path.name]
        assert sha(path) == entry["sha256"] and path.stat().st_size == entry["bytes"]
        verify_video(path, 832, 199)
        sources[label] = dict(file=relative, sha256=sha(path), frame_count=199, fps=10)
    clips = [build_clip(out, paths, study, *cut) for cut in CUTS]
    change = {}
    for branch in ("before", "after"):
        stats = study["recam"][branch]
        change[branch] = dict(all_pairs=stats["raw000_198"], raw103_to_104=stats["checks"]["104"]["rear"])
    data = dict(scene="scene-065", training_step=35000, camera_motion="original pose",
                camera="CAM_FRONT", source=PUBLIC + "/temporal_auto_20261212/summary.json",
                keep_source=PUBLIC + "/checks/final_delivery_validation.json",
                keep="ReCamDriving", remove="A9 removal + aligned Qwen A20 layer + ReCamDriving",
                manifest_sha256=MANIFEST, temporal_summary_sha256=SUMMARY,
                sources=sources, clips=clips, layout=["keep", "remove"], frame_size=[1664, 480],
                tail_metric="移除前车分支的固定车尾区域，相邻帧 RGB 平均绝对差（0–255）。数值取自视频编码前的原始输出。",
                tail_mae=change)
    (out / "gallery.json").write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf8"))
    print(json.dumps(clips, indent=2))


if __name__ == "__main__":
    main()
