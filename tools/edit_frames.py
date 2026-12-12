"""Export exact frame pairs and one small scrub sheet per range from the two verified inputs."""
import argparse
from pathlib import Path
import json
import subprocess

from prepare_assets import FF, PROJECT, sha, verify_video


def export(study, workspace, target):
    target.mkdir(parents=True, exist_ok=True)
    ff = FF + ["-y"]
    for role in ("keep", "remove"):
        source = study["sources"][role]
        path = workspace / PROJECT / source["file"]
        assert sha(path) == source["sha256"]
        verify_video(path, 832, source["frame_count"])
        ff.extend(["-i", str(path)])
    manifest = {}
    for cut in study["clips"]:
        name = cut["id"]
        first, last = cut["frame_range_inclusive"]
        count = last - first + 1
        assert count == cut["frame_count"]
        rows = (count + 3) // 4
        graph = (
            f"[0:v][1:v]hstack=inputs=2,trim=start_frame={first}:end_frame={last+1},"
            "setpts=PTS-STARTPTS,split=2[pair][preview];"
            f"[preview]scale=624:180:flags=lanczos,tile=4x{rows}:nb_frames={count}[sheet]"
        )
        sheet = target / f"{name}.webp"
        subprocess.run(ff + [
            "-filter_complex", graph,
            "-map", "[pair]", "-fps_mode", "passthrough", "-c:v", "libwebp", "-q:v", "90",
            "-compression_level", "5", "-f", "image2", "-start_number", str(first),
            str(target / "%03d.webp"),
            "-map", "[sheet]", "-frames:v", "1", "-c:v", "libwebp", "-q:v", "64",
            "-compression_level", "5", str(sheet),
        ], check=True)
        files = [sheet] + [target / f"{i:03d}.webp" for i in range(first, last + 1)]
        assert len(set(sha(p) for p in files)) == count + 1
        manifest[name] = {p.name: sha(p) for p in files}
        print(name, count, "pairs, preview bytes", sheet.stat().st_size,
              "first pair bytes", files[1].stat().st_size)
    (target / "checksums.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((Path(__file__).resolve().parents[1] / "results.json").read_bytes())
    export(data["video_study"], args.workspace, args.output)
