"""Export camera references from the same front camera, timestamps and crop as the gallery."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(inputs, output, ranges):
    output.mkdir(parents=True, exist_ok=True)
    manifest = inputs / "manifest.json"
    src = json.loads(manifest.read_bytes())
    rows = {r["raw"]: r for r in src["rows"] if r["camera"] == "CAM_FRONT"}
    checks = {}
    for start, end in ranges:
        for n in range(start, end + 1):
            row = rows[n]
            assert row["source_timestamp_s"] == row["condition_timestamp_s"]
            assert row["source_target_pose_max_error"] == row["lateral_offset_m"] == 0
            original = Path(row["reference_original_path"])
            source = inputs / "CAM_FRONT" / "source" / f"raw{n:03}.png"
            assert source.name == Path(row["source"]["path"]).name
            assert digest(original) == row["reference_original_sha256"]
            assert digest(source) == row["source"]["sha256"]
            with Image.open(original) as img:
                assert img.size == (480, 320)
                expected = img.convert("RGB").resize((832, 555), Image.Resampling.BILINEAR).crop((0, 38, 832, 518))
            target = output / f"{n:03}.webp"
            with Image.open(source) as img:
                assert img.size == (832, 480) and img.mode == "RGB"
                assert img.tobytes() == expected.tobytes()
                assert hashlib.sha256(img.tobytes()).hexdigest() == row["source"]["rgb_sha256"]
                img.save(target, "WEBP", quality=90, method=3)
            checks[target.name] = {"sha256": digest(target), "bytes": target.stat().st_size,
                                   "original_sha256": row["reference_original_sha256"],
                                   "source_sha256": row["source"]["sha256"], "timestamp_s": row["source_timestamp_s"]}
    result = dict(camera="CAM_FRONT", size=[832, 480], prepared_manifest_sha256=digest(manifest), frames=checks)
    (output / "checksums.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(len(checks), sum(r["bytes"] for r in checks.values()), digest(output / "checksums.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Prepared keep folder on the experiment host")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.inputs, args.output, [(119, 150), (4, 28)])
