"""Create necessary light previews from the already-delivered native 35K frames."""
from __future__ import annotations

import io
from PIL import Image

from common import ABC, CAMERAS, CAMERA_NAMES, D, REPORT, SELECTED_SHA, WORK, emit, read, sha256, write


def prepare():
    previous = WORK / "deliverables/research/S1_front3_vehicle_box_only_20261210/continuation"
    selected = read(previous / "selected.json")
    spec_path = previous / "step_035000.json"
    spec = read(spec_path)
    assert selected["step"] == 35000 and selected["sha256"] == SELECTED_SHA
    assert spec["sha256"] == SELECTED_SHA and spec["cameras"] == list(CAMERA_NAMES)
    assert spec["size"] == [1440, 320] and spec["fps"] == 10
    assert [row["raw"] for row in spec["frames"]] == list(range(199))
    folder = ABC / "s1_three_view_media/step_035000"
    rows = []
    for source in spec["frames"]:
        path = folder / source["file"]
        blob = path.read_bytes()
        assert sha256(blob) == source["sha256"], path
        with Image.open(io.BytesIO(blob)) as strip:
            strip = strip.convert("RGB")
            assert strip.size == (1440, 320)
            for column, camera in enumerate(CAMERAS):
                rgb = strip.crop((480 * column, 0, 480 * (column + 1), 320))
                relative = f"media/native/{camera}/raw{source['raw']:03}.webp"
                output = D / relative
                stream = io.BytesIO()
                rgb.save(stream, format="WEBP", quality=88, method=4)
                preview = stream.getvalue()
                write(output, preview)
                with Image.open(io.BytesIO(preview)) as decoded:
                    decoded.load()
                    assert decoded.size == rgb.size
                    preview_rgb_sha = sha256(decoded.convert("RGB").tobytes())
                rows.append(dict(raw=source["raw"], camera=camera, stage="native", file=relative,
                                 sha256=sha256(preview), bytes=len(preview), width=480, height=320,
                                 preview_rgb_sha256=preview_rgb_sha,
                                 source_rgb_sha256=sha256(rgb.tobytes()),
                                 source_strip_sha256=source["sha256"], source_crop=[480 * column, 0, 480, 320],
                                 provenance="native35K_original_camera_zero_offset", selected_checkpoint_sha256=SELECTED_SHA))
    index = dict(schema=1, stage="native", selected_step=35000, selected_checkpoint_sha256=SELECTED_SHA,
                 source_manifest_sha256=sha256(spec_path.read_bytes()), camera_order=list(CAMERA_NAMES),
                 raw_range=[0, 198], fps=10, rows=rows)
    emit(D / "manifests/native_preview.json", index)
    receipt = dict(source_manifest_sha256=index["source_manifest_sha256"],
                   selected_checkpoint_sha256=SELECTED_SHA, raw_frames=199, cameras=3,
                   output_images=len(rows), output_bytes=sum(row["bytes"] for row in rows),
                   source_png_sha_verified=199, decoded_preview_images=len(rows),
                   native_camera_order=list(CAMERA_NAMES), offset_m=0,
                   source_manifest=str(spec_path.relative_to(WORK)).replace("\\", "/"),
                   media_location=str(D / "media/native"), image_encoding="lossy WebP quality88; original PNGs retained",
                   manifest_sha256=sha256((D / "manifests/native_preview.json").read_bytes()))
    emit(REPORT / "checks/native_preview.json", receipt)
    print(receipt)


if __name__ == "__main__":
    prepare()
