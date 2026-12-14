"""Build the read-only media snapshot for the December 12 review report."""

from collections import Counter
from pathlib import Path
import json
import subprocess

from PIL import Image

from common import CAMERAS, D, REMOTE, REPORT, SELECTED_SHA, checked_media_path, emit, read, sha256, write
from sync import remote_python, retrieve


REVIEW = REPORT / "interim_20261212"
MEDIA = "media/interim_20261212"
EXAMPLES = (1, 57, 119)


REMOTE_SNAPSHOT = r'''
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from pathlib import Path
import json, subprocess

root = Path(ROOT)
qwen = root / "qwen"
recam = root / "recam"
def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

items = []
def include(source, name, expected=None):
    actual = digest(source)
    if expected is not None and actual != expected:
        raise ValueError(f"Invalid published media SHA: {source}")
    entry = dict(file=f"{MEDIA}/{name}", remote_file=str(source.relative_to(root)), sha256=actual,
                 bytes=source.stat().st_size)
    items.append(entry)
    return entry

state = read(root / "state.json")
assert state["selected_checkpoint_sha256"] == CHECKPOINT
qwen_gate = read(qwen / "smoke_complete.json")
method = read(qwen / "method_contract.json")
assert method["checkpoint_sha256"] == CHECKPOINT and qwen_gate["passed"]
rows = {}
for path in sorted((qwen / "run/exports/C").glob("*/provenance.json")):
    row = read(path)
    frame = int(path.parent.name)
    assert 0 <= frame < 199 and frame == row["raw"] and row["camera"] == "front"
    assert row["status"] == "complete" and row["checkpoint_sha256"] == CHECKPOINT
    assert row["native_float_compositor"] and not row["contains_observed_rgb"]
    assert not row["raw119_anchor_bypass"] and not row["old_generated_RGB_reused"]
    assert set(row["layer_processing"]) == {"static", "a20"}
    for layer, proof in row["layer_processing"].items():
        assert proof["native_source"] == "new35K" and proof["status"] == "prediction_complete"
        assert proof["steps"] == method["num_inference_steps"] and proof["seed"] == method["seed"]
        assert proof["fixed_reference_sha256"] == method["fixed_references"][layer]["sha256"]
    actor = row["actor"]
    result = include(path.parent / "delete_a9.png", f"qwen/raw{frame:03}.png", row["output_sha256"]["delete_a9.png"])
    detail = dict(image=result["file"], output_sha256=result["sha256"], actor=actor.get("source", actor.get("source_layer")),
                  fallback_reason=actor.get("failure"), provenance_sha256=digest(path))
    if frame in EXAMPLES:
        detail["layers"] = {layer: include(path.parent / name, f"qwen/layers/{frame:03}/{name}", row["output_sha256"][name])["file"]
                            for layer, name in (("static", "static.png"), ("a20", "a20.png"))}
    rows[frame] = detail

references = {layer: include(qwen / "run" / spec["path"], f"qwen/references/{layer}.png", spec["sha256"])["file"]
              for layer, spec in method["fixed_references"].items()}

pair_path = recam / "pairs/keep/CAM_FRONT/w000_120.json"
engineering = recam / "engineering/front_w000_120_12"
progress = read(engineering / "progress.json")
attempt = Path(progress["attempt"])
assert attempt.parent == engineering / "attempts"
assert progress["phase"] == "engineering" and progress["steps_done"] == progress["steps_total"] == 12
assert {p.name for p in (attempt / "frames").glob("raw*.png")} == {f"raw{n:03}.png" for n in range(121)}
movie = include(attempt / "result_10hz.mp4", "recam/front_raw000_120_12step.mp4")
published = read(recam / "release/index.json")
light = json.loads(subprocess.check_output(["python3", "-B", str(qwen / "status_light.py")], text=True))
summary = dict(
    observed_at_sgt=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
    remote_root=ROOT, checkpoint_sha256=CHECKPOINT,
    qwen=dict(frames=rows, references=references, seed=method["seed"], steps=method["num_inference_steps"],
              ready=len(rows), predictions=light["sections"]["run"]["predictions"],
              actor_counts=dict(Counter(row["actor"] for row in rows.values())),
              smoke_seconds=qwen_gate["actual_model_seconds"],
              cold_replay=qwen_gate["model_call_cold_replay"],
              formal_status=state["jobs"]["qwen_all"]["status"]),
    recam=dict(video=movie["file"], video_sha256=movie["sha256"], attempt=attempt.name,
               pair_sha256=digest(pair_path), sample_steps=12, raw_range=[0, 120],
               engineering_sampling_seconds=progress["cuda_seconds"],
               smoke_status=state["jobs"]["recam_smoke"]["status"],
               smoke_receipt=(recam / "checks/smoke_passed.json").is_file(),
               routes_published=len(published.get("complete_routes", [])),
               formal_status={k: state["jobs"][k]["status"] for k in
                              ("recam_keep_left", "recam_keep_front", "recam_keep_right", "recam_edit_front")}),
    items=items,
)
print(json.dumps(summary))
'''


def snapshot():
    source = (f"ROOT={REMOTE!r}\nCHECKPOINT={SELECTED_SHA!r}\nMEDIA={MEDIA!r}\nEXAMPLES={EXAMPLES!r}\n"
              + REMOTE_SNAPSHOT)
    result = remote_python(source, timeout=35)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return json.loads(result.stdout)


def validate_existing_media():
    by_stage = {}
    for manifest in ("native_preview", "qwen_index", "recam_index"):
        for row in read(D / f"manifests/{manifest}.json")["rows"]:
            stage, camera, raw = row["stage"], row["camera"], row["raw"]
            if stage == "native_recam_crop" and (camera != "front" or raw > 120):
                continue
            path = checked_media_path(row["file"])
            if not path.is_file() or sha256(path.read_bytes()) != row["sha256"]:
                raise ValueError(f"Missing or changed existing source media: {path}")
            with Image.open(path) as image:
                image.load()
                assert image.size == (row["width"], row["height"])
            by_stage.setdefault(stage, {}).setdefault(camera, {})[str(raw)] = row["file"]
    expected = set(map(str, range(199)))
    assert all(set(by_stage["native"][camera]) == expected for camera in CAMERAS)
    assert set(by_stage["delete_native"]["front"]) == expected
    assert set(by_stage["native_recam_crop"]["front"]) == set(map(str, range(121)))
    return by_stage


def decode_engineering_video(info):
    path = checked_media_path(info["video"])
    ffmpeg = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0"]
    frame_hash_output = subprocess.check_output(
        [*ffmpeg, "-pix_fmt", "rgb24", "-f", "framehash", "-hash", "sha256", "pipe:1"], text=True)
    hashes = [line.rsplit(",", 1)[-1].strip() for line in frame_hash_output.splitlines() if not line.startswith("#")]
    assert len(hashes) == 121 and len(set(hashes)) == 121
    raw_probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height,avg_frame_rate", "-of", "json", str(path)])
    assert json.loads(raw_probe)["streams"] == [dict(width=832, height=480, avg_frame_rate="10/1")]
    folder = path.parent / "decoded_preview"
    folder.mkdir(exist_ok=True)
    subprocess.run([*ffmpeg, "-y", "-start_number", "0", "-q:v", "2", str(folder / "raw%03d.jpg")], check=True)
    decoded = {}
    for index in range(121):
        frame = folder / f"raw{index:03}.jpg"
        with Image.open(frame) as image:
            image.load()
            assert image.size == (832, 480)
        decoded[str(index)] = dict(file=frame.relative_to(D).as_posix(), sha256=sha256(frame.read_bytes()),
                                   source_rgb_sha256=hashes[index])
    return decoded


def make_report_data():
    data = snapshot()
    downloaded = retrieve(data["items"], "")
    data["base_media"] = validate_existing_media()
    data["recam"]["decoded_frames"] = decode_engineering_video(data["recam"])
    data["verification"] = dict(remote_media_count=len(data["items"]), this_pass_downloaded=downloaded,
                                transferred_media_bytes=sum(item["bytes"] for item in data["items"]),
                                recam_decoded_frames=121, recam_distinct_rgb=121, recam_fps=10,
                                weights_or_raw_tensors_downloaded=0)
    emit(REVIEW / "capture.json", data)
    payload = {key: data[key] for key in ("observed_at_sgt", "checkpoint_sha256", "qwen", "recam", "base_media")}
    script = "window.InterimReview = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    write(REVIEW / "data.js", script.encode())
    print(json.dumps(dict(observed_at_sgt=data["observed_at_sgt"], qwen_frames=data["qwen"]["ready"],
                          qwen_predictions=data["qwen"]["predictions"], actor_counts=data["qwen"]["actor_counts"],
                          **data["verification"])), flush=True)


if __name__ == "__main__":
    make_report_data()
