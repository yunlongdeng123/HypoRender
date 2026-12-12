"""Local synthetic CPU tests. No model, network or SSH calls."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from PIL import Image

import media as m


def rejected(callback):
    try:
        callback()
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError("Invalid stream accepted")


def exercise(root):
    run, keep = root / "r1", root / "original"
    dest = run / "review"
    run.mkdir()
    db = dest / "manifest.json"
    speed = m.HERE / "speed.json"
    motion = json.loads(speed.read_bytes())["rows"]
    publish = lambda: m.publish(run, dest, keep)
    assert publish()["files"] == 0
    sprites = {}
    for idx, colour in enumerate(("#185b80", "#889ac8", "#0094dd", "#11c26c", "#1133ac")):
        size = (832, 480) if idx >= 3 else (480, 320)
        im = Image.new("RGB", size, colour)
        im.paste((123, 10, 47), (10, 10, 60, 72))
        p = root / f"{idx}.png"
        im.save(p)
        sprites[idx] = (p, m.sha(p), hashlib.sha256(im.tobytes()).hexdigest())
    assert m.canvas(Image.open(sprites[1][0])).size == (832, 480)

    def native(case, cam):
        folder = run / "native" / case / cam
        rows = []
        for i in range(199):
            s = motion[i]
            edit = {"a7_delete": dict(actor="a7", remove=True),
                    "a9_speed": dict(actor="a9", move=s["a9_delta_map_m"]),
                    "ego_right_1": dict(shift=s["ego_right_map_m"])}[case]
            base = sprites[i % 2]
            native = sprites[2 if i >= 11 else i % 2]
            frame = folder / f"raw{i:03d}"
            frame.mkdir(parents=True)
            files = {}
            for name, spr in (("base.png", base), ("native.png", native)):
                os.link(spr[0], frame / name)
                files[name] = spr[1]
            rows.append(dict(raw=i, edit=edit, source={"8": {"n": i}}, target={"8": {"n": 0}},
                             gold_error=0, files=files, rgb=native[2], base=base[2]))
        path = folder / "complete.json"
        m.store(path, dict(case=case, camera=cam, checkpoint=m.SHA, training=0, probe=False,
                           pins={"speed.json": m.sha(speed)}, rows=rows))
        return path

    def route(case, method, cam, n, indexes):
        folder = run / "outputs" / case / method / cam
        rows = []
        for i in range(n):
            p, h, _ = sprites[indexes[i % len(indexes)]]
            rows.append(dict(raw=i, path=str(p), sha256=h))
        path = folder / "complete.json"
        m.store(path, dict(case=case, method=method, camera=cam, checkpoint=m.SHA, rows=rows))
        return path

    # Partial capture and a probe cannot establish a formal stream.
    folder = run / "native/a7_delete"
    m.store(folder / "front_left/binding.json", {})
    m.store(folder / "front_right/complete.json", dict(probe=True))
    route("a9_speed", "candidate", "front", 121, (0, 1))
    assert publish()["files"] == 0
    native("a7_delete", "front")
    base_recam = []
    for i in range(199):
        p, h, rgb = sprites[3 + i % 2]
        base_recam.append(dict(raw=i, frame_path=str(p), frame_sha256=h, frame_rgb_sha256=rgb))
    m.store(keep / "CAM_FRONT/complete.json",
            dict(camera="CAM_FRONT", route="keep", checkpoint_sha256=m.SHA,
                 status="RECAM_199_COMPLETE", rows=base_recam))
    first = publish()
    assert first["files"] == first["encoded"] == 3
    assert publish()["sha256"] == first["sha256"]
    native("a9_speed", "front")
    native("ego_right_1", "front")
    qwen = route("a7_delete", "qwen", "front", 121, (0, 1))
    route("a9_speed", "recam", "front", 199, (3, 4))
    second = publish()
    assert second["encoded"] == 1 and second["files"] == 4
    data = json.loads(db.read_bytes())
    cases = data["cases"]
    assert set(cases) == set(m.CASES)
    assert cases["a9_speed"]["rows"][30]["v_mps"] == motion[30]["a9_edited_speed_mps"]
    assert cases["a7_delete"]["rows"][30]["a7_pixels"] == 30
    assert cases["ego_right_1"]["rows"][30]["offset_right_m"] == 1.
    for method in ("base", "native", "base_recam"):
        assert len({v["videos"][method]["front"]["path"] for v in cases.values()}) == 1
    assert cases["a7_delete"]["videos"]["qwen"]["front"]["frames"] == 121
    assert cases["a9_speed"]["videos"]["recam"]["front"]["frames"] == 199
    assert all(set(cams) == {"front"} for case in cases.values() for cams in case["videos"].values())
    # Independent decode, plus an interrupted publication and damaged MP4.
    for item in data["files"]:
        video = dest / item["path"]
        assert video.stat().st_size == item["bytes"] and m.sha(video) == item["sha256"]
        assert m.decode(m.ffmpeg_binary(), video, item["frames"]) == item["decoded_rgb_sequence_sha256"]
    video.write_bytes(b"bad mp4")
    assert publish()["encoded"] == 1 and m.sha(db) == second["sha256"]
    assert publish()["encoded"] == 0
    # An invalid completion marker or source cannot replace the last verified snapshot.
    receipt = json.loads(qwen.read_bytes())
    for mutation in (dict(rows=receipt["rows"][:-1]), dict(checkpoint="0" * 64),
                     dict(rows=receipt["rows"][::-1])):
        m.store(qwen, dict(receipt, **mutation))
        rejected(publish)
        assert m.sha(db) == second["sha256"]
    m.store(qwen, receipt)
    source = sprites[0][0]
    saved = source.read_bytes()
    source.write_bytes(b"bad png")
    rejected(publish)
    source.write_bytes(saved)
    assert m.sha(db) == second["sha256"]
    # Extend one output and add a second camera without re-encoding common inputs.
    native("a9_speed", "front_left")
    route("a7_delete", "qwen", "front", 199, (0, 1))
    last = publish()
    assert last["encoded"] == 0
    updated = json.loads(db.read_bytes())["cases"]
    assert updated["a7_delete"]["videos"]["qwen"]["front"]["frames"] == 199
    assert "front_left" in updated["a9_speed"]["videos"]["native"]
    assert "front_left" not in updated["a9_speed"]["videos"]["base_recam"]
    gpu_eval = m.HERE.parent / "gpu_eval"
    if (gpu_eval / "pull_review.py").is_file():
        sys.path.insert(0, str(gpu_eval))
        import pull_review
        import media_build
        # The receiver uses its normal path and hash checks but reads local fixtures.
        def fixture(paths):
            for key in paths:
                yield key, (run / key).read_bytes()
        with patch.object(pull_review, "fetch", fixture):
            out = pull_review.export("review", root / "receiver")
            assert out == json.loads(db.read_bytes())
        with Image.open(sprites[0][0]) as image:
            assert media_build.canvas(image).tobytes() == m.canvas(image).tobytes()
    print(json.dumps(dict(status="PASS", encoded_first=first["encoded"], encoded_increment=second["encoded"],
                          encoded_last=last["encoded"], unique_files=last["files"], bytes=last["bytes"])))


if __name__ == "__main__":
    local = Path("D:/worldsim_artifacts/scene065_edit_20261213/checks")
    with tempfile.TemporaryDirectory(dir=local if local.is_dir() else None) as d:
        exercise(Path(d).resolve())
