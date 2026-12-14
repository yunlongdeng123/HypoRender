"""Local CPU exercise of publication and damage detection, without model data."""
from pathlib import Path
import tempfile

from PIL import Image

import clips as c


def rejected(fn):
    try:
        fn()
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError("Invalid clip set accepted")


def fixture(root, group):
    names, _ = c.GROUPS[group]
    target = root / "sequence" / "_".join(names)
    pins = dict(cases=names, source=c.file_sha(root / "cpu_replay.py"))
    for name in ("poses", "profiles", "causal"):
        pins[name] = c.file_sha(root / "checks" / (name+".json"))
    c.store(target / "binding.json", pins)
    rows = []
    for i in range(c.N):
        outputs = {}
        for k, name in enumerate(names):
            png = root / "sequence" / name / f"raw{i:03d}.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            dist = 0 if i <= 10 or name == "log" else 1
            colour = 60 + 55 * (k+1)*dist
            image = Image.new("RGB", (c.W, c.H), (colour, 110, 40))
            image.paste((150, 160, 140), (i, 0, i+120, c.H))
            image.save(png, compress_level=1)
            source = "archived_gpu" if not dist or name == "replay_brake" else "cpu"
            outputs[name] = dict(sha256=c.file_sha(png), identical_control=not dist, changed=dist, source=source)
        rows.append(dict(raw=i, calibration=dict(mae=0., p999=0., maximum=0), outputs=outputs,
                         calibration_source="archived_gpu_vs_gold"))
    c.store(target / "complete.json", dict(binding=pins, checkpoint=c.CHECKPOINT, probe=False, rows=rows))
    if group == "triplet":
        c.store(root / "probe/example/complete.json", dict(binding=pins, checkpoint=c.CHECKPOINT, probe=True,
                rows=[dict(raw=70, calibration=dict(mae=.03, p999=2, maximum=30))]))
    return target / "complete.json"


def test(root):
    exe = c.ffmpeg_path()
    manifest = root / "checks/video.json"
    (root / "cpu_replay.py").write_bytes(b"test")
    c.store(root / "checks/poses.json", dict(verified=True, checkpoint=c.CHECKPOINT, exposures=597))
    for title, (names, _) in zip(("profiles", "causal"), c.GROUPS.values()):
        branches = {name: dict(rows=[dict(raw=i, ego_delta_map_m=[0 if name == "log" or i <= 10 else 1, 0, 0],
                                               a9_delta_map_m=[0, 0, 0]) for i in range(c.N)]) for name in names}
        c.store(root / "checks" / (title+".json"), dict(branches=branches, checkpoint_sha256=c.CHECKPOINT))
    receipt = fixture(root, "triplet")
    first = c.build(root, exe)
    require_all = lambda: c.build(root, exe, True)
    check = lambda: c.check_copy(manifest, root / "media", exe, True)
    assert len(first["videos"]) == 4
    assert first["cpu_probes"][0]["calibration"]["mean_mae"] == .03
    assert first["groups"]["triplet"]["sources"]["slow4"]["cpu"] == 188
    rejected(require_all)
    rejected(check)
    fixture(root, "counterfactual")
    both = require_all()
    assert len(both["videos"]) == 8 and first["videos"] == both["videos"][:4]
    result = check()
    assert result["rgb_exact"] and result["decoded_frames"] == 1592
    saved = c.load(receipt)
    for bad in (dict(probe=True), dict(checkpoint=""), dict(rows=saved["rows"][:-1])):
        c.store(receipt, dict(saved, **bad))
        rejected(require_all)
        assert c.load(manifest) == both
    c.store(receipt, saved)
    video = root / "media/slow4.mp4"
    video.write_bytes(b"invalid")
    rejected(check)
    assert require_all() == both
    (root / "sequence/log/raw117.png").write_bytes(b"invalid")
    rejected(require_all)
    print("PASS", result["decoded_frames"], "frames")


if __name__ == "__main__":
    scratch = Path("D:/worldsim_artifacts/scene065_edit_20261213/checks")
    with tempfile.TemporaryDirectory(dir=scratch if scratch.is_dir() else None) as folder:
        test(Path(folder))
