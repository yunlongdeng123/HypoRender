"""Physical S1 captures for the next GPU session. No model or job starts on import."""
import sys
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "single")]
from scene import SHA, CAMS, read, sha, save
import rig

CHECKS = HERE / "checks"
if not CHECKS.is_dir() and HERE.parents[1].name == "_remote":
    CHECKS = HERE.parents[2] / "deliverables/research/scene065_edit_20261213/ego/checks"
CASES = ("slow4", "fast4", "idm_base", "idm_brake")
INPUTS = ("gpu_inputs.py", "rig.py", "geometry.py", "../gpu_backend.py",
          "../scene.py", "../single/native.py", "../registry.json", "../candidates.json",
          "checks/rig.json", "checks/geometry.json", "checks/causal.json", "checks/profiles.json")


def pins():
    return {f:sha(CHECKS / Path(f).name if f.startswith("checks/") else HERE / f) for f in INPUTS}


def write_png(path, rgb):
    assert rgb.dtype == np.uint8 and np.isfinite(rgb).all()
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        Image.fromarray(rgb).save(tmp, "PNG")
        tmp.replace(path)
    with Image.open(path) as im:
        assert np.array_equal(np.array(im), rgb)
    return sha(path)


def capture(root, selected):
    assert __debug__ and selected and all(k in CASES for k in selected)
    binding = pins()
    engine = rig.Rig(CHECKS)
    assert all(k in engine.cases for k in CASES)
    # Every baseline must match the selected checkpoint. If interrupted,
    # recheck the input files and only reuse a verified rendered frame.
    for case in selected:
        for idx in (1,0,2):
            cam = CAMS[idx]
            folder = root / "native" / case / cam
            identity = dict(case=case, camera=cam, checkpoint=SHA, probe=False, pins=binding)
            if (folder / "binding.json").exists():
                assert read(folder / "binding.json") == identity
            else:
                save(folder / "binding.json", identity)
            rows = []
            for i in range(199):
                output = folder / ("raw%03d" % i)
                marker = output / "receipt.json"
                shift, lead = engine._motion[case][i]
                if marker.exists():
                    entry = read(marker)
                    assert entry["raw"] == i and entry["gold_error"] == 0
                    assert entry["case"] == case and entry["camera"] == cam
                    assert entry["ego_delta"] == shift.tolist() and entry["a9_delta"] == lead.tolist()
                    assert set(entry["files"]) == {"native.png","owner.png"}
                    assert all(sha(output/k)==h for k,h in entry["files"].items())
                    with Image.open(output/"native.png") as saved:
                        assert hashlib.sha256(saved.tobytes()).hexdigest() == entry["rgb"]
                else:
                    reference = engine.render("log", i, (cam,))[cam]
                    assert reference["gold_max_error"] == 0
                    view = engine.render(case, i, (cam,), layers=(i in (36,70,80,103,119) and idx==1))[cam]
                    for k in ("rgb", "depth", "alpha", "shadow"):
                        assert np.isfinite(view[k]).all()
                    assert view["timestamp"] == reference["timestamp"] and np.array_equal(view["K"],reference["K"])
                    assert np.array_equal(view["T_map_camera"][:3,:3],reference["T_map_camera"][:3,:3])
                    assert np.allclose(view["T_map_camera"][:3,3]-reference["T_map_camera"][:3,3],
                                       shift, atol=1.e-8, rtol=0)
                    if not lead.any():
                        assert np.array_equal(reference["shadow"], view["shadow"])
                    if i in (36,70,80,103,119):
                        assert engine.native.check(i, idx) == 0
                    pixels = view["rgb"]
                    assert pixels.shape == (320,480,3)
                    files = {"native.png":write_png(output/"native.png",pixels),
                             "owner.png":write_png(output/"owner.png",view["owner"])}
                    entry = dict(raw=i, case=case, camera=cam, gold_error=0, files=files,
                                 exposure=view["timestamp"], ego_delta=shift.tolist(), a9_delta=lead.tolist(),
                                 rgb=hashlib.sha256(pixels.tobytes()).hexdigest(),
                                 changed=int(np.any(pixels!=reference["rgb"],axis=2).sum()),
                                 a9_pixels=int((view["owner"]==10).sum()))
                    save(marker, entry)
                rows.append(entry)
            assert pins() == binding and any(r["changed"] for r in rows)
            save(folder / "complete.json", dict(identity,rows=rows,training=0))
            print(case,cam,"verified",len(rows),flush=True)


if __name__ == "__main__":
    capture(Path(sys.argv[1]).resolve(strict=True), sys.argv[2:])
