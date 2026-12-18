"""Read only the existing native 35K rasters on AutoDL, emit small counts on stdout.

Run from .../scene065_edit_20261213/metric/progressive with drivingeditor Python.
No images, model files or tensor data are returned. See audit.py for track joins.
"""
import hashlib
import io
import json
from pathlib import Path
import resource

from PIL import Image

PIN = "070aa51a12e097f0b5ba4bfd993636ba5a2c1c800922cea363f61553eff453b4"
BASE = Path("full_right10_01")


def verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected bytes for {path}")
    return data


def main():
    top = json.loads(verified(BASE / "complete.json", PIN))
    results = {}
    for camera, pin in top["receipts"].items():
        root = BASE / "native/right10" / camera
        data = json.loads(verified(root / "complete.json", pin))
        if (data["camera"] != camera or data["checkpoint"] != top["checkpoint"]
                or not data["verified"] or data["probe"]
                or [r["raw"] for r in data["rows"]] != list(range(199))):
            raise ValueError(f"Incomplete or incorrect manifest for {camera}")
        results[camera] = rows = []
        for row in data["rows"]:
            i = row["raw"]
            pair = []
            for name in ("base_owner.png", "owner.png"):
                raw = verified(root / f"raw{i:03d}" / name, row["files"][name])
                with Image.open(io.BytesIO(raw)) as im:
                    if im.size != (480, 320) or im.mode != "L":
                        raise ValueError("Unexpected 35K owner encoding")
                    # Same vertical field of view as ReCam. Count native pixel centres only.
                    hist = im.crop((0, 22, 480, 299)).histogram()
                pair.append({k: n for k, n in enumerate(hist) if k and n})
            if not (21 <= i <= 95) and pair[0] != pair[1]:
                raise ValueError("Unexpected unshifted owner change")
            rows.append(pair)
    print(json.dumps(dict(rig_sha256=PIN, model=top["checkpoint"], masks=1194,
                          crop_xyxy_exclusive=[0, 22, 480, 299],
                          index="camera, raw, [log, right10], nonzero owner id",
                          rows=results), separators=(",", ":")))


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (145 * 1024**2, 145 * 1024**2))
    main()
