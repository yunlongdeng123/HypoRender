"""Offload or restore a verified VC16 checkpoint within a bounded s3fs cache."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import os

D = Path("/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225/teacher_env")
M = Path("/cloud/cloud-s3fs")
C = M / "HypoRender-065-20261219/_wsjob/s1_visibility_loss_20261225/viewcrafter"
SHA = "d6f46e70d0297e510352d899a280dd7d805261dd6fdd5305306dec2149a76753"
N = 10437386879
STEP = 512 * 1024**2
BLOCK = 8 * 1024**2


def check_mount():
    if subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", str(M)], text=True).strip() != "fuse.s3fs":
        raise RuntimeError("Expected mounted cloud storage")


def validate(path, size, expected):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for buf in iter(lambda: src.read(BLOCK), b""):
            h.update(buf)
    if path.stat().st_size != size or h.hexdigest() != expected:
        raise RuntimeError(f"Invalid archive file {path}")


def archive():
    check_mount()
    C.mkdir(exist_ok=True,parents=True)
    check_mount()
    path = D / "model.ckpt"
    validate(path, N, SHA)
    parts = []
    with path.open("rb") as src:
        for k, start in enumerate(range(0, N, STEP)):
            check_mount()
            dest = C / f"model-{SHA[:12]}.ckpt.{k:03d}"
            h = hashlib.sha256()
            size = min(N-start, STEP)
            existing = dest.exists()
            if not existing:
                f = dest.open("xb")
            try:
                for pos in range(0, size, BLOCK):
                    data = src.read(min(BLOCK, size-pos))
                    h.update(data)
                    if not existing:
                        f.write(data)
            finally:
                if not existing:
                    f.close()
            check_mount()
            validate(dest, size, h.hexdigest())
            parts.append(dict(name=dest.name, size=size, sha256=h.hexdigest()))
            print(k, size, "readback OK", flush=True)
    manifest = json.dumps(dict(sha256=SHA, size=N, parts=parts, cloud=str(C)), indent=2) + "\n"
    check_mount()
    mf = C / "model.manifest.json"
    if not mf.exists():
        mf.write_text(manifest)
    if mf.read_text() != manifest:
        raise RuntimeError("Existing manifest differs")
    (D / "model.manifest.json").write_text(manifest)


def restore():
    check_mount()
    manifest = json.loads((C / "model.manifest.json").read_text())
    if manifest["sha256"] != SHA or manifest["size"] != N:
        raise RuntimeError("Wrong weight")
    tmp = D / "model.restore"
    dest = D / "model.ckpt"
    if dest.exists():
        validate(dest, N, SHA)
        print("Already verified")
        return
    with tmp.open("xb") as out:
        for k, part in enumerate(manifest["parts"]):
            check_mount()
            p = C / f"model-{SHA[:12]}.ckpt.{k:03d}"
            if part["name"] != p.name:
                raise RuntimeError("Invalid order")
            h = hashlib.sha256()
            with p.open("rb") as src:
                for b in iter(lambda: src.read(BLOCK), b""):
                    h.update(b)
                    out.write(b)
            if h.hexdigest() != part["sha256"]:
                raise RuntimeError("Invalid part")
        out.flush()
        os.fsync(out.fileno())
    validate(tmp, N, SHA)
    if dest.exists():
        raise FileExistsError(dest)
    tmp.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["archive", "restore"])
    args = parser.parse_args()
    (archive if args.mode == "archive" else restore)()

