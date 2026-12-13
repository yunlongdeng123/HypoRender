"""Paths and small-file helpers for the raw000–198 review workbench."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[3]
REPORT = WORK / "deliverables/research/S1_front3_recam199_20261211"
ABC = WORK / "deliverables/editable_abc_20261128/evaluation_ABC"
D = Path("D:/worldsim_artifacts/S1_front3_recam199_20261211")
REMOTE = "/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211"
BRANCH = "refs/heads/research/worldsim-v9-layered-diffusion-editing"
CAMERAS = ("front_left", "front", "front_right")
CAMERA_NAMES = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
SELECTED_SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def write(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == blob:
        return
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_bytes(blob)
    os.replace(temp, path)


def emit(path: Path, value) -> None:
    write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def checked_media_path(relative: str) -> Path:
    """Accept only small delivered media paths inside this run's D-drive folder."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "media":
        raise ValueError(f"Media path outside allowlist: {relative}")
    if path.suffix.lower() not in {".webp", ".jpg", ".jpeg", ".png", ".mp4"}:
        raise ValueError(f"Unsupported delivery suffix: {relative}")
    target = (D / path).resolve()
    if D.resolve() not in target.parents:
        raise ValueError(f"Media target escaped D-drive folder: {relative}")
    return target
