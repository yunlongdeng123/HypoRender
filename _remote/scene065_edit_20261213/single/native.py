"""Single-variable queries on the original 199 physical 35K triplets.

Import before constructing Native. The frozen S1 runtime then owns the Python
'scene' package for the life of the worker, as in gpu_backend.
"""
import copy
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_backend as gpu


TAGS = {"a7": 8, "a9": 10}


def _indices(raw, cam):
    for v, n in ((raw, 199), (cam, 3)):
        gpu._require(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                     and 0 <= v < n, f"Invalid raw/camera index {raw}/{cam}")
    return int(raw), int(cam)


def _vector(v):
    a = np.asarray(v, dtype=np.float64)
    gpu._require(a.shape == (3,) and np.isfinite(a).all(), "Expected finite xyz metres in map")
    return a


def _edit(shift, actor, move, remove):
    gpu._require(isinstance(remove, (bool, np.bool_)), "remove must be boolean")
    delta, motions, removed = np.eye(4), {}, set()
    if actor is None:
        gpu._require(move is None and not remove, "Actor required for move or remove")
        if shift is not None:
            delta[:3, 3] = _vector(shift)
        return delta, motions, removed
    tag = TAGS.get(actor.lower()) if isinstance(actor, str) else actor
    gpu._require(isinstance(tag, (int, np.integer)) and tag in TAGS.values(),
                 "Expected a7/8 or a9/10")
    gpu._require(shift is None and bool(remove) != (move is not None),
                 "Choose just one of ego shift, actor removal or a9 movement")
    if remove:
        removed.add(int(tag))
    else:
        gpu._require(tag == TAGS["a9"], "Only a9 movement is supported")
        translation = _vector(move)
        if translation.any():
            motions[int(tag)] = np.eye(4)
            motions[int(tag)][:3, 3] = translation
    return delta, motions, removed


class _Exposure(gpu.Backend):
    """Reuse the locked native raster/pose/owner/closure path without its raw070 camera."""
    def __init__(self, rt, camera):
        self.rt = rt
        self.camera = camera
        # Actor existence is evaluated by the native bank at *each* timestamp,
        # including shadow queries. Never enable an actor just to edit it.
        self.tags = set(rt.b.bank.index)

    def _camera(self, delta):
        cam = self.camera
        xyz = delta[:3, 3]
        if not xyz.any():
            return cam
        edited = copy.copy(cam)
        new = gpu._array(cam.c2w).astype(np.float64)
        new[:3, 3] += self.rt.model_from_map[:3, :3] @ xyz
        inv = np.linalg.inv(new)
        edited.R, edited.T = inv[:3, :3].T.copy(), inv[:3, 3].copy()
        edited.c2w = cam.c2w.new_tensor(new)
        edited.world_view_transform = edited.c2w.inverse().T.contiguous()
        edited.full_proj_transform = edited.world_view_transform @ edited.projection_matrix
        edited.camera_center = edited.c2w[:3, 3].contiguous()
        return edited


class Native:
    """One verified runtime. Cameras 0/1/2 are left-front/front/right-front."""
    checkpoint = gpu.SHA

    def __init__(self):
        cfg = gpu._read(gpu.S / "config_C.json")
        source = Path(cfg["front3_views"])
        gpu._require(gpu._sha(source) == cfg["front3_views_sha256"], "Camera table changed")
        rows = gpu._read(source)
        self.views = {(r["raw"], r["camera"]): r for r in rows}
        gpu._require(len(rows) == 597 and set(self.views) ==
                     {(t, k) for t in range(199) for k in gpu.CAMS}, "Invalid camera coverage")
        self.strips = (gpu.S / gpu.GOLD).parent
        meta = gpu._read(self.strips / "manifest.json")
        self.frames = {r["raw"]: r for r in meta["frames"]}
        gpu._require(meta["sha256"] == gpu.SHA and meta["engineering"] is False
                     and meta["cameras"] == list(gpu.CAMS) and meta["size"] == [1440, 320]
                     and len(meta["frames"]) == 199 and set(self.frames) == set(range(199)),
                     "Unexpected reference triplets")
        with gpu._LOCK:
            self.rt = gpu._runtime()
            gpu._require(set(TAGS.values()) <= set(self.rt.b.bank.index),
                         "Missing a7 or a9 in actor bank")

    @lru_cache(maxsize=2)
    def _strip(self, raw):
        row = self.frames[raw]
        p = self.strips / row["file"]
        gpu._require(gpu._sha(p) == row["sha256"], f"Changed raw{raw:03d} reference")
        with Image.open(p) as im:
            gpu._require(im.size == (1440, 320), "Invalid strip size")
            return np.array(im.convert("RGB"))

    def gold(self, raw, cam):
        raw, cam = _indices(raw, cam)
        return self._strip(raw)[:, cam*480:(cam+1)*480].copy()

    def check(self, raw, cam):
        """Run the real unedited render, fail on any mismatch, return max pixel error."""
        return self.render(raw, cam)["gold_max_error"]

    def render(self, raw, cam, shift=None, actor=None, move=None, remove=False, layers=False):
        """Edit one variable. shift and move are metric xyz displacements in map axes.

        RGB is display uint8. All linear colors are HWC float32, scalar maps HW.
        Depth is in metres. K uses zero-based pixel centers. T_map_camera includes
        the requested ego shift. Static lighting includes the edited caster set.
        """
        raw, cam = _indices(raw, cam)
        delta, motions, removed = _edit(shift, actor, move, remove)
        name = gpu.CAMS[cam]
        row = self.views[raw, name]
        K, T = gpu.calibration(row)
        rt = self.rt
        with gpu._LOCK, rt.torch.no_grad():
            camera = rt.b.scene.get_physical(raw, name)
            expected = rt.model_from_map @ T
            expected[:3, :3] /= rt.b.scale
            timestamp = float(camera.timestamp)
            gpu._require(not camera.legacy_front and camera.camera_name == name
                         and (camera.image_width, camera.image_height, camera.raw) == (480, 320, raw)
                         and abs(timestamp - row["model_timestamp"]) < 1e-7
                         and np.allclose(gpu._array(camera.c2w), expected, rtol=0, atol=2e-5),
                         f"Physical camera mismatch at raw{raw:03d} {name}")
            exposure = _Exposure(rt, camera)
            result = exposure._query(delta, motions, removed, (0,) if layers else None)
        if layers:
            static = result.pop("parts")[0]
            result.update({"static_" + k: v for k, v in static.items()})
        error = None
        if not motions and not removed and not delta[:3, 3].any():
            error = int(np.abs(result["rgb"].astype(np.int16) - self.gold(raw, cam)).max())
            gpu._require(error == 0, f"35K playback mismatch raw{raw:03d} {name}, max={error}")
        T[:3, 3] += delta[:3, 3]
        result.update(raw=raw, camera=name, timestamp=timestamp, K=K, T_map_camera=T,
                      shadow=exposure.last_shadow, gold_max_error=error, checkpoint=gpu.SHA)
        return result
