"""Single-camera S1 35K CPU rendering at raw070, in metric map coordinates.

One instance owns one camera. Use one worker at a time on the 2 GiB host.
Results are independent arrays. Depth is opacity-normalized camera z in metres.
"""
from pathlib import Path
import ctypes
import os
import sys
import zipfile

import numpy as np

JOBS = Path(os.environ.get("SCENE065_JOBS", "/root/autodl-tmp/_wsjob"))
VIS = JOBS / "streetworld_iteration_20261212/visual"
ANCHOR = VIS.parent / "cpuanchor"
SOURCE = JOBS / "S1_front3_vehicle_box_only_20261210/extension40/media/step_035000/raw070.png"


def _load_frame(k):
    # Keep the native rasterizer, including its exact tie order. The ordinary
    # Frame constructor retains all N x 48 SH coefficients twice during sorting.
    # Instead scatter them from the NPZ in bounded blocks.
    if "avx512f" not in Path("/proc/cpuinfo").read_text().split():
        raise RuntimeError("The frozen CPU rasterizer requires AVX512F")
    paths = sys.path[:]
    sys.path[:0] = [str(VIS), str(ANCHOR)]
    try:
        import splat
        import shadows
    finally:
        sys.path[:] = paths
    if Path(splat.__file__).resolve() != VIS / "splat.py" or Path(shadows.__file__).resolve() != ANCHOR / "shadows.py":
        raise RuntimeError("unexpected CPU renderer")
    splat.lib = ctypes.CDLL(str(Path(__file__).resolve().parent / 'libsplat_metric.so'))
    splat.lib.render.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]+[ctypes.c_void_p]*11
    splat.lib.render.restype = None
    splat.lib.sky_image.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3
    splat.lib.sky_image.restype = None
    f = splat.Frame.__new__(splat.Frame)
    f.k, f.threads = k, 1
    path = ANCHOR / f"raw070_{k}.npz"
    with np.load(path, allow_pickle=False) as d, np.load(ANCHOR / f"aux070_{k}.npz", allow_pickle=False) as aux:
        f.origin = np.eye(4)
        f.origin[:3, 3] = aux["origin"]
        f.O = aux["O"]
        f.cam = aux["local_T"].astype("d")
        f.cam[:3] = f.O.T @ f.cam[:3]
        f.K, f.dir, f.sky = d["K"], d["direction"], d["sky"]
        if np.max(abs(f.origin @ f.cam - d["T"])) >= .001:
            raise ValueError("raw070 world transform mismatch")
        tag = d["tag"]
        n = len(tag)
        f.tags = np.unique(tag)
        if not (0 <= f.tags.min() and f.tags.max() < 32 and tag.dtype == np.int32):
            raise ValueError("bad owner index")
        xyz = np.asarray(aux["local_xyz"] @ f.O, dtype="f")
        q = (xyz - f.cam[:3, 3].astype("f")) @ f.cam[:3, :3].astype("f")
        z = np.maximum(.01, q[:, 2])
        u = (q[:, 0] * f.K[0, 0] / z + f.K[0, 2]) // 16
        v = (q[:, 1] * f.K[1, 1] / z + f.K[1, 2]) // 16
        tile = 64 * np.clip(v, -1, 21) + np.clip(u, -1, 31)
        tile[q[:, 2] <= 0] = 2000
        order = np.lexsort((q[:, 2], tile))
        del q, u, v, z, tile
        f.indices = np.empty(n, dtype="i")
        f.indices[order] = np.arange(n, dtype="i")
        f.raw = np.empty((n, 11), dtype="f")
        f.raw[:, :3] = xyz[order]
        del xyz
        f.raw[:, 3] = d["opacity"][order]
        f.raw[:, 4:10] = d["cov"][order]
        f.raw[:, 10].view("i")[:] = tag[order]
        f.shadow = d["shadow"][order]
        del tag, order
    with zipfile.ZipFile(path) as archive, archive.open("sh.npy") as src:
        fmt = np.lib.format
        if fmt.read_magic(src) != (1, 0):
            raise ValueError("expected v1 frozen SH array")
        shape, fortran, dtype = fmt.read_array_header_1_0(src)
        if shape != (n, 16, 3) or fortran or dtype != np.float32:
            raise ValueError("unexpected SH layout")
        f.co = np.empty(shape, dtype="f")
        block = 32768
        for start in range(0, n, block):
            slots = f.indices[start:start+block]
            buf = src.read(len(slots) * 48 * 4)
            f.co[slots] = np.frombuffer(buf, dtype="f").reshape(len(slots), 16, 3)
    f.stats = np.zeros(5)
    f.rgb = np.empty((320, 480, 3), "uint8")
    f.z = np.empty((320, 480), "f")
    f.alpha = np.empty_like(f.z)
    f.tag = np.empty_like(f.z, dtype="uint8")
    return f, splat, shadows


def _rigid(value):
    m = np.asarray(value, dtype="d")
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("invalid transform")
    r = m[:3, :3]
    if np.max(abs(r.T @ r - np.eye(3))) > 1e-5 or np.linalg.det(r) < 0:
        raise ValueError("expected rigid orientation")
    return m


class Backend:
    def __init__(self, k):
        if k not in (0, 1, 2):
            raise ValueError("camera index must be 0, 1 or 2")
        self.k = int(k)
        self.frame, self._splat, self._shadows = _load_frame(self.k)
        f = self.frame
        self.tags = set(map(int, f.tags)) - {0}
        self.T = f.origin @ f.cam
        self.K = f.K.astype("d")
        self.K[:2, 2] -= .5
        self._inv_k = np.linalg.inv(self.K)
        self.env = np.load(ANCHOR / "env.npy", mmap_mode="r", allow_pickle=False)
        if self.env.shape != (6, 1024, 1024, 3) or self.env.dtype != np.float32:
            raise ValueError("unexpected sky cube")
        self.last_shadow = None

    def render(self, delta, motions, removed):
        delta = _rigid(delta)
        removed = set(removed)
        if (set(motions) | removed) - self.tags or set(motions) & removed:
            raise ValueError("unknown raw070 owner or contradictory actor edit")
        motions = {k: _rigid(value) for k, value in motions.items()}
        f = self.frame
        ray = np.ascontiguousarray(f.O @ delta[:3, :3] @ f.cam[:3, :3] @ self._inv_k, dtype="f")
        vp = self._splat.vp
        self._splat.lib.sky_image(f.threads, vp(ray), vp(self.env), vp(f.sky))
        # Replace *all* receiver factors on every query, including restores.
        indices, shadow = self._shadows.factors(self.k, motions, self.tags - removed)
        self.last_shadow = shadow
        bgr, depth, alpha, owner = f.render(delta, motions, removed, (indices, shadow))
        if not np.isfinite(depth).all() or not np.isfinite(alpha).all() or not np.isfinite(shadow).all():
            raise FloatingPointError("nonfinite CPU render")
        if any(np.any(owner == tag) for tag in removed):
            raise RuntimeError("removed owner visible")
        return dict(rgb=bgr[:, :, ::-1].copy(), depth=depth.copy(), alpha=alpha.copy(), owner=owner.copy())
