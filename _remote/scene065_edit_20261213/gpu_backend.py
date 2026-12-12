"""Read-only S1 35K camera queries at the three raw070 exposures.

Each request supplies absolute rigid *changes* in the map frame, in metres.
The original learned pose, lighting and rig are re-evaluated for every query.
Only Backend construction needs CUDA. Metadata and geometry are CPU-safe.
"""
import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import threading
from contextlib import contextmanager, redirect_stdout
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np


S = Path("/root/autodl-tmp/_wsjob/S1_front3_vehicle_box_only_20261210")
SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
from scene import NAMES
EDITABLE = tuple(NAMES[key] for key in ('a3', 'a9', 'a20'))
RAW = 70
OFFSET = np.array([-.07320941034027466, -.052908530124498504, .5287864887962024])
GOLD = "extension40/media/step_035000/raw070.png"
PINS = {
    GOLD: "66583a660b88160dd14583ae25995b097471e775b48563b23690cc6827f75b93",
    "config_C.json": "241fa864663c620a47805b9c52a58cc1b9a8b5c98aa68e71ecddbc7a442ea32a",
    "inputs/transform_matrix.txt": "0c4731e2d3b60d88570ec9e9744fa5b518654fc9afcfe3afa20d2c5e3d700ce6",
    "review/screen_geometry.py": "5a7e0b43a7cfee9d548892bec561e344a74b8b0e1e8838738e2aed80501595c5",
    "code/train.py": "25ec0f98a17d0bdd9287fe5c3d9e4af8e4cbf0986d8d31ef51e1eea6b50708d8",
    "code/rendering.py": "3e12a940324cfd14c5f250e2948aaf69561f4516a468663a3a095219f9c964bb",
    "code/components.py": "4484802267f3d45ef55d867db741e1cb22afe5fe74d3dda3c516e7dcb17dcead",
    "base_code/front3_data.py": "0ecdf4460ddac5d63483df7967e66bcafacb9d1540ad1b7d410fc4b285021d2d",
    "base_code/pair_render.py": "252ece576d1b3d8574ccdb780685fb904c801791d5827d512602e1669c8978cc",
    "base_code/editable_models.py": "bc8cfda919aeba6b5f6dd086da802c0dfe61f79235b4dcff3331219c85fdc060",
    "engine/scene/cameras.py": "4917a2753f902995a438ecd6c1b5f794fe3f6114fed5ae9357bb7fbcad065cae",
    "engine/gaussian_renderer/__init__.py": "dd06498822187e428c7b5db15b80e93ca88a5bef1cf88ad0ed82bce8508f551a",
}
_LOCK = threading.RLock()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _rigid(value):
    a = np.asarray(value, dtype=np.float64)
    _require(a.shape == (4, 4) and np.isfinite(a).all(), "Invalid transform")
    r = a[:3, :3]
    _require(np.allclose(a[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
             and np.max(abs(r.T @ r - np.eye(3))) < 1e-5 and np.linalg.det(r) > 0,
             "Expected a proper SE(3) transform")
    return a


def map_to_model(normalization):
    shift = np.eye(4)
    shift[:3, 3] = -OFFSET
    return normalization @ shift


def conjugate(model_from_map, change):
    """Apply offsets and the model length scale to translation only once."""
    change = _rigid(change)
    if np.array_equal(change, np.eye(4)):
        return change
    return _rigid(model_from_map @ change @ np.linalg.inv(model_from_map))


def calibration(row):
    k = np.array(row["K"], dtype=np.float64)
    k[:2, 2] -= .5  # native rays use (u+.5-cx, v+.5-cy)
    t = np.array(row["T_source_world_from_camera"], dtype=np.float64)
    t[:3, 3] += OFFSET
    return k, _rigid(t)


def metadata():
    """Read and verify lightweight source pins only. No torch import or checkpoint read."""
    for name, digest in PINS.items():
        _require(_sha(S / name) == digest, "Source changed: " + name)
    choice = _read(S / "extension40/selected.json")
    ckpt = Path(choice["checkpoint"])
    _require((S / "runs") in ckpt.resolve(strict=True).parents, "Unexpected checkpoint location")
    record = _read(ckpt.with_suffix(".pt.json"))
    _require(choice["sha256"] == record["sha256"] == SHA and choice["step"] == record["step"] == 35000
             and ckpt.stat().st_size == record["bytes"], "35K checkpoint identity mismatch")
    cfg = _read(S / "config_C.json")
    views = Path(cfg["front3_views"])
    _require(_sha(views) == cfg["front3_views_sha256"], "Camera table changed")
    rows = [v for v in _read(views) if v["raw"] == RAW]
    _require(len(rows) == 3 and {v["camera"] for v in rows} == set(CAMS), "Incomplete triplet")
    table = {v["camera"]: v for v in rows}
    return ckpt, cfg, [table[name] for name in CAMS]


class _Runtime:
    """One isolated loader, mirrored physical cameras and a shared native actor bank."""
    def __init__(self):
        import torch
        from PIL import Image
        _require(torch.cuda.is_available(), "S1 requires a visible CUDA device")
        self.torch = torch
        torch.set_num_threads(2)
        ckpt, cfg, self.rows = metadata()
        _require(_sha(ckpt) == SHA, "Checkpoint content changed")
        screen_path = S / "review/screen_geometry.py"
        sys.path.insert(0, str(screen_path.parent))
        spec = importlib.util.spec_from_file_location("scene065_screen", screen_path)
        screen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(screen)
        audit = screen.load_pinned("scene065_attribute", screen.DIAG)
        self.tmp = tempfile.TemporaryDirectory(prefix="runtime-", dir=Path(__file__).resolve().parent)
        root = Path(self.tmp.name)
        train, isolated, norm = audit.frozen_runtime(S, root)
        self.model_from_map = map_to_model(norm)
        setup = root / "setup"
        setup.mkdir()
        cli = SimpleNamespace(
            method="SH", phase="formal", output=str(setup), until=35000, resume=str(ckpt),
            shared=False, min_seconds=0, shadow_geometry="R", shadow_objective="domain",
            evaluate_only=True, full_interface=False, checkpoint_only=True,
        )
        with isolated:
            _, b, _, counters, _, step, _ = train.setup(cli, setup, write_restore_probe=False)
        _require(step == counters["optimizer_updates"] == 35000 and not counters["smoke"],
                 "Invalid restored model state")
        b.set_step(35000)
        for model in (b.static, b.dynamic):
            model.optimizer.state.clear()
        self.b = b
        self.tags = [0] + list(train.ACTORS)
        _require(self.tags[1:] == cfg["dynamic_actor_ids"] and set(EDITABLE) <= set(self.tags)
                 and b.bank is b.dynamic.bank and b.shadow_enabled and len(b.receivers) > 0,
                 "Native actor or receiver setup mismatch")
        from components import qmul
        from gaussian_renderer import merge_kwargs
        from scipy.spatial.transform import Rotation
        self.qmul, self.merge, self.rotation = qmul, merge_kwargs, Rotation
        with Image.open(S / GOLD) as im:
            self.golden = np.array(im.convert("RGB"))
        self.cams = [b.scene.get_physical(RAW, name) for name in CAMS]
        self.checked = set()
        torch.cuda.empty_cache()

    @contextmanager
    def poses(self, motions, removed):
        # The same edited poses and visibility bits feed both editable_raster_state
        # (including local-frame SH) and ReceiverShadow.factor at each exposure.
        bank = self.b.bank
        original = bank.pose
        _require((set(motions) | removed) <= set(bank.index), "Unknown owner")
        _require(not (set(motions) & removed), "Motion supplied for a removed actor")
        edits = {}
        for t, change in motions.items():
            u = conjugate(self.model_from_map, change)
            if np.array_equal(u, np.eye(4)):
                continue
            dq = self.rotation.from_matrix(u[:3, :3]).as_quat()[[3, 0, 1, 2]]
            edits[bank.index[t]] = (u[:3, :3], u[:3, 3], dq)
        hidden = [bank.index[t] for t in removed]
        if not edits and not hidden:
            yield
            return

        def edited(timestamp):
            p, q, avail = original(timestamp)
            p, q, avail = p.clone(), q.clone(), avail.clone()
            if hidden:
                avail[hidden] = False
            for idx, (r, u, dq) in edits.items():
                p[idx] = p.new_tensor(r) @ p[idx] + p.new_tensor(u)
                q[idx] = self.qmul(q.new_tensor(dq)[None], q[idx:idx+1])[0]
            return p, q, avail

        bank.pose = edited
        try:
            yield
        finally:
            bank.pose = original


@contextmanager
def _engine_imports():
    # A simulator can already have imported its own scene.py. The native
    # loader owns the "scene" package for the remainder of this worker's
    # lifetime. Consumers import the simulator symbols before Backend(k).
    old_path = sys.path[:]
    shadowed = {name: sys.modules.pop(name) for name in
                ("scene", "common", "train", "components", "rendering") if name in sys.modules}
    try:
        yield
    except BaseException:
        sys.path[:] = old_path
        sys.modules.update(shadowed)
        raise


@lru_cache(maxsize=1)
def _runtime():
    with _engine_imports(), redirect_stdout(sys.stderr):
        return _Runtime()


def _array(tensor):
    value = tensor.detach().cpu().numpy()
    _require(np.isfinite(value).all(), "Nonfinite S1 output")
    return value


def _rgb(tensor):
    return np.ascontiguousarray(_array(tensor).transpose(1, 2, 0), dtype=np.float32)


def _display(rgb):
    return np.rint(rgb.clip(0, 1) * 255).astype(np.uint8)


class Backend:
    """All instances in one process share the read-only 35K model."""
    def __init__(self, k):
        _require(k in (0, 1, 2), "Unknown camera")
        self.k = k
        with _LOCK:
            rt = self.rt = _runtime()
            cam = rt.cams[k]
            self.last_shadow = None
            with rt.torch.no_grad():
                available = _array(rt.b.bank.pose(cam.timestamp)[2])
            self.tags = {tag for tag, idx in rt.b.bank.index.items() if available[idx]}
            _require(set(EDITABLE) <= self.tags, "Incomplete raw070 actor roster")
            self.K, self.T = calibration(rt.rows[k])
            self.timestamp = float(cam.timestamp)
            expected = rt.model_from_map @ self.T
            expected[:3, :3] /= rt.b.scale
            _require(np.allclose(_array(cam.c2w), expected, rtol=0, atol=2e-5)
                     and (cam.image_width, cam.image_height, cam.raw) == (480, 320, RAW)
                     and abs(self.timestamp - rt.rows[k]["model_timestamp"]) < 1e-7
                     and not cam.legacy_front and cam.camera_name == CAMS[k], "Physical camera mismatch")
            if k not in rt.checked:
                base = self.render(np.eye(4), {}, set())
                gold = rt.golden[:, k*480:(k+1)*480]
                _require(np.array_equal(base["rgb"], gold), "Original camera differs from selected 35K")
                rt.checked.add(k)

    def _camera(self, delta):
        u = conjugate(self.rt.model_from_map, delta)
        cam = self.rt.cams[self.k]
        if np.array_equal(u, np.eye(4)):
            return cam
        edited = copy.copy(cam)
        new = u @ _array(cam.c2w)
        inv = np.linalg.inv(new)
        edited.R, edited.T = inv[:3, :3].T.copy(), inv[:3, 3].copy()
        edited.c2w = cam.c2w.new_tensor(new)
        edited.world_view_transform = edited.c2w.inverse().T.contiguous()
        edited.full_proj_transform = edited.world_view_transform @ edited.projection_matrix
        edited.camera_center = edited.c2w[:3, 3].contiguous()
        return edited

    def render(self, delta, motions, removed):
        return self._query(delta, motions, set(removed), None)

    def layers(self, delta, motions, removed, owners=EDITABLE):
        """Return independent premultiplied RGB/alpha/depth and joint visible contributions.

        In float model space, environment + other + sum(parts[t].contribution)
        equals rgb_linear. The static layer always uses the current caster set.
        """
        ids = tuple(dict.fromkeys((0,) + tuple(owners)))
        _require(set(ids) <= set(self.rt.tags), "Unknown layer owner")
        return self._query(delta, motions, set(removed), ids)

    def _query(self, delta, motions, removed, ids):
        rt = self.rt
        b = rt.b
        _require((set(motions) | removed) <= self.tags, "Owner unavailable at raw070")
        with _LOCK, rt.torch.no_grad(), rt.poses(motions, removed):
            cam = self._camera(delta)
            p = b.render(cam, aux=False)
            self.last_shadow = _array(b._factor(b.static.get_xyz[b.receivers], cam))
            rgb = _rgb(p["render"])
            alpha = _array(p["alpha"][0])
            visible = _array(p["feature"][4:])
            _require(visible.shape == (len(rt.tags), 320, 480)
                     and np.max(abs(visible.sum(0) - alpha)) < 1e-5, "Visible owner closure failed")
            _require(all(not visible[rt.tags.index(t)].any() for t in removed), "Removed owner visible")
            depth = _array(p["depth"][0] / p["alpha"][0].clamp_min(1e-6) / b.scale)
            owner = np.asarray(rt.tags, dtype=np.uint8)[visible.argmax(0)]
            result = dict(rgb=_display(rgb), depth=depth, alpha=alpha, owner=owner)
            if ids is None:
                return result
            env = _rgb(p["env_rgb"])
            environment = (1 - alpha[..., None]) * env
            parts = {}
            for t in ids:
                # The native rasterizer may reject a state with zero active points.
                # The joint render above already proved zero visibility on removal.
                if t in removed:
                    parts[t] = dict(premul=np.zeros_like(rgb), alpha=np.zeros_like(alpha),
                                    depth=np.zeros_like(depth), visible=visible[rt.tags.index(t)].copy())
                    continue
                layer = b.independent(cam, t)
                parts[t] = dict(premul=_rgb(layer["rgb"]), alpha=_array(layer["alpha"][0]),
                                depth=_array(layer["depth"][0] / b.scale),
                                visible=visible[rt.tags.index(t)].copy())
            # Keep opacity and depth order exactly as in the target scene.
            # Isolate contributions by zeroing the other colors in a full raster.
            state = rt.merge(*b.states(cam))
            owner_id = state["features"][:, 4:4+len(rt.tags)].argmax(1)
            rest = rt.torch.ones_like(owner_id, dtype=rt.torch.bool)

            def contribution(mask):
                subset = dict(state, colors_precomp=state["colors_precomp"] * mask[:, None])
                return _rgb(b._pass(cam, subset)[0])

            for t, part in parts.items():
                mask = owner_id == rt.tags.index(t)
                part["contribution"] = contribution(mask)
                rest &= ~mask
            other = contribution(rest)
            combined = environment + other + sum(x["contribution"] for x in parts.values())
            error = float(np.max(abs(combined - rgb)))
            _require(error < 1e-5, "Native color closure failed")
            result.update(parts=parts, env=env, environment=environment, other=other,
                          rgb_linear=rgb, closure_error=error,
                          static_rgb=parts[0]["premul"] + (1 - parts[0]["alpha"][..., None]) * env)
            return result
