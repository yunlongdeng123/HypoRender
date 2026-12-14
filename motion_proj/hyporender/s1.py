"""CPU S1 35K adapter for full scene-065 snapshots and physical exposures.

Use one renderer in a dedicated Linux CPU process (single-threaded BLAS).
The default releases one camera before loading the next. The optional cache
keeps three camera banks for repeated queries; close it at episode teardown.
"""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import weakref

import numpy as np


CAMERAS = ("front_left", "front", "front_right")
CHECKPOINT = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
_TRACKS = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
_VIEWS = "bbebabefee31bd2de35cc56b8a76bfdca64e5725324d95ef2a12aa1e9d84a8fe"
_MAPPING = "5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1"
_CATALOG = "c77cb365ac601f84abeac68e127c2a37d14b69d05fcd6d65650109869e44aff8"
_LOCK = threading.RLock()


def _checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed scene input: {path}")
    return data


def _load_cpu(metric):
    """Use the existing pose and rasterizer checks in Timed, never the GPU backend."""
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' and Python without -O")
    source = metric / "ego/cpu_replay.py"
    spec = importlib.util.spec_from_file_location("_hyporender_cpu_replay", source)
    module = importlib.util.module_from_spec(spec)
    paths = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = paths
    if (Path(module.cpu_backend.__file__).resolve() != metric / "cpu_backend.py"
            or Path(sys.modules["scene"].__file__).resolve() != metric / "scene.py"
            or module.SHA != CHECKPOINT or module.CAMS != CAMERAS):
        raise RuntimeError("Wrong S1 runtime; use a dedicated CPU worker")
    return module


def _change(current, logged, shift):
    """Map a box-centred edit into S1's fixed raw070 world coordinates."""
    if np.array_equal(current, logged):
        return np.eye(4)
    delta = current @ np.linalg.inv(logged)
    # Translation conjugation: T(shift) @ delta @ T(-shift).
    delta[:3, 3] += shift - delta[:3, :3] @ shift
    return delta


def _plan(state, reference, offsets, aliases, owners):
    i = state.raw
    if type(i) is not int or not 0 <= i < 199 or reference.raw != i:
        raise ValueError("Need matching scene-065 snapshots at raw000–198")
    if reference.actors.keys() != state.actors.keys():
        raise ValueError(f"raw{i:03d}: keep all original IDs, use active=False for removals")
    shift = offsets[70] - offsets[i]
    ego = _change(state.ego_pose, reference.ego_pose, shift)
    edits, physics_only = {}, []
    for alias, actor in sorted(state.actors.items()):
        logged = reference.actors[alias]
        if (actor.track_id != logged.track_id or actor.kind != logged.kind
                or (actor.kind == 1 and aliases.get(alias) != actor.track_id)):
            raise ValueError(f"raw{i:03d}: identity conflict for {alias}")
        if not actor.active:
            continue
        if alias not in owners:
            physics_only.append(alias)
            continue
        if not logged.active:
            raise ValueError(f"raw{i:03d}: no logged pose for {alias}")
        edits[owners[alias]] = _change(actor.pose, logged.pose, shift)
    return ego, edits, physics_only


def _render_view(timed, i, view, offsets, owners, plan):
    """Transform the learned per-exposure poses, including shadow casters."""
    ego, edits, physics_only = plan
    data = timed.data
    tags = [int(t) for t in data["tags"]]
    if set(tags) != set(owners.values()) or len(tags) != len(owners):
        raise ValueError("S1 asset bank differs from actor mapping")
    base = np.eye(4) if i == 70 else data["camera"][i] @ timed.inverse
    camera_delta = ego @ base
    motions, removed, unavailable = {}, set(), set()
    start_inv = np.linalg.inv(timed.start)
    for j, tag in enumerate(tags):
        if tag not in edits or not data["active"][i, j]:
            removed.add(tag)
            if tag in edits:
                unavailable.add(tag)
            continue
        # Identical to Timed.render for the unedited physical exposure. The
        # absolute snapshot delta acts on the *current* pose, not the anchor.
        native = np.eye(4)
        if i != 70:
            rel = data["rotation"][i, j] @ timed.r0[j].T
            native[:3, :3] = rel
            native[:3, 3] = data["position"][i, j] - rel @ timed.p0[j]
            native = timed.start @ native @ start_inv
        motion = edits[tag] @ native
        if not np.array_equal(motion, np.eye(4)):
            motions[tag] = motion
    K = np.array(view["K"], float)
    K[:2, 2] -= .5
    camera = np.array(view["T_source_world_from_camera"], float)
    camera[:3, 3] += offsets[70]
    if (not np.allclose(K, timed.b.K, atol=5e-5, rtol=0)
            or not np.allclose(camera, data["camera"][i], atol=1e-7, rtol=0)):
        raise ValueError(f"raw{i:03d}: camera calibration mismatch")
    out = timed.b.render(camera_delta, motions, removed)
    if np.isin(out["owner"], list(removed)).any():
        raise RuntimeError("Suppressed actor still visible")
    # Publish the physical map pose; the CPU rasterizer uses the fixed origin.
    pose = ego @ camera
    pose[:3, 3] += offsets[i] - offsets[70]
    missing = tuple(sorted(a for a, tag in owners.items() if tag in unavailable))
    out.update(K=K, T_map_camera=pose, exposure_s=view["timestamp_s"],
               raw=i, checkpoint=CHECKPOINT, owner_ids=owners.copy(),
               unavailable=missing, physics_only=tuple(sorted([*physics_only, *missing])))
    return out


def _release(timed):
    # Timed appends the missing actors to a temporary SH memmap and mutates
    # shadows._constants(k). Never reuse that mutation for a fresh backend.
    if hasattr(timed, "temp"):
        timed.b.frame.co._mmap.close()
        timed.temp.close()
    timed.b._shadows._constants.cache_clear()


class S1Renderer:
    """Synchronous, native three-camera rendering with optional per-camera caches."""
    offline_only = False
    causal = True
    source = "s1_35k_cpu"
    _cached_owner = None

    def __init__(self, metric, *, cache_cameras=False):
        metric = Path(metric).resolve()
        self._cache = {}
        self._retain = cache_cameras
        self._cpu = _load_cpu(metric)
        data = self._cpu.cpu_backend.JOBS / "hugsim_alignment_20261206/data"
        frames = json.loads(gzip.decompress(_checked(data / "physics/map_tracks.json.gz", _TRACKS)))["frames"]
        views = json.loads(_checked(data / "geometry/views.json", _VIEWS))
        table = json.loads(_checked(data / "actor_mapping.json", _MAPPING))["track_to_owner"]
        catalog = json.loads((metric / "candidates.json").read_bytes())
        if hashlib.sha256(json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != _CATALOG:
            raise ValueError("Wrong scene-065 aliases")
        self.aliases = catalog["aliases"]
        self.owners = {a: table[tid] for a, tid in self.aliases.items() if tid in table}
        self._offsets = np.array([frame["map_offset"] for frame in frames])
        self._views = {(v["raw"], v["camera"]): v for v in views}
        if (len(self._views) != 597 or len(frames) != 199 or len(self.owners) != len(table)
                or any(v["frame_timestamp_us"] != frames[v["raw"]]["timestamp_us"] for v in views)):
            raise ValueError("Incomplete or inconsistent scene inputs")

    def render(self, state, reference):
        """Query all cameras at once. State and its logged reference share raw."""
        i = state.raw
        plan = _plan(state, reference, self._offsets, self.aliases, self.owners)
        output = {}
        with _LOCK:
            owner = S1Renderer._cached_owner
            if owner is not None and owner() not in (None, self):
                raise RuntimeError("Close the other cached S1 renderer before rendering")
            if not self._cache:
                # Recover cleanly after a worker was discarded mid-load.
                shadows = sys.modules.get("shadows")
                if shadows is not None:
                    shadows._constants.cache_clear()
            if self._retain:
                S1Renderer._cached_owner = weakref.ref(self)
            for k, name in enumerate(CAMERAS):
                if k not in self._cache:
                    timed = self._cpu.Timed(k)
                    if self._retain:
                        self._cache[k] = timed
                else:
                    timed = self._cache[k]
                try:
                    view = self._views[i, "CAM_" + name.upper()]
                    output[name] = _render_view(timed, i, view, self._offsets,
                                                self.owners, plan)
                finally:
                    if not self._retain:
                        _release(timed)
                    del timed
        return output

    def close(self):
        with _LOCK:
            for timed in self._cache.values():
                _release(timed)
            self._cache.clear()
            if S1Renderer._cached_owner is not None and S1Renderer._cached_owner() is self:
                S1Renderer._cached_owner = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
