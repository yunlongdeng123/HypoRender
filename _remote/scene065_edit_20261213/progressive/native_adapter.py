"""One scene-065 edit per original 35K exposure. Only Adapter() loads CUDA.

Run native_adapter.py --check to verify names, timestamps, poses and camera
bindings without constructing the S1 runtime or writing to the experiment.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ego"))
import rig
import geometry as g
from rig import gpu, native, require

LOCAL = ROOT.parent.name == "_remote"
CHECKS = g.CHECKS if LOCAL else ROOT / "ego/checks"
DATA = g.DATA if LOCAL else gpu.S.parent / "hugsim_alignment_20261206/data"
CSV_SHA = "664f964fa36d5b8b2f97cf8c53d3da4244297551efaaeb8761b271095e896f6d"
CATALOG_SHA = "c77cb365ac601f84abeac68e127c2a37d14b69d05fcd6d65650109869e44aff8"


def _catalog():
    """Resolve the original candidate track IDs in both directions."""
    table = gpu._read(ROOT / "candidates.json")
    registry = gpu._read(ROOT / "registry.json")
    mapping = gpu._read(DATA / "actor_mapping.json")
    digest = g.sha(json.dumps(table, sort_keys=True, separators=(",", ":")).encode())
    require(digest == CATALOG_SHA and table["scene_key"] == "waymo-val-065"
            and table["sha256"] == registry["catalog_sha"] == CSV_SHA, "Candidate catalog changed")
    if LOCAL:
        # The server uses the pinned scene-only export above.
        raw = g.ALIASES.read_bytes()
        rows = [r for r in csv.DictReader(raw.decode("utf-8-sig").splitlines())
                if r["scene_key"] == table["scene_key"]]
        require(g.sha(raw) == CSV_SHA and len(rows) == len(table["aliases"])
                and {r["actor_alias"]: r["track_id"] for r in rows} == table["aliases"],
                "Candidate page disagrees with export")
    tags = {}
    for alias in ("a3", "a9"):
        tid = table["aliases"][alias]
        entry = registry["aliases"][alias]
        tag = mapping["track_to_owner"][tid]
        require(entry["renderable"] and entry["tag"] == gpu.NAMES[alias] == tag
                and mapping["owner_to_track"][str(tag)] == tid, "Incorrect visual asset for " + alias)
        tags[alias] = tag
    require(tags["a3"] != tags["a9"] == native.TAGS["a9"], "Ambiguous actor binding")
    return tags


def source_views():
    if LOCAL:
        data = (DATA / "geometry/views.json").read_bytes()
        require(g.sha(data) == g.VIEWS_SHA, "Changed camera table")
        return json.loads(data)
    _, config, _ = gpu.metadata()
    return gpu._read(Path(config["front3_views"]))


def check():
    tags = _catalog()
    _, offsets, fingerprint = rig._bind(rig._read(CHECKS))
    rows = source_views()
    require(gpu.SHA == g.MODEL and gpu.CAMS == g.CAMS
            and g.camera_fingerprint(rows) == fingerprint, "Camera or model mismatch")
    raw = (DATA / "physics/map_tracks.json.gz").read_bytes()
    require(g.sha(raw) == g.TRACK_SHA, "Physical tracks changed")
    frames = json.loads(gzip.decompress(raw))["frames"]
    require([f["raw"] for f in frames] == list(range(g.N))
            and np.array_equal([f["map_offset"] for f in frames], offsets), "Map frame mismatch")
    require(all(r["frame_timestamp_us"] == frames[r["raw"]]["timestamp_us"] for r in rows),
            "Changed exposure clocks")
    aliases = gpu._read(ROOT / "candidates.json")["aliases"]
    tracks = {aliases[k] for k in tags}
    require(all(tracks <= {b["track_id"] for b in f["boxes"]} for f in frames),
            "Missing physical observation")
    return dict(scene="waymo-val-065", actors=list(tags), catalog_sha256=CSV_SHA,
                checkpoint=g.MODEL, tracks_sha256=g.TRACK_SHA, exposures=len(rows),
                camera_fingerprint=fingerprint, gpu_queries=0, binding_verified=True)


def _vector(value):
    array = np.asarray(value)
    require(array.shape == (3,) and array.dtype.kind in "fiu"
            and not any(isinstance(x, (bool, np.bool_)) for x in value),
            "Expected numeric displacement in map metres")
    return native._vector(value)


class Adapter:
    """Keep the calibrated rig and immutable bank. Rebuild edits on every query."""
    checkpoint = g.MODEL

    def __init__(self):
        self.tags = _catalog()
        self.rig = rig.Rig(CHECKS)
        self.native = self.rig.native
        rt = self.native.rt
        require(set(self.tags.values()) <= set(rt.b.bank.index)
                and rt.b.shadow_enabled and rt.b.bank is rt.b.dynamic.bank,
                "Missing editable owner or shared shadow bank")

    def render(self, raw, cam, *, ego_delta=(0., 0., 0.), a9_delta=(0., 0., 0.),
               delete=None, layers=False):
        """Map-space XYZ metres. cam 0/1/2 denotes front left/front/front right."""
        raw, cam = native._indices(raw, cam)
        require(type(layers) is bool and (delete is None or type(delete) is str and delete == "a3"),
                "Expected a boolean layers flag and optional a3 deletion")
        shift, move = _vector(ego_delta), _vector(a9_delta)
        require(sum(map(bool, (shift.any(), move.any(), delete))) <= 1, "One edit at a time")
        delta, motions = np.eye(4), {}
        delta[:3, 3] = shift
        lead = self.tags["a9"]
        if move.any():
            motions[lead] = np.eye(4)
            motions[lead][:3, 3] = move
        removed = {self.tags[delete]} if delete else set()
        name = g.CAMS[cam]
        rt = self.native.rt
        with gpu._LOCK, rt.torch.no_grad():
            camera, K, pose = self.rig._physical(raw, name)
            if motions:
                bank = rt.b.bank
                require(bool(bank.pose(camera.timestamp)[2][bank.index[lead]]), "a9 absent at exposure")
            exposure = native._Exposure(rt, camera)
            # The native transaction covers the primary pass, shadow receivers,
            # independent static layer and joint colour contributions together.
            result = exposure._query(delta, motions, removed, (0,) if layers else None)
        if layers:
            static = result.pop("parts")[0]
            result.update({"static_" + k: v for k, v in static.items()})
        if removed:
            require(not np.any(result["owner"] == self.tags[delete]), "Deleted owner still visible")
        error = None
        if not motions and not removed and not shift.any():
            require(np.array_equal(result["rgb"], self.native.gold(raw, cam)),
                    f"Original 35K replay mismatch raw{raw:03d} {name}")
            error = 0
        pose[:3, 3] += shift
        result.update(raw=raw, camera=name, timestamp=float(camera.timestamp), K=K,
                      T_map_camera=pose, shadow=exposure.last_shadow,
                      gold_max_error=error, checkpoint=self.checkpoint)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(check(), sort_keys=True))
