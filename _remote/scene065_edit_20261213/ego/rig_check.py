"""Exercise rig dispatch with NumPy camera and actor doubles. Never instantiate CUDA.

The production camera update and temporary bank-pose context execute on CPU.
The neural renderer, shadow evaluator and image comparison are not tested here.
"""
import argparse
from contextlib import nullcontext
import gzip
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import geometry as g
import rig
from rig import CAMERAS, CAMS, INPUTS, PLAN_FILES, native, gpu


class Tensor(np.ndarray):
    """Minimal CPU array protocol for the native camera and bank transforms."""
    def clone(self):
        return self.copy()

    def inverse(self):
        return tensor(np.linalg.inv(self))

    def new_tensor(self, value):
        return np.asarray(value).view(Tensor)

    def numpy(self):
        return np.asarray(self)

    def identity(self):
        return self

    detach = cpu = contiguous = identity


def tensor(value):
    return np.asarray(value).view(Tensor)


def qmul(dq, q):
    return tensor((Rotation.from_quat(dq[:, [1, 2, 3, 0]]) *
                   Rotation.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]])


class Double:
    checkpoint = g.MODEL

    def __init__(self, rows):
        self.views = {(v["raw"], v["camera"]): v for v in rows}
        self.present = True
        self.error = 0.
        self.count = 0
        # Use a nontrivial scaled, rotated coordinate frame to catch sign,
        # direction and double-normalization errors in both translations.
        self.transform = np.eye(4)
        self.transform[:3, :3] = .025 * Rotation.from_euler("z", .78).as_matrix()
        self.transform[:3, 3] = -self.transform[:3, :3] @ [2250., 1366., -20.]
        bank = SimpleNamespace(index={8: 0, 10: 1, 21: 2}, pose=self.pose)
        b = SimpleNamespace(scene=self, scale=.025, bank=bank)
        self.rt = SimpleNamespace(b=b, torch=SimpleNamespace(no_grad=nullcontext), owner=self,
                                  model_from_map=gpu.map_to_model(self.transform),
                                  qmul=qmul, rotation=Rotation)

    def pose(self, t):
        return (tensor([[0., 1., t], [1., 2., t], [2., 3., t]]),
                tensor([[1., 0., 0., 0.]]*3), tensor([True, self.present, True]))

    def get_physical(self, raw, name):
        row = self.views[raw, name]
        k = np.asarray(row["K"])
        pose = self.transform @ row["T_source_world_from_camera"]
        pose[:3, :3] /= self.rt.b.scale
        pose[1, 3] += self.error
        self.count += 1
        return SimpleNamespace(c2w=tensor(pose), legacy_front=False, raw=raw, camera_name=name,
                               image_width=480, image_height=320, timestamp=row["model_timestamp"],
                               fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2],
                               projection_matrix=tensor(np.eye(4)))

    @staticmethod
    def gold(i, k):
        # A dispatch token only. No rendered image is simulated or saved.
        return (i, k)


def dispatch(exposure, delta, motions, removed, ids):
    rt = exposure.rt
    bank = rt.b.bank
    cam = exposure._camera(delta)
    i, k = cam.raw, CAMS.index(cam.camera_name)
    original = rt.owner.pose(cam.timestamp)
    assert not removed and set(motions) <= {10}
    with gpu._Runtime.poses(rt, motions, removed):
        p, q, avail = bank.pose(cam.timestamp)
        assert np.array_equal(avail, original[2]) and np.allclose(q, original[1])
        assert np.array_equal(p[[0, 2]], original[0][[0, 2]])
        actor_move = p[1] - original[0][1]
    assert np.array_equal(bank.pose(cam.timestamp)[0], original[0])
    exposure.last_shadow = None
    sent = dict(rgb=(i, k), edited_camera=cam.c2w, actor_move=actor_move)
    if ids is not None:
        assert ids == (0,)
        sent["parts"] = {0: {"visible": (i, k)}}
    return sent


def reject(fn, reason):
    try:
        fn()
    except ValueError as exc:
        assert reason in str(exc), exc
        return
    raise AssertionError("Unexpected acceptance: " + reason)


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def exercise(files, receipt, rows):
    plans = {name: p["rows"] for f in PLAN_FILES for name, p in json.loads(files[f])["branches"].items()}
    offsets = np.asarray(receipt["map_offsets_m"])
    double = Double(rows)
    with patch.object(rig, "_read", return_value=files), patch.object(native, "Native", return_value=double), \
            patch.object(native._Exposure, "_query", dispatch):
        engine = rig.Rig(None)
        assert engine.native is double and double.count == 597
        assert set(plans)-set(engine.cases) == {"residual_brake"}
        calls = both = layers = zero = 0
        biggest = 0.
        order = np.random.default_rng(65).permutation(g.N).tolist()
        for name in engine.cases:
            for raw in order:
                obs = plans[name][raw]
                shift, move = (np.asarray(obs[key+"_delta_map_m"]) for key in ("ego", "a9"))
                need_layers = raw in (0, 62, 119, 198)
                packet = engine.render(name, raw, layers=need_layers)
                assert tuple(packet) == CAMERAS
                for idx, key in enumerate(CAMERAS):
                    view = packet[key]
                    cal = double.views[raw, CAMS[idx]]
                    assert view["raw"] == raw and view["camera"] == CAMS[idx]
                    assert view["timestamp"] == cal["model_timestamp"] and view["checkpoint"] == g.MODEL
                    assert (view.get("static_visible") == (raw, idx)) == need_layers
                    assert "parts" not in view
                    identity = not shift.any() and not move.any()
                    assert view["gold_max_error"] == (0 if identity else None)
                    pos = np.array(cal["T_source_world_from_camera"])
                    pos[:3, 3] += shift
                    expected = double.transform @ pos
                    expected[:3, :3] /= double.rt.b.scale
                    pos[:3, 3] += offsets[raw]
                    k = np.array(cal["K"])
                    k[:2, 2] -= .5
                    assert np.array_equal(k, view["K"])
                    biggest = max(biggest, float(abs(view["T_map_camera"] - pos).max()),
                                  float(abs(view["edited_camera"] - expected).max()),
                                  float(abs(view["actor_move"] - double.transform[:3, :3] @ move).max()))
                    calls += 1
                    both += int(shift.any() and move.any())
                    zero += int(identity)
                    layers += int(need_layers)
        assert calls == len(engine.cases)*597 and both and zero and biggest < 1e-9
        assert list(engine.render("fast4", 70, ("front_right", "front"))) == ["front_right", "front"]
        for raw in (-1, True, 199, 70.):
            reject(lambda: engine.render("log", raw), "Invalid raw")
        for cams in ([], ["front", "front"], ["rear"], "front"):
            reject(lambda: engine.render("log", 70, cams), "distinct")
        for case in ("residual_brake", "unknown"):
            reject(lambda: engine.render(case, 80), "unapproved")
        double.present = False
        reject(lambda: engine.render("idm_brake", 80), "absent")
        double.present = True
        double.error = .01
        reject(lambda: engine.render("log", 80), "Physical camera")
        double.error = 0.
        double.views[80, "CAM_FRONT"]["model_timestamp"] += .001
        reject(lambda: rig.Rig(None), "fingerprint")
        reject(lambda: rig._bind(dict(files, **{"causal.json": files["causal.json"]+b" "})), "Outdated")
        wrong = json.loads(files["rig.json"])
        wrong["map_offsets_m"][8][2] += .01
        reject(lambda: rig._bind(dict(files, **{"rig.json": encode(wrong)})), "map offsets")
        return dict(accepted=list(engine.cases), rejected=sorted(set(plans)-set(engine.cases)),
                    dispatches=calls, combined=both, identity=zero, layers=layers,
                    max_abs_transform_error=biggest, negative_tests=15)


def run(check=False, checks=g.CHECKS):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    files = {f: (checks / f).read_bytes() for f in INPUTS}
    tracks = (g.DATA/"physics/map_tracks.json.gz").read_bytes()
    views = (g.DATA/"geometry/views.json").read_bytes()
    assert g.sha(tracks) == g.TRACK_SHA and g.sha(views) == g.VIEWS_SHA
    rows = json.loads(views)
    offsets = [f["map_offset"] for f in json.loads(gzip.decompress(tracks))["frames"]]
    receipt = dict(schema="scene065.ego.rig.v1", camera_fingerprint=g.camera_fingerprint(rows),
                   checkpoint_sha256=g.MODEL, map_offsets_m=offsets,
                   input_sha256={f: g.sha(data) for f, data in files.items()},
                   source_sha256={p.name: g.sha(p.read_bytes()) for p in
                                  (g.HERE/"rig.py", g.HERE/"rig_check.py", g.HERE/"geometry.py",
                                   g.HERE.parent/"single/native.py", g.HERE.parent/"gpu_backend.py")},
                   cpu_dispatch_pass=True, gpu_queries=0, rendered_images=0,
                   scope="NumPy doubles, native camera and temporary actor transforms, no raster or shadows")
    # Exercise the same constructor with an in-memory draft before any receipt is saved.
    receipt["tests"] = exercise(dict(files, **{"rig.json": encode(receipt)}), receipt, rows)
    path = checks / "rig.json"
    data = encode(receipt)
    if not check:
        path.write_bytes(data)
    assert path.read_bytes() == data
    assert set(rig._bind(rig._read(checks))[0]) == set(receipt["tests"]["accepted"])
    print(g.sha(data), receipt["tests"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
