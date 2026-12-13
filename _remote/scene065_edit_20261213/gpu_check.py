"""CPU geometry checks for gpu_backend. --assets adds a remote metadata audit."""
import argparse
import json
import sys
from types import SimpleNamespace
import numpy as np

import gpu_backend as gpu


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def change(center, angle, shift):
    d = np.eye(4)
    d[:3, :3] = yaw(angle)
    d[:3, 3] = center - d[:3, :3] @ center + shift
    return d


def check_geometry(norm, views):
    scale = np.linalg.norm(norm[:3, 0])
    model = gpu.map_to_model(norm)
    p = np.array([2310.7, 1366.1, -18.32])
    x = np.r_[p + np.array([1.1, -.4, .27]), 1.]
    motions = [change(p, 0, [m, 0, 0]) for m in (1., 3., 5.)]
    motions += [change(p, .2, [1., .7, 0]), change(p, -.15, [-1., -.4, .01])]
    ego = change(p - [8., 0, 0], -.07, [1., .1, .01])
    error_m, error_px = [], []
    for row in views:
        k, t = gpu.calibration(row)
        raw = np.array(row["T_source_world_from_camera"])
        principal = np.array(row["K"])[:2, 2]
        np.testing.assert_allclose(k[:2, 2], principal - .5, atol=0, rtol=0)
        np.testing.assert_allclose(t[:3, 3], raw[:3, 3] + gpu.OFFSET)
        np.testing.assert_array_equal(gpu.conjugate(model, np.eye(4)), np.eye(4))
        source_cam = norm @ raw
        source_cam[:3, :3] /= scale
        target_cam = gpu.conjugate(model, ego) @ source_cam
        for motion in motions:
            moved = gpu.conjugate(model, motion) @ (norm @ (x - np.r_[gpu.OFFSET, 0]))
            expected = np.linalg.inv(ego @ t) @ motion @ x
            actual = np.linalg.inv(target_cam) @ moved
            actual[:3] /= scale
            error_m.append(np.abs(actual - expected).max())
            projected = k @ actual[:3]
            native = np.array(row["K"]) @ expected[:3]
            error_px.append(abs(projected[:2] / projected[2] -
                                (native[:2] / native[2] - .5)).max())
    assert max(error_m) < 1e-8 and max(error_px) < 1e-6
    invalid = [np.diag([-1., 1., 1., 1.]), np.eye(3), np.eye(4)*2,
               np.full((4, 4), np.nan), np.diag([1., 2., 1., 1.])]
    for m in invalid:
        try:
            gpu.conjugate(model, m)
        except ValueError:
            continue
        raise AssertionError("Invalid transform accepted")
    return dict(queries=len(error_m), max_error_m=float(max(error_m)),
                max_error_px=float(max(error_px)), invalid_rejected=len(invalid))


def fixtures():
    norm = np.eye(4)
    norm[:3, :3] = .019 * yaw(.21) @ np.diag([1, -1, -1])
    norm[:3, 3] = [-43., 24., 5.]
    rows = []
    for i in (-1, 0, 1):
        t = np.eye(4)
        t[:3, :3] = yaw(i*.75) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        t[:3, 3] = [2301., 1366.+i*.09, -18.6]
        rows.append(dict(T_source_world_from_camera=t, K=[[520., 0, 238.73],
                                                          [0, 520., 164.7], [0, 0, 1]]))
    return norm, rows


def check_pose_scope():
    """The no-motion removal case can exercise the real override without a tensor backend."""
    class Vector(np.ndarray):
        def clone(self):
            return self.copy()

    visible = np.ones(3, dtype=bool).view(Vector)
    def original(_):
        return np.zeros((3, 3)).view(Vector), np.zeros((3, 4)).view(Vector), visible

    bank = SimpleNamespace(index={key:i for i,key in enumerate(gpu.EDITABLE)}, pose=original)
    rt = gpu._Runtime.__new__(gpu._Runtime)
    rt.b = SimpleNamespace(bank=bank)
    try:
        with rt.poses({}, {gpu.NAMES['a9']}):
            assert bank.pose(0)[2].tolist() == [True, False, True]
            assert visible.all()
            raise InterruptedError()
    except InterruptedError:
        pass
    assert bank.pose is original and bank.pose(1)[2].all()
    for motions, removed in (({}, {-999}), ({gpu.NAMES['a3']: np.eye(4)}, {gpu.NAMES['a3']})):
        try:
            with rt.poses(motions, removed):
                raise AssertionError("Invalid owner state accepted")
        except ValueError:
            pass
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    out = dict(synthetic=check_geometry(*fixtures()), restore_after_error=check_pose_scope(),
               cuda_calls=0, checkpoint_loaded=False, training_updates=0)
    if args.assets:
        ckpt, cfg, rows = gpu.metadata()
        norm = np.loadtxt(gpu.S / "inputs/transform_matrix.txt")
        actor_ids = cfg["dynamic_actor_ids"]
        assert set(gpu.EDITABLE) <= set(actor_ids)
        assert len({row["model_timestamp"] for row in rows}) == 3
        out.update(source_pins=len(gpu.PINS), checkpoint_sidecar_sha256=gpu.SHA,
                   checkpoint_bytes=ckpt.stat().st_size, actor_ids=actor_ids,
                   camera_order=gpu.CAMS, camera_times=[row["model_timestamp"] for row in rows],
                   physical=check_geometry(norm, rows))
    assert "torch" not in sys.modules
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
