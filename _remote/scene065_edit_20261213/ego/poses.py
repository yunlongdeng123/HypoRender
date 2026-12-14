"""Derive every physical exposure's S1 pose in a short CPU-only process.

The CPU raw070 payload has only actors present at that instant. Supply the
other canonical actor Gaussians from the same frozen inference state. Never
force a vehicle into a scene frame where the S1 bank marks it absent.
"""
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "single")]
from cpu_backend import ANCHOR
import gpu_backend as gpu
from scene import sha, read, save
from geometry import camera_fingerprint

CACHE = HERE / "pose_cache"


def build():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__
    ckpt, cfg, _ = gpu.metadata()
    assert sha(ANCHOR / "extract.py") == "834be27b8cb92d560d5bd068a1da76f0361089da3247cceba6efbca1e845fcce"
    assert sha(ANCHOR / "env.json") == "08e3355aba9ea97c34698fce7e252e3a9934adf8adaeb798d6e288c84f26fe0a"
    assert sha(ANCHOR / "audit.json") == "39741f53372c73c31440857fc4082425be720ce2183c1ee06b91d2ec72cc5688"
    inference = ANCHOR / "inference.pt"
    files = read(ANCHOR / "audit.json")["files"]
    env = read(ANCHOR / "env.json")
    files.update({"env.npy": env["sha256"], "inference.pt": env["source_sha256"]})
    assert all(sha(ANCHOR / name) == h for name, h in files.items())
    assert sha(ckpt) == gpu.SHA
    CACHE.mkdir(exist_ok=True)
    rows = read(cfg["front3_views"])
    fingerprint = camera_fingerprint(rows)
    print("35K", gpu.SHA, "camera fingerprint", fingerprint, flush=True)
    assert fingerprint == read(HERE / "checks/geometry.json")["cameras"]["fingerprint"]
    sys.path.insert(0, str(ANCHOR))
    import extract as ex
    torch = ex.torch
    torch.set_num_threads(1)
    with torch.inference_mode():
        state = torch.load(str(inference), map_location="cpu", weights_only=False, mmap=True)
        assert state["step"] == 35000 and state["method"] == "SH"
        bank = ex.Bank(state)
        table = {(v["raw"], v["camera"]): v for v in rows}
        proofs = []
        for k, name in enumerate(gpu.CAMS):
            with np.load(ANCHOR / ("aux070_%s.npz" % k)) as z:
                tags, basis = z["actors"], z["O"]
                mask = z["available"].astype(bool)
                p0, R0 = z["centers"], z["actor_rot"]
            assert tags.tolist() == ex.A and np.allclose(basis, ex.O)
            poses, rotations, available, cameras = [], [], [], []
            for i in range(199):
                view = table[i, name]
                p, q, valid = bank.pose(view["model_timestamp"])
                poses.append(p.numpy() * ex.U)
                rotations.append(ex.rotation(q).numpy())
                available.append(valid.numpy())
                cameras.append(gpu.calibration(view)[1])
            positions = np.stack(poses)
            rot = np.stack(rotations)
            active = np.stack(available).astype(bool)
            assert np.allclose(p0, positions[70]) and np.allclose(R0, rot[70])
            assert np.array_equal(active[70], mask)
            assert np.max(abs(np.linalg.det(rot[active]) - 1)) < 1.e-5
            # Missing actors start in a canonical identity pose in local model axes.
            missing = tags[~mask]
            idx = np.flatnonzero(np.isin(state["owner"].numpy(), missing))
            degree, xyz, dc, rest, scale, quat, opacity = state["dynamic"]
            sel = torch.from_numpy(idx)
            linear = (torch.tensor(basis.T, dtype=torch.float32) @ ex.mat(ex.F.normalize(quat[sel], dim=-1)))
            linear = linear * (scale[sel].exp() * ex.U)[:, None, :]
            cov = torch.bmm(linear, linear.transpose(1, 2))
            extra = np.empty((len(idx), 11), np.float32)
            extra[:, :3] = (xyz[sel].numpy()*ex.U) @ basis
            extra[:, 3] = opacity[sel, 0].sigmoid().numpy()
            extra[:, 4:10] = cov[:, [0,0,0,1,1,2], [0,1,2,1,2,2]].numpy()
            extra[:, 10].view(np.int32)[:] = state["owner"][sel].numpy()
            co = torch.cat([dc[sel], rest[sel]], 1).numpy()
            assert degree == 3 and set(extra[:, 10].view(np.int32)) == set(missing)
            path = CACHE / ("timed_%d.npz" % k)
            np.savez(path, position=positions, rotation=rot, active=active, tags=tags,
                     camera=np.stack(cameras), K=np.stack([table[i, name]["K"] for i in range(199)]),
                     extra=extra, co=co)
            proofs.append(dict(camera=name, sha256=sha(path), extra_tags=missing.tolist(),
                               extra_points=len(idx), min_present=int(active.sum(1).min()),
                               max_present=int(active.sum(1).max())))
            print(proofs[-1], flush=True)
    assert not torch.cuda.is_initialized()
    save(HERE / "checks/poses.json", dict(verified=True, checkpoint=gpu.SHA, cameras=fingerprint, exposures=597,
         assets=files, pose_files=proofs, gpu=False, source=sha(__file__),
         backend=sha(HERE.parent / "cpu_backend.py"), rasterizer=sha(HERE.parent / "libsplat_metric.so")))


if __name__ == "__main__":
    build()
