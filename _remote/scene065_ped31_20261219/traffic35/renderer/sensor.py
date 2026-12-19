"""Read-only S1 articulated renderer. No dataset image enters a rendered camera."""
import contextlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import CAMS, TRACK, TAGS, check, read, sha


def restore(geometry, checkpoint, out, expected):
    job = geometry.job
    path = Path(checkpoint).resolve(strict=True)
    check(__debug__ and job / "runs" in path.parents, "Require local job checkpoint and assertions")
    receipt = read(str(path) + ".json")
    check(receipt["status"] == "COMPLETE_STATE_SAVED" and receipt["method"] == "SH"
          and receipt["step"] == expected and receipt["bytes"] == path.stat().st_size
          and receipt["sha256"] == sha(path), "Checkpoint identity")
    check(not any(p.startswith(("smoke_", "replay_")) for p in path.parts), "Engineering checkpoint")
    runtime = job / "runtime"
    os.chdir(runtime)
    sys.path[:0] = [str(runtime / "code"), str(job)]
    import train
    import torch
    from core.spec import verify
    key = verify()
    os.environ["PED31_RUN"] = key
    run = out / ("restore_%d" % os.getpid())
    run.mkdir()
    cli = SimpleNamespace(method="SH", phase="formal", output=str(run), until=expected,
                          resume=str(path), shared=False, shadow_geometry="R",
                          shadow_objective="domain", evaluate_only=True)
    _, bundle, _, counter, _, step, _ = train.setup(cli, run, write_restore_probe=False)
    check(step == expected == counter["optimizer_updates"] == bundle.step and not counter["smoke"]
          and counter.get("person_updates", 0) > 0 and bundle.shadow_enabled
          and len(bundle.receivers) and bundle.dynamic.bank is bundle.bank, "Unverified checkpoint")
    check(np.allclose(bundle.bank.transform, geometry.norm, atol=1e-10, rtol=0)
          and list(bundle.bank.actor_ids) == list(geometry.ids)
          and set(geometry.poses.values()) <= bundle.person.support, "Binding mismatch")
    # Absolute simulation states drive the scene. The learned log-only pose
    # residual must not pull newly simulated vehicles back towards the source.
    meta = dict(step=step, sha256=receipt["sha256"], source=key, device=torch.cuda.get_device_name(),
                person_updates=counter["person_updates"], receivers=len(bundle.receivers),
                pose_mode="absolute_box_world_no_log_pose_correction")
    torch.cuda.empty_cache()
    return bundle, meta


def cpu(t):
    return t.detach().cpu().numpy()


def quat(R):
    return Rotation.from_matrix(R).as_quat()[..., [3, 0, 1, 2]]


def make_camera(g, raw, name, T, K, timestamp):
    import torch
    from scene.cameras import Camera
    from front3_data import set_observation
    pose = g.model_pose(T)
    inv = np.linalg.inv(pose)
    cam = Camera(colmap_id=raw, uid=raw, R=inv[:3, :3].T.copy(), T=inv[:3, 3].copy(),
                 fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                 image=torch.zeros((3, g.height, g.width)), image_name="simulation",
                 resolution=(g.width, g.height), data_device="cpu", timestamp=timestamp)
    set_observation(cam, raw, CAMS.get(name, "CAM_FRONT"))
    check(np.max(abs(cpu(cam.c2w) - pose)) < 1e-5, "Camera normalization error")
    return cam


@contextlib.contextmanager
def patched(obj, key, value):
    own = key in vars(obj)
    prior = getattr(obj, key)
    setattr(obj, key, value)
    try:
        yield
    finally:
        if own:
            setattr(obj, key, prior)
        else:
            delattr(obj, key)


@contextlib.contextmanager
def bind(bundle, g, branch, raw, actor, meta):
    """Pose all simulated vehicles, the shadow bank and the articulated pedestrian together."""
    import torch
    from core.person import multiply

    bank, ped = bundle.bank, bundle.person
    check(ped.edit is None, "Nested body edits")
    src = g.poses[raw]
    T = g.model_pose(actor["ped31"])
    xyz = ped.transform.new_tensor(T[:3, 3], dtype=torch.float32)
    root = ped.transform.new_tensor(T[:3, :3], dtype=torch.float32)
    q = ped.transform.new_tensor(quat(T[:3, :3]), dtype=torch.float32)
    local, color, scales, opacity, local_q = ped.sample(src)
    world_points = (local @ root.T) * g.unit + xyz
    world_q = torch.nn.functional.normalize(multiply(q.expand(len(local), 4), local_q), dim=1)
    packed = torch.cat((local, color, scales, opacity, world_q), dim=1)

    def world(r):
        check(r == raw, "Body clock changed")
        if ped.edit is not None and not ped.edit[0]:
            return None
        return world_points, packed, "paired_motion"

    # Pose is called once for the raster, at neighbouring times for velocities
    # and again for shadows. Serve every query from the same simulated world.
    cache = {}
    offset = np.asarray(meta["map_offset"])
    ids = {TAGS[k]: k for k in ("a9", "a20")}
    ids.update({label: tid for label, tid in g.ids.items() if label not in ids})
    def pose(timestamp):
        key = round((float(timestamp) - meta["model_timestamp"]) / .02, 7)
        if key not in cache:
            states = actor if key == 0 else g.sample(branch, meta["physics_index"] + key, offset)
            poses = np.array([g.model_pose(states[ids[label]]) if ids[label] in states else np.eye(4)
                              for label in bank.actor_ids])
            enabled = [ids[label] in states for label in bank.actor_ids]
            cache[key] = (bank.base_positions.new_tensor(poses[:, :3, 3]),
                          bank.base_quaternions.new_tensor(quat(poses[:, :3, :3])),
                          bank.available.new_tensor(enabled))
        return cache[key]

    # The auxiliary human velocity feature is recomputed from physics, too.
    def affine(r):
        s = g.sample(branch, meta["physics_index"] + r - raw, offset)
        A = (g.norm @ s["ped31"])[:3]
        return ped.transform.new_tensor(A, dtype=torch.float32)

    with patched(bank, "pose", pose), patched(ped, "world", world), patched(ped, "affine", affine):
        p, rot, available = pose(meta["model_timestamp"])
        check(int(available.sum()) == meta["tracked_vehicles"], "Roster mismatch")
        target = np.array([actor[k][:3, 3] for k in TAGS])
        positions = np.stack([cpu(p[bank.index[TAGS[k]]]) for k in ("a9", "a20")] + [cpu(xyz)])
        restored = (np.linalg.inv(g.norm) @ np.c_[positions, np.ones(3)].T).T[:, :3]
        meta["max_root_error_m"] = float(np.linalg.norm(target - restored, axis=1).max())
        check(meta["max_root_error_m"] < .0001, "Round trip root position")
        yield


def bbox(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] if len(x) else None


def mass_metrics(visible, isolated, box):
    check(visible.shape == isolated.shape and np.isfinite(visible).all() and np.isfinite(isolated).all(),
          "Invalid visibility")
    a, b = (np.where(v > 1e-5, v, 0.) for v in (visible, isolated))
    v, i = float(a.sum()), float(b.sum())
    inside = 0.
    if box is not None:
        x0, y0, x1, y1 = box
        inside = float(a[y0:y1, x0:x1].sum())
    return dict(visible_box=bbox(a > .05), visible_pixels=int((a > .05).sum()),
                visible_mass=v, isolated_mass=i,
                visible_fraction=min(1., v/i) if i > 1e-5 else None,
                max_excess=float(np.maximum(a-b, 0.).max()),
                outside_box_fraction=max(0., (v-inside)/v) if v > 1e-5 else None)


def render_view(bundle, g, branch, raw, name, actor, T, K, meta, audit):
    import torch
    from core.person import visible
    cam = make_camera(g, raw, name, T, K, meta["model_timestamp"])
    with bind(bundle, g, branch, raw, actor, meta):
        output = bundle.render(cam, aux=False)
        image = output["render"]
        check(torch.isfinite(image).all().item() and image.shape == (3, g.height, g.width), "Invalid RGB")
        error = []
        for key, tag in TAGS.items():
            channel = None if key == "ped31" else 5 + bundle.bank.index[tag]
            seen = visible(output)[0] if channel is None else output["feature"][channel]
            isolated = bundle.independent(cam, tag)["alpha"][0]
            a = meta["actors"][key]
            a.update(mass_metrics(cpu(seen), cpu(isolated), a["box"]))
            # Camera-space centre from the renderer projection vs external calibration.
            if a["center_uv"] is not None:
                pos = g.norm @ np.asarray(a["world_box"])[:, 3]
                clip = pos @ cpu(cam.full_proj_transform)
                uv = (.5 + .5 * clip[:2] / clip[3]) * [g.width, g.height] - .5
                a["projection_error_px"] = float(np.linalg.norm(uv - a["center_uv"]))
                error.append(a["projection_error_px"])
            if audit:
                if key == "ped31":
                    with bundle.person.edited(active=False):
                        removed = bundle.render(cam, aux=False)
                    residual = visible(removed)[0]
                else:
                    removed = bundle.render(cam, aux=False, delete=tag)
                    residual = removed["feature"][channel]
                    gain = (visible(removed) - visible(output)).clamp_min(0)
                    a["ped31_gain_if_removed"] = float(gain[gain > 1e-5].sum())
                change = (image - removed["render"]).abs().amax(0)
                a.update(delete_pixels=int((change > 1/255).sum()), delete_peak=float(change.max()),
                         deleted_owner_peak=float(residual.abs().max()))
                check(a["deleted_owner_peak"] < 1e-5, "Edited identity persisted")
                del removed
        meta["max_projection_error_px"] = max(error, default=0.)
        check(meta["max_projection_error_px"] < .05, "Calibration/raster mismatch")
        if audit:
            restored = bundle.render(cam, aux=False)
            meta["restore_peak"] = float((restored["render"] - image).abs().max())
            check(meta["restore_peak"] < 1e-5, "State did not restore")
        return cpu((image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous())
