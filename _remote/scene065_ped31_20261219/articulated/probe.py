"""Standalone CUDA visibility and derivative probe. No scene models or optimizer steps."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
J = ROOT.parent / "scene065_ped31_20261219_lean"
RT = J / "runtime"
STAGES = {"four": [38, 51, 58, 77], "clip": list(range(48, 65))}
SIGNS = np.asarray(list(product((-.5, .5), repeat=3)))


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def project(local, matrix):
    h = local @ matrix[:, :3].T + matrix[:, 3]
    require((h[:, 2] > 0).all(), "Behind camera")
    return h[:, :2] / h[:, 2:] - .5


def support(raw, matrix):
    fold = "val" if raw % 5 == 4 else "train"
    with np.load(J / "observations" / (fold + ".npz"), allow_pickle=False) as z:
        i, = np.where(z["raw"] == raw)
        require(len(i) == 1, "Missing LiDAR timestamp")
        a, b = z["offsets"][i[0]:i[0] + 2]
        points, weight = z["local"][a:b], z["confidence"][a:b]
    with np.load(J / "occlusion" / ("extra_" + fold + ".npz"), allow_pickle=False) as z:
        edge = z["local"][z["raw"] == raw]
    xy = project(np.concatenate([points, edge]), matrix)
    pixels = np.floor(xy + .5).astype(int)
    valid = ((pixels >= 0) & (pixels < [480, 320])).all(1)
    return pixels[valid], np.r_[weight, np.full(len(edge), .55)][valid]


def raster(x, c, w2c, k, scale, factor):
    from utils.graphics_utils import getProjectionMatrixCenterShift
    from diff_gaussian_rasterization import GaussianRasterizer, GaussianRasterizationSettings

    w, h = 480 * factor, 320 * factor
    fx, fy, cx, cy = (float(v * factor) for v in (k[0, 0], k[1, 1], k[0, 2], k[1, 2]))
    # Rasterize in metres, keeping the original model frame and orientation.
    view = x.new_tensor(w2c)
    view[:3, 3] /= scale
    center = torch.linalg.inv(view)[:3, 3].contiguous()
    view = view.T.contiguous()
    proj = getProjectionMatrixCenterShift(.01, 1000., cx, cy, fx, fy, w, h).T.to(x)
    cfg = GaussianRasterizationSettings(image_height=h, image_width=w, tanfovx=w/(2*fx),
        tanfovy=h/(2*fy), bg=x.new_zeros(3), scale_modifier=1., viewmatrix=view,
        projmatrix=view @ proj, sh_degree=0, campos=center, prefiltered=False, debug=False)
    xyz = (x / scale).contiguous()
    depth = xyz @ view[:3, 2] + view[3, 2]
    # The S1 extension uses 21 metadata channels, depth, visibility, depth squared.
    features = x.new_zeros(len(x), 24)
    features[:, 21] = depth.detach()
    features[:, 22] = 1
    features[:, 23] = depth.detach().square()
    _, color, feat, radii = GaussianRasterizer(raster_settings=cfg)(
        means3D=xyz, means2D=torch.zeros_like(xyz, requires_grad=torch.is_grad_enabled()),
        features=features, shs=None, colors_precomp=c[:, 3:6].contiguous(),
        opacities=c[:, 9:10].contiguous(), scales=c[:, 6:9].contiguous(),
        rotations=c[:, 10:14].contiguous(), mask=(depth > .1), cov3D_precomp=None)
    require(feat.shape == (24, h, w), "S1 feature layout")
    alpha = feat[22]
    require(torch.isfinite(alpha).all() and torch.isfinite(color).all()
            and alpha.min() >= -1e-5 and alpha.max() <= 1.00001, "Invalid raster")
    return color, alpha, int((radii > 0).sum())


def backward(person, x, c, rgb, alpha, gt):
    # Only the rendered foreground and its own coverage enter the derivative test.
    loss = ((rgb - alpha[None] * rgb.new_tensor(gt)).square().sum() + .01 * alpha.sum())
    loss = loss / alpha.detach().sum().clamp_min(1.)
    named = [(n, v) for n, v in person.named_parameters() if v.requires_grad]
    grads = torch.autograd.grad(loss, (x, c, *(v for _, v in named)), allow_unused=True)
    gx, gc = grads[:2]
    require(gx is not None and gc is not None and torch.isfinite(loss), "Disconnected raster")
    require(all(g is None or torch.isfinite(g).all() for g in grads), "Nonfinite gradient")
    groups = dict(xyz=gx, rgb=gc[:, 3:6], scale=gc[:, 6:9], opacity=gc[:, 9:10], rotation=gc[:, 10:14])
    return dict(loss=float(loss.detach()), norms={k: float(g.norm()) for k, g in groups.items()},
                parameters={n: None if g is None else float(g.norm())
                            for (n, _), g in zip(named, grads[2:])})


def rgb8(chw):
    return np.rint(chw.transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8)


def overview(raw, center, gt, old, old_center, photo, isolated, mask, moved):
    tiles = []
    for src, pos, mult in ((rgb8(gt), center, 1), (old, old_center, 1), (photo, center, 4),
                           (isolated, center, 4), (mask, center, 4), (moved, center, 4)):
        x, y = np.floor(pos + .5).astype(int)
        crop = src[(y-20)*mult:(y+20)*mult, (x-16)*mult:(x+16)*mult]
        require(crop.shape == (40*mult, 32*mult, 3), "Crop outside frame")
        tiles.append(cv2.resize(crop, (192, 240), interpolation=cv2.INTER_NEAREST))
    result = np.concatenate(tiles, 1)
    cv2.putText(result, f"raw{raw:03}" + (" VAL" if raw%5 == 4 else ""), (5, 19),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3)
    cv2.putText(result, f"raw{raw:03}" + (" VAL" if raw%5 == 4 else ""), (5, 19),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def isolated(rgb, alpha):
    return rgb8((rgb + (1-alpha[None]) * .27).detach().cpu().numpy())


def run(fit, stage, out):
    import actor
    sys.path[:0] = [str(RT / "engine"), str(J)]
    from evaluation import baseline
    require(torch.cuda.is_available(), "CUDA required")
    require(not out.exists(), "Choose a new output directory")
    raws = STAGES[stage]
    with np.load(fit, allow_pickle=False) as z:
        measured, valid = z["measured"], z["valid"]
        require(not measured[4::5].any() and np.all(~measured | valid), "Invalid fit split")
    meta = fit.with_name("metrics.json")
    if meta.exists():
        rec = json.loads(meta.read_bytes())
        require(rec["rig_sha"] == sha(fit) and rec["stage"] in (stage, "all"), "Fit provenance")
    trans = np.loadtxt(RT / "inputs/transform_matrix.txt")
    with np.load(J / "observations/poses.npz", allow_pickle=False) as z:
        poses, sizes = z["T_source_actor"], z["size"]
    person = actor.Person(trans, "cuda", fit=fit)
    scale = float(person.scale)
    require(abs(scale - np.linalg.norm(trans[:3, 0])) < 1e-6, "Scene unit mismatch")
    out.mkdir(parents=True)
    rows, tiles, issues = [], [], []
    starts = time.monotonic()
    cameras = baseline._index()[0]
    labels = ["GT 480", "Old 35K", "GT 1920", "Actor 4x", "Alpha 4x", "Move 0.4m"]
    for raw in raws:
        row = dict(raw=raw, heldout=raw % 5 == 4, measured=bool(measured[raw]),
                   fit_valid=bool(valid[raw]), rendered=False)
        rows.append(row)
        grad = not row["heldout"] and (stage == "four" or raw in (48, 58, 63))
        with torch.set_grad_enabled(grad):
            sample = person.world(raw)
            if sample is None:
                issues.append([raw, "no_actor"])
                continue
            x, c, mode = sample
            require(x.shape == (len(c), 3) and c.shape[1] == 14 and len(x)
                    and torch.isfinite(x).all() and torch.isfinite(c).all(), "Invalid actor")
            require(c[:, 6:9].min() > 0 and c[:, 9].min() >= 0 and c[:, 9].max() <= 1,
                    "Invalid splat scales or opacity")
            if grad:
                # A frozen output can still be tested at the raster input boundary.
                row["actor_connected"] = [x.requires_grad, c.requires_grad]
                if not x.requires_grad: x = x.detach().requires_grad_()
                if not c.requires_grad: c = c.detach().requires_grad_()
            cam = RT / f"cache/camera_{raw:03}.npz"
            with np.load(cam, allow_pickle=False) as z:
                w2c, k, gt = z["w2c"], z["k"], z["gt"]
                require(int(z["raw"]) == raw and gt.shape == (3, 320, 480), "Wrong camera")
            rgb, a, visible = raster(x, c, w2c, k, scale, 1)
            if grad:
                row["backward"] = backward(person, x, c, rgb, a, gt)
                if min(row["backward"]["norms"].values()) <= 0:
                    issues.append([raw, "zero_output_gradient"])
                if not any(row["backward"]["parameters"].values()):
                    issues.append([raw, "no_parameter_gradient"])
        with torch.no_grad():
            x, c = x.detach(), c.detach()
            pm = k @ w2c[:3] @ trans @ poses[raw]
            center = project(np.zeros((1, 3)), pm)[0]
            uv = project(SIGNS * sizes[raw], pm)
            alpha = a.detach().cpu().numpy()
            ys, xs = np.indices(alpha.shape)
            inside = ((xs >= uv[:, 0].min()-1) & (xs <= uv[:, 0].max()+1)
                      & (ys >= uv[:, 1].min()-1) & (ys <= uv[:, 1].max()+1))
            mass = float(alpha.sum())
            px, wt = support(raw, pm)
            hits = alpha[px[:, 1], px[:, 0]]
            row.update(rendered=True, mode=str(mode), splats=len(x), visible=visible,
                       alpha_mass=mass, max_alpha=float(alpha.max()), lidar_count=len(px),
                       lidar_alpha=float(np.average(hits, weights=wt)) if wt.sum() else None,
                       lidar_hit_gt_01=int((hits > .1).sum()),
                       projected_center=center.tolist(), camera_sha256=sha(cam),
                       off_box=float(alpha[~inside].sum()/mass) if mass else None,
                       center_error_px=[float((v*alpha).sum()/mass - q)
                                        for v, q in zip((xs, ys), center)] if mass else None,
                       quaternion_error=float((c[:, 10:].norm(dim=1)-1).abs().max()))
            if not mass or not visible or row["quaternion_error"] > .001:
                issues.append([raw, "geometry_or_visibility"])
            with person.edited(active=False):
                require(person.world(raw) is None, "Delete did not hide actor")
            with person.edited(translation_m=(.4, 0., 0.)):
                xm, cm, _ = person.world(raw)
                row["translation_max_error_m"] = float(((xm-x).norm(dim=1)/scale-.4).abs().max())
            xr, cr, _ = person.world(raw)
            row["restore_max"] = max(float((xr-x).abs().max()), float((cr-c).abs().max()))
            if row["restore_max"] > 1e-5 or row["translation_max_error_m"] > 1e-4:
                issues.append([raw, "edit_or_restore"])
            if stage == "four" or raw in (48, 49, 51, 54, 58, 61, 64):
                high, ah, _ = raster(x, c, w2c, k, scale, 4)
                solo = isolated(high, ah)
                matte = rgb8(ah[None].expand(3, -1, -1).cpu().numpy())
                del high, ah
                move = isolated(*raster(xm, cm, w2c, k, scale, 4)[:2])
                view = cameras[raw, "CAM_FRONT"]
                om = np.asarray(view["K"]) @ np.linalg.inv(view["T_source_world_from_camera"])[:3] @ poses[raw]
                old_center = project(np.zeros((1, 3)), om)[0]
                old = baseline._strip(raw)[:, 480:960]
                source = RT / f"inputs/image/image_0/0065{raw:03}.png"
                photo = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)
                require(photo.shape == (1280, 1920, 3), "Wrong native photo dimensions")
                tiles.append(overview(raw, center, gt, old, old_center, photo, solo, matte, move))
                row["preview"] = True
        print(raw, mode, "alpha", round(mass, 2), "lidar", row["lidar_alpha"], flush=True)
    if tiles:
        header = np.full((36, tiles[0].shape[1], 3), (12, 23, 36), np.uint8)
        for i, name in enumerate(labels):
            cv2.putText(header, name, (192*i+8, 25), cv2.FONT_HERSHEY_SIMPLEX, .6,
                        (162, 228, 216), 1, cv2.LINE_AA)
        require(cv2.imwrite(str(out/"preview.jpg"), np.vstack([header]+tiles)[:, :, ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, 97]), "Preview write failed")
    require(all(p.grad is None for p in person.parameters()), "Unexpected accumulated gradient")
    report = dict(stage=stage, scope="isolated foreground, no scene depth test", issues=issues,
        engineering_ok=not issues, visual_acceptance=None, camera="CAM_FRONT", renderer="CUDA S1 24 channels",
        gpu=torch.cuda.get_device_name(), elapsed_s=time.monotonic()-starts, optimizer_updates=0,
        backward_count=sum("backward" in r for r in rows), rendered=sum(r["rendered"] for r in rows),
        heldout_backwards=0, scene_checkpoints_loaded=0, old_image_model=baseline.MODEL,
        old_crop="centered separately on physical camera projection", preview_columns=labels,
        preview_sha256=sha(out/"preview.jpg") if tiles else None, rig_sha256=sha(fit),
        actor_sha256=sha(actor.__file__), probe_sha256=sha(__file__), rows=rows)
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k:v for k,v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    run(opt.fit.resolve(strict=True), opt.stage, opt.out)
