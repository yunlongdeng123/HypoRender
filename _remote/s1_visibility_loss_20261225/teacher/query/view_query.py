"""Read-only spatial sweep for a frozen S1 FullRenderer. Caller holds its phase lock.

Only rendered front RGB enters the teacher. No GT, labels, holdout RGB or
teacher targets are opened. A sweep varies the rig location, never the time.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


CAMERAS = {'front': 'CAM_FRONT', 'front_left': 'CAM_FRONT_LEFT', 'front_right': 'CAM_FRONT_RIGHT'}
WH = (480, 320)
OUTPUT = (1024, 576)
TOP = 50
S = OUTPUT[0] / WH[0]
A = np.array([[S, 0., .5*S-.5], [0., S, (.5-TOP)*S-.5], [0., 0., 1.]])
VIEWS_SHA = '193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(file):
    h = hashlib.sha256()
    with open(file, 'rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()


def _rig(b, raw):
    check(type(raw) is int and 0 <= raw <= 198 and raw % 5 != 4, 'training anchor required')
    check(not b.args.neg_fov and not b.args.delete_actor_ids, 'physical FOV, unedited only')
    pv = b.scene.inner.physical_views
    check(b.args.front3_views_sha256 == VIEWS_SHA, 'unexpected scene065 calibration')
    check(float(b.scale) > 0 and np.isclose(b.scale, pv.scale), 'scale')
    check(list(b.bank.actor_ids) == list(b.args.dynamic_actor_ids), 'actor channel order')
    obs = Path(b.args.editable_observations) / f'observations/{raw:03d}.json'
    anchor = json.loads(obs.read_bytes())
    check(int(anchor['raw']) == raw, 'raw')
    ego = np.asarray(anchor['ego_world'], dtype=np.float64).reshape(4, 4)
    right = -ego[:3, 1] / np.linalg.norm(ego[:3, 1])
    check(right @ np.asarray(pv.rows[raw, 'CAM_FRONT']['T_source_world_from_camera'])[:3, 0]
          > .99, 'ego right direction')
    records = {}
    for name, camera in CAMERAS.items():
        v = pv.rows[raw, camera]
        check(v['train'] and v['camera'] == camera and v['raw'] == raw and
              (v['W'], v['H']) == WH and v['frame_timestamp_us'] == anchor['timestamp_micros'],
              'unexpected view')
        # TrackBank.pose uses the two surrounding trajectory records. Require both
        # to be in the fit split as well, including for the off-axis cameras.
        t = np.clip((v['model_timestamp'] + 1.98)/.02, 0, 198)
        support = sorted({int(np.floor(t)), int(np.ceil(t))})
        check(all(i % 5 != 4 for i in support), 'trajectory touches held raw, use raw077')
        valid_sha = v['input_sha256']['valid']
        check(Path(v['valid']).name == camera + '_valid.png' and
              sha(v['valid']) == valid_sha, 'lens mask')
        with Image.open(v['valid']) as mask:
            valid = np.asarray(mask) > 0
        check(valid.shape == WH[::-1], 'invalid lens mask')
        records[name] = v, valid, support
    return pv, records, right, sha(obs)


def _camera(pv, v, valid, offset):
    import torch
    from front3_data import CAMERAS as order, set_observation
    from scene.cameras import Camera

    # PhysicalViews.camera reads the photo even with supervision=False.
    # Reproduce its projection with a blank placeholder and lens mask only.
    raw, camera = v['raw'], v['camera']
    c2w = np.array(v['T_source_world_from_camera'], dtype='d')
    c2w[:3, 3] += offset
    pose = pv.transform @ c2w
    pose[:3, :3] /= pv.scale
    w2c = np.linalg.inv(pose)
    k = np.array(v['K'], dtype='d')
    uid = raw if camera == order[0] else 199 + raw*2 + order.index(camera)-1
    cam = Camera(colmap_id=uid, uid=uid, R=w2c[:3,:3].T.copy(), T=w2c[:3,3].copy(),
                 cx=float(k[0,2]), cy=float(k[1,2]), fx=float(k[0,0]), fy=float(k[1,1]),
                 image=torch.zeros((3, WH[1], WH[0]), dtype=torch.float32),
                 image_name=f'{raw:03d}_{camera}', image_path=None, data_device='cpu',
                 timestamp=float(v['model_timestamp']), resolution=WH,
                 pts_depth=None, sky_mask=None, objects=None)
    cam.grid = pv.shared_grid
    cam.valid_pixels = torch.from_numpy(valid)[None]
    set_observation(cam, raw, camera)
    check(np.allclose(cam.c2w.detach().cpu().numpy(), pose, atol=2e-5), 'camera pose')
    # Engine samples (u+.5,v+.5). For integer-center reprojection use K' below.
    k[:2, 2] -= .5
    return cam, c2w, k


def _layers(b, cam, ids):
    pred = b.render(cam, aux=False)
    def array(k):
        arr = pred[k].detach().cpu().numpy()
        check(np.isfinite(arr).all() and arr.shape[1:] == WH[::-1], k)
        return arr
    rgb = array('render')
    alpha = array('alpha')[0]
    tags = array('feature')[4:]
    check(rgb.shape[0] == 3 and tags.shape[0] == 1 + len(ids), 'renderer ABI')
    depth = array('depth')[0] / alpha.clip(1.e-6) / float(b.scale)
    check(np.max(np.abs(tags.sum(0)-alpha)) < 1e-4 and np.isfinite(depth).all(),
          'owner mass or depth')
    owner = np.r_[np.int16(0), ids][tags.argmax(0)]
    owner[alpha <= 1.e-6] = -1
    return dict(rgb=np.rint(rgb.transpose(1,2,0).clip(0,1)*255).astype('uint8'),
                depth_m=depth, alpha=alpha, static_alpha=tags[0], actor_alpha=tags[1:],
                dynamic_alpha=tags[1:].sum(0), actor_ids=ids, owner=owner,
                depth_variance_m2=array('depth_variance')[0]/float(b.scale)**2)


def export_query(b, outdir, raw=77, checkpoint_sha256=None):
    """Use a fresh output path. No step, optimizer, model or camera edits."""
    import torch

    check(checkpoint_sha256 is None or re.fullmatch('[0-9a-f]{64}', checkpoint_sha256),
          'checkpoint_sha256')
    pv, records, right, obs_sha = _rig(b, raw)
    ids = np.array(b.bank.actor_ids, dtype=np.int16)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), 'use a fresh query directory')
    (out/'teacher').mkdir()
    for folder in CAMERAS:
        (out/'student'/folder).mkdir(parents=True)
    m = dict(schema='scene065.s1_sweep.v1', raw=raw, step=int(b.step), edited=[],
             checkpoint_sha256=checkpoint_sha256, adapter_sha256=sha(__file__),
             calibration_sha256=VIEWS_SHA, anchor_metadata_sha256=obs_sha,
             source='frozen_student_render_only', teacher_camera='CAM_FRONT',
             sweep='spatial only, fixed raw and per-camera exposure times',
             right_source_world=right.tolist(), model_units_per_m=float(b.scale),
             source_world_to_model=np.asarray(pv.transform).tolist(),
             actor_ids=ids.tolist(), owner='dominant visible contribution, 0 static, -1 empty',
             actor_alpha='visible compositing weights in actor_ids order',
             depth_m='alpha-normalized optical z, mask empty pixels by alpha',
             valid='lens support only', student_wh=list(WH), teacher_wh=list(OUTPUT),
             crop_xywh=[0, TOP, WH[0], WH[1]-TOP], resize='PIL Lanczos',
             intrinsics='integer centers, K = physical K minus 0.5 in cx and cy',
             teacher_from_student=A.tolist(), student_from_teacher=np.linalg.inv(A).tolist(),
             frames=[])
    with torch.no_grad():
        for i, distance in enumerate(np.linspace(0., 2., 16)):
            frame = dict(index=i, right_m=float(distance), views={})
            for name, (v, valid, support) in records.items():
                cam, T, K = _camera(pv, v, valid, right*distance)
                layers = _layers(b, cam, ids)
                p, q, available = b.bank.pose(cam.timestamp)
                file = out/'student'/name/f'{i:03d}.npz'
                timing = {k:v[k] for k in ('timestamp_s','model_timestamp','frame_timestamp_us',
                                           'exposure_offset_ms','shutter_s')}
                np.savez(file, **layers, **timing, raw=raw, right_m=distance, valid=valid,
                         K=K, T_source_world_from_camera=T, actor_available=available.cpu().numpy(),
                         actor_positions_model=p.cpu().numpy(), actor_quat_model_wxyz=q.cpu().numpy())
                frame['views'][name] = dict(file=file.relative_to(out).as_posix(), sha256=sha(file),
                    camera=cam.camera_name, K=K.tolist(), T_source_world_from_camera=T.tolist(),
                    valid_sha256=v['input_sha256']['valid'], trajectory_raws=support, **timing)
                if name == 'front':
                    png = out/'teacher'/f'{i:03d}.png'
                    im = Image.fromarray(layers['rgb'][TOP:])
                    im.resize(OUTPUT, Image.Resampling.LANCZOS).save(png)
                    frame['teacher'] = dict(file=png.relative_to(out).as_posix(),
                                             sha256=sha(png), K=(A@K).tolist())
            m['frames'].append(frame)
    check(int(b.step) == m['step'], 'student changed')
    manifest = out/'manifest.json'
    tmp = manifest.with_suffix('.tmp')
    tmp.write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')
    tmp.replace(manifest)
    return m


def render_query(b, index, camera='front', raw=77):
    """Differentiable counterpart of export_query, returning FullRenderer's native packet.

    The caller must bind the same frozen step, hold its phase lock and enable
    gradients only for the intended parameters. Keep training=False to match
    the evaluation rays used to create the teacher input.
    """
    check(type(index) is int and 0 <= index < 16, 'sweep index')
    names = {v:k for k,v in CAMERAS.items()}
    name = names.get(camera, camera)
    check(name in CAMERAS, 'camera')
    pv, records, right, _ = _rig(b, raw)
    v, valid, _ = records[name]
    cam, _, _ = _camera(pv, v, valid, right*np.linspace(0., 2., 16)[index])
    return b.render(cam, aux=False)

