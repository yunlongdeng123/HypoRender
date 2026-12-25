"""Frozen pseudo-target generations for scene-065. No teacher imports or GPU initialization."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image

FIRST = 35000
PERIOD = 3000
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT')
FIELDS = ('static', 'visible', 'reliable', 'edit', 'vehicle', 'accepted')
SCHEMA = 'scene065.static_rgb.v1'
ALLOWED = ('static._features_dc', 'static._features_rest')


class Invalid(ValueError):
    """The requested generation or sample must not enter training."""


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def due(step):
    """step counts completed student optimizer updates, before the next update."""
    check(type(step) is int and step >= 0, 'invalid step')
    return step >= FIRST and (step-FIRST) % PERIOD == 0


def _binding(obj, name, dry):
    key = name+'_sha256'
    h = obj.get(key)
    check(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h), key)
    path = obj.get(name+'_file')
    if not dry or path:
        check(isinstance(path, str) and Path(path).is_absolute(), name+'_file required')
        check(sha(path) == h, name+' content mismatch')
    return h


def _np_masks(content, shape):
    with np.load(io.BytesIO(content), allow_pickle=False) as z:
        check(len(z.files) == len(FIELDS) and set(z.files) == set(FIELDS), 'mask fields')
        masks = {}
        for key in FIELDS:
            a = z[key]
            check(a.shape == shape and a.dtype.kind in 'bui' and np.all((a == 0) | (a == 1)), key)
            masks[key] = a.astype(bool)
    return masks


def _eligible(m):
    return (m['static'] & m['visible'] & m['reliable'] & m['accepted']
            & ~m['vehicle'] & ~m['edit'])


def _decode(image, partition):
    with Image.open(io.BytesIO(image)) as im:
        check(im.format == 'PNG' and im.mode == 'RGB' and getattr(im, 'n_frames', 1) == 1, 'RGB PNG only')
        rgb = np.array(im)
    masks = _np_masks(partition, rgb.shape[:2])
    check(not masks['edit'].any(), 'edited sample')
    count = int(_eligible(masks).sum())
    check(count > 0, 'no eligible static pixels')
    return rgb, masks, count


def _write(path, data):
    with path.open('xb') as dst:
        dst.write(data)
        dst.flush()
        os.fsync(dst.fileno())


def _fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _plan(spec, dry, stage=None):
    """Validate source provenance and read exactly the bytes to be committed."""
    step = spec['step']
    check(due(step) or (dry and step < FIRST), 'off schedule')
    check(spec.get('origin') == 'real' or (dry and spec.get('origin') == 'synthetic_test'), 'origin')
    check(spec.get('edited') == [], 'edited world')
    check(type(spec.get('seed')) is int and 0 <= spec['seed'] < 2**63, 'seed')
    check(isinstance(spec.get('samples'), list) and spec['samples'], 'empty target list')
    # Reject missing views before hashing large model checkpoints.
    if not dry:
        check(set(s['camera'] for s in spec['samples']) == set(CAMERAS),
              'single-view outputs are preview only')
        student = Path(spec.get('student_file', ''))
        receipt = Path(str(student)+'.json')
        check(student.is_absolute() and student.is_file() and receipt.is_file(),
              'native student checkpoint and metadata required')
        meta = json.loads(receipt.read_bytes())
        check(meta.get('status') == 'COMPLETE_STATE_SAVED' and meta.get('step') == step and
              meta.get('bytes') == student.stat().st_size and meta.get('sha256') == spec.get('student_sha256'),
              'wrong student step or metadata')
    groups = defaultdict(set)
    observations = []
    base = dict(schema=SCHEMA, step=step, dry_run=dry, origin=spec['origin'],
                seed=spec['seed'], edited=[], samples=observations)
    if not dry:
        base['student_metadata_sha256'] = sha(receipt)
    for field in ('student', 'teacher', 'world'):
        base[field+'_sha256'] = _binding(spec, field, dry)
    for n, s in enumerate(spec['samples']):
        raw, index, camera = s['raw'], s['index'], s['camera']
        check(type(raw) is int and type(index) is int and index >= 0, 'invalid anchor')
        check(s.get('edited', []) == [], 'edited sample requested')
        check(camera in CAMERAS and camera not in groups[raw, index], 'camera missing or duplicated')
        groups[raw, index].add(camera)
        inputs = s['input_raws']
        check(isinstance(inputs, list) and raw in inputs and all(
            type(t) is int and 0 <= t < 199 and t % 5 != 4 for t in inputs), 'holdout or wrong source raw')
        check(len(inputs) == len(set(inputs)), 'duplicate raw')
        pose = _binding(s, 'pose', dry)
        ref = _binding(s, 'reference', dry)
        paths = [Path(s[k]) for k in ('target', 'masks')]
        check(all(x.is_absolute() and x.is_file() for x in paths), 'absolute sample paths')
        image, masks = (x.read_bytes() for x in paths)
        rgb, _, count = _decode(image, masks)
        entry = dict(raw=raw, index=index, camera=camera, input_raws=sorted(inputs),
                     pose_sha256=pose, reference_sha256=ref, target_sha256=fingerprint(image),
                     masks_sha256=fingerprint(masks), height=rgb.shape[0], width=rgb.shape[1], count=count)
        if stage is not None:
            _write(stage/f'{n:06}.png', image)
            _write(stage/f'{n:06}.npz', masks)
        observations.append(entry)
    if not dry:
        check(all(g == set(CAMERAS) for g in groups.values()), 'three simultaneous cameras required')
    return base


def review_request(spec):
    """For an independent reviewer. No positive verdict is supplied by this function."""
    base = _plan(spec, False)
    return dict(batch_sha256=fingerprint(encode(base)), approved=False, cameras=list(CAMERAS),
                correspondence=False, occlusion=False, edit_integrity=False, temporal=False)


def _audit(base, spec):
    key = fingerprint(encode(base))
    if not base['dry_run']:
        p = Path(spec.get('review_file', ''))
        check(p.is_absolute() and p.is_file(), 'missing separate multi-view review')
        content = p.read_bytes()
        r = json.loads(content)
        check(r.get('batch_sha256') == key and r.get('cameras') == list(CAMERAS), 'review mismatch')
        check(all(r.get(k) is True for k in ('approved', 'correspondence', 'occlusion',
                                            'edit_integrity', 'temporal')), 'failed review')
        base['review_sha256'] = fingerprint(content)
        base['review'] = r
    base['batch_sha256'] = key
    return base


def _local(root, dry):
    check(type(dry) is bool, 'dry_run must be bool')
    root = Path(root).resolve()
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    fs = subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T',str(ancestor)], text=True).strip()
    check(fs in ('ext4','xfs','btrfs','overlay'), 'local SSD required, received '+fs)
    path = root/('preview' if dry else 'training')
    check(not path.is_symlink(), 'generation root symlink')
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _lock(path, exclusive):
    with (path/'.lock').open('a+b') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def _receipt(manifest):
    return {**{k:manifest[k] for k in ('schema','dry_run','step','student_sha256',
                                       'teacher_sha256','world_sha256','batch_sha256')},
            'manifest_sha256':fingerprint(encode(manifest))}


def _generation(path, receipt):
    h = receipt['manifest_sha256']
    check(isinstance(h, str) and re.fullmatch('[a-f0-9]{64}', h), 'bad manifest key')
    return path/h


def _current(path):
    p = path/'latest.json'
    return json.loads(p.read_bytes()) if p.is_file() else None


def _checked(path, receipt, step, dry, verify_all):
    check(_current(path) == receipt and isinstance(receipt, dict), 'stale or missing receipt')
    check(type(step) is int and receipt['step'] <= step < receipt['step']+PERIOD and
          not (receipt['step'] < FIRST <= step), 'refresh required')
    directory = _generation(path, receipt)
    payload = (directory/'manifest.json').read_bytes()
    check(fingerprint(payload) == receipt['manifest_sha256'], 'corrupt manifest')
    m = json.loads(payload)
    check(m['schema'] == SCHEMA and m['dry_run'] is dry and _receipt(m) == receipt, 'wrong generation')
    if not dry:
        check(due(m['step']) and m['origin'] == 'real' and m['review']['approved'] is True, 'not trainable')
    if verify_all:
        for i,row in enumerate(m['samples']):
            for suffix, name in (('png','target'),('npz','masks')):
                check(sha(directory/f'{i:06}.{suffix}') == row[name+'_sha256'], 'changed cached '+name)
    return m


def publish(root, spec, dry_run=False):
    """Publish an entire generation under an atomic pointer. Keep older bytes for audit."""
    path = _local(root, dry_run)
    with _lock(path, True), tempfile.TemporaryDirectory(prefix='.staging-', dir=path) as tmp:
        stage = Path(tmp)
        manifest = _audit(_plan(spec, dry_run, stage), spec)
        prev = _current(path)
        if prev is not None:
            first = manifest['step']
            if first == prev['step']:
                check(manifest['batch_sha256'] == prev['batch_sha256'], 'conflicting data for current step')
                old = _checked(path, prev, first, dry_run, True)
                check(old.get('review_sha256') == manifest.get('review_sha256'), 'changed review')
                return prev
            check(first == prev['step']+PERIOD or (dry_run and prev['step'] < FIRST and first == FIRST),
                  'wrong refresh boundary')
            check(prev['student_sha256'] != manifest['student_sha256'], 'student unchanged')
            check(prev['teacher_sha256'] == manifest['teacher_sha256'], 'teacher changed: use fresh root')
            check(prev['world_sha256'] == manifest['world_sha256'], 'world changed: use fresh root')
        elif not dry_run:
            check(manifest['step'] == FIRST, 'production starts at 35K')
        manifest['previous_manifest_sha256'] = prev['manifest_sha256'] if prev else None
        receipt = _receipt(manifest)
        _write(stage/'manifest.json', encode(manifest))
        _fsync_dir(stage)
        dest = _generation(path, receipt)
        if dest.exists():  # retry after interruption between generation and pointer commits
            check(all(sha(f) == sha(dest/f.name) for f in stage.iterdir()), 'damaged orphan')
        else:
            os.replace(stage, dest)
            _fsync_dir(path)
        fd, name = tempfile.mkstemp(prefix='.latest-', dir=path)
        with os.fdopen(fd, 'wb') as f:
            f.write(encode(receipt))
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path/'latest.json')
        _fsync_dir(path)
        return receipt


def restore(root, receipt, step, *, dry_run=False):
    """Call at checkpoint restore. The receipt, not a guessed latest pointer, belongs in the checkpoint."""
    path = _local(root, dry_run)
    with _lock(path, False):
        return _checked(path, receipt, step, dry_run, True)


def load_sample(root, receipt, step, ordinal, *, dry_run=False, device='cpu'):
    import torch
    path = _local(root, dry_run)
    with _lock(path, False):
        m = _checked(path, receipt, step, dry_run, False)
        check(type(ordinal) is int and 0 <= ordinal < len(m['samples']), 'ordinal')
        row = m['samples'][ordinal]
        directory = _generation(path, receipt)
        rgb, mask = ((directory/f'{ordinal:06}.{suffix}').read_bytes() for suffix in ('png','npz'))
        check(fingerprint(rgb) == row['target_sha256'] and fingerprint(mask) == row['masks_sha256'],
              'cached target mismatch')
        image, masks, n = _decode(rgb, mask)
        check(n == row['count'], 'pixel count')
    target = torch.as_tensor(image, device=device, dtype=torch.float32).permute(2,0,1).div(255)
    return target, {k:torch.as_tensor(v, device=device) for k,v in masks.items()}


def gradient(pred, target, masks, appearance):
    """Pure differentiable diagnostic. Does not call backward or mutate any .grad."""
    import torch
    check(isinstance(appearance, dict) and appearance and set(appearance).issubset(ALLOWED),
          'explicit static SH parameters required')
    params = tuple(appearance.values())
    check(len({id(p) for p in params}) == len(params), 'parameter alias')
    check(all(p.is_leaf and p.requires_grad and p.is_floating_point() and p.device == pred.device
              for p in params), 'invalid static parameter')
    check(pred.ndim == 3 and pred.shape[0] == 3 and target.shape == pred.shape and
          pred.is_floating_point() and target.is_floating_point() and pred.device == target.device,
          'matching CHW RGB tensors')
    for x in (pred.detach(), target.detach()):
        check(torch.isfinite(x).all().item() and x.min().item() >= 0 and x.max().item() <= 1,
              'RGB must be finite in [0,1]')
    check(set(masks) == set(FIELDS), 'partition keys')
    for name, m in masks.items():
        check(m.shape == pred.shape[1:] and m.device == pred.device and
              ((m == 0) | (m == 1)).all().item(), 'bad partition '+name)
    valid = _eligible({k:v.bool().detach() for k,v in masks.items()})
    count = int(valid.sum())
    check(count > 0, 'no eligible static pixels')
    loss = (pred.float()-target.detach().float()).abs()[:, valid].mean()
    grads = torch.autograd.grad(loss, params, retain_graph=True, create_graph=False, allow_unused=False)
    check(all(torch.isfinite(g).all().item() for g in grads), 'invalid color gradients')
    return loss.detach(), dict(zip(appearance, (g.detach() for g in grads))), count


def consume(root, receipt, step, ordinal, pred, static, *, raw, camera, index, pose_sha256):
    """Training-facing API. Preview receipts and wrong target cameras are refused."""
    check(receipt.get('dry_run') is False, 'dry run cannot update a model')
    path = _local(root, False)
    with _lock(path, False):
        m = _checked(path, receipt, step, False, False)
        check(type(ordinal) is int and 0 <= ordinal < len(m['samples']), 'ordinal')
        row = m['samples'][ordinal]
        check((raw, camera, index, pose_sha256) == tuple(row[k] for k in
            ('raw','camera','index','pose_sha256')), 'render identity')
        target, masks = load_sample(root, receipt, step, ordinal, device=pred.device)
        params = {'static._features_dc':static._features_dc,
                  'static._features_rest':static._features_rest}
        return gradient(pred, target, masks, params)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    for action in ('publish','restore','review-request'):
        cmd = sub.add_parser(action)
        if action != 'review-request':
            cmd.add_argument('--root', type=Path, required=True)
            cmd.add_argument('--dry-run', action='store_true')
        if action != 'restore':
            cmd.add_argument('--spec', type=Path, required=True)
        else:
            cmd.add_argument('--receipt', type=Path, required=True)
            cmd.add_argument('--step', type=int, required=True)
    a = cli.parse_args()
    if a.action == 'publish':
        result = publish(a.root, json.loads(a.spec.read_bytes()), a.dry_run)
    elif a.action == 'restore':
        result = restore(a.root, json.loads(a.receipt.read_bytes()), a.step, dry_run=a.dry_run)
    else:
        result = review_request(json.loads(a.spec.read_bytes()))
    print(encode(result).decode(), end='')


if __name__ == '__main__':
    main()

