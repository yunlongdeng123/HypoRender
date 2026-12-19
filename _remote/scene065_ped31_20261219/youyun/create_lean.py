"""Server only. Build a separate S1 runtime without loading models or training.

Run with the migrated drivingeditor Python and -B. First run paths.py --restore
on the original job. Then run this script with --create, or --verify to audit
an existing copy. Run cpu_check.py again from the new job before any GPU work.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

SOURCE = Path('/root/autodl-tmp/_wsjob/scene065_ped31_20261219')
DEST = SOURCE.with_name(SOURCE.name + '_lean')
BINDING = '35ef995716f27bfa6cfb5654de50e9b10e5118c3099df7b6430fecfaf1957297'
TIMELINE = '8bb9b7a114421ff8093a97343d0270d8e059d263645078157581b348b4774a3a'
COMPARE = 'f38b3ce835361a727b549d513dd30a9dd0642f8bddc897304a0c9baeb9d7ed4e'
LOADER = 'runtime/engine/scene/waymo_loader2.py'
CONFIG = 'runtime/config_C.json'
CLOCK = 'runtime/inputs/explicit_timeline.json'
SHARED = ('calib', 'dynamic_image', 'dynamic_masks', 'image', 'mask',
          'pose', 'sky', 'timestamp', 'velodyne')


# Preserve loadCam's precision, interpolation and order. CameraInfo still
# records the native dimensions for intrinsics, rays and LiDAR projection.
RESIZE = '''
def _lean_resize(args, image, dynamic, sky, labels):
    import cv2
    if (args.resolution != -1 or list(args.resolution_scales) != [4]
            or args.is_fisheye or not args.including_dynamic):
        raise ValueError('Expected rectified S1 front, one 4x downsampling scale')
    if (image.shape != (1280, 1920, 3) or dynamic.shape != image.shape
            or sky.shape != image.shape[:2] or labels.shape != sky.shape
            or image.dtype != np.float64 or dynamic.dtype != np.float64
            or sky.dtype != np.float32 or labels.dtype != np.float32):
        raise ValueError('Unexpected image or mask format before S1 resize')
    size = (480, 320)
    return (cv2.resize(image, size), cv2.resize(dynamic, size),
            cv2.resize(sky, size),
            cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST))

'''
CALL = '''            images[j], dynamic_images[j], sky_masks[j], masks_data[j] = _lean_resize(
                args, images[j], dynamic_images[j], sky_masks[j], masks_data[j])
'''


def patch_loader(source):
    definition = 'def readWaymoInfo_add(args):'
    append = '            cam_infos.append(CameraInfo(uid=camera_uid,'
    if source.count(definition) != 1 or source.count(append) != 1:
        raise ValueError('Unexpected Waymo CameraInfo construction')
    result = source.replace(definition, RESIZE + definition).replace(append, CALL + append)
    ast.parse(result)
    return result.encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec_module(root):
    spec = importlib.util.spec_from_file_location('job_spec', root/'core/spec.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.ROOT != root or module.RUNTIME != root/'runtime':
        raise ValueError('Wrong runtime location')
    return module


def source_index():
    index = json.loads((SOURCE/'runtime/manifest.json').read_bytes())['files']
    if hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest() != BINDING:
        raise ValueError('Wrong source manifest')
    if sha(SOURCE/'core/spec.py') != index['core/spec.py']:
        raise ValueError('Source verifier changed')
    src = spec_module(SOURCE)
    if src.verify() != BINDING or sha(SOURCE/CLOCK) != TIMELINE or sha(src.BASE/'ops/run_front3.py') != COMPARE:
        raise ValueError('Source, timeline or checkpoint comparator changed')
    return index


def private_config():
    data = json.loads((SOURCE/CONFIG).read_bytes())
    for name, rel in [('source_path', 'inputs'), ('editable_root', 'evidence'),
                      ('editable_contract', 'protocol.json'), ('model_path', 'unset')]:
        if Path(data[name]) != SOURCE/'runtime'/rel:
            raise ValueError('Unexpected S1 path: ' + name)
        data[name] = str(DEST/'runtime'/rel)
    if not (Path(data['editable_observations'])/'observations/000.json').is_file():
        raise FileNotFoundError('Check migrated vehicle evidence with youyun/paths.py --restore')
    if data['resolution'] != -1 or data['resolution_scales'] != [4] or not data['long_focus']:
        raise ValueError('Expected original S1 camera setup')
    return json.dumps(data, indent=2).encode()


def links(index):
    paths = ['runtime/inputs/' + name for name in SHARED] + ['runtime/cache']
    paths.extend(f for f in index if f.endswith(('.npz', '.ply')))
    return {f: (SOURCE/f).resolve(strict=True) for f in paths}


def audit(root, index, replacements, shared):
    if root.resolve(strict=True) != root:
        raise ValueError('Runtime must be a real directory')
    expected = dict(index)
    for rel, data in replacements.items():
        expected[rel] = hashlib.sha256(data).hexdigest()
    record = json.loads((root/'runtime/manifest.json').read_bytes())
    if record['files'] != expected or sha(root/CLOCK) != TIMELINE:
        raise ValueError('Unexpected changes to the S1 runtime')
    for rel, target in shared.items():
        if not (root/rel).is_symlink() or (root/rel).resolve(strict=True) != target:
            raise ValueError('Changed shared input: ' + rel)
    for rel in ('runs', 'checks', 'runtime', 'runtime/tmp', 'runtime/coordination', 'runtime/evidence'):
        folder = root/rel
        if not folder.is_dir() or folder.resolve() != folder:
            raise ValueError('Expected private output folder: ' + rel)
    if sha(root/'core/spec.py') != index['core/spec.py']:
        raise ValueError('Wrong verifier')
    key = spec_module(root).verify()
    if key == BINDING:
        raise ValueError('Source binding cannot apply to the new loader')
    return dict(runtime=str(DEST), binding=key, source_binding=BINDING, files=len(expected),
                shared_inputs=len(shared), changed=sorted(replacements), timeline=TIMELINE,
                comparator=COMPARE, loader_sha256=expected[LOADER], cpu_check_required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--create', action='store_true')
    action.add_argument('--verify', action='store_true')
    opt = parser.parse_args()
    if sys.platform != 'linux' or sys.flags.optimize or SOURCE.resolve(strict=True) != SOURCE:
        raise RuntimeError('Run on the migrated Linux server with assertions enabled')
    sys.dont_write_bytecode = True
    if opt.create and os.path.lexists(DEST):
        raise FileExistsError('Preserving existing runtime. Use --verify.')
    index = source_index()
    replacements = {LOADER: patch_loader((SOURCE/LOADER).read_text()), CONFIG: private_config()}
    shared = links(index)
    if opt.create:
        stage = Path(tempfile.mkdtemp(dir=SOURCE.parent, prefix='.' + DEST.name + '_'))
        # Allowlist only sealed files. Never copy runs, locks, old CPU receipts
        # or mutable source job output directories. Inputs are read-only by use.
        for rel in sorted(set(index) | set(shared) | {CLOCK}):
            path = stage/rel
            path.parent.mkdir(exist_ok=True, parents=True)
            if rel in shared:
                path.symlink_to(shared[rel], target_is_directory=shared[rel].is_dir())
            elif rel in replacements:
                path.write_bytes(replacements[rel])
            else:
                shutil.copyfile(SOURCE/rel, path)
        for name in ('runs', 'checks', 'runtime/tmp', 'runtime/coordination'):
            (stage/name).mkdir()
        spec_module(stage).seal()
        audit(stage, index, replacements, shared)
        stage.rename(DEST)
    print(json.dumps(audit(DEST, index, replacements, shared), indent=2))


if __name__ == '__main__':
    main()
