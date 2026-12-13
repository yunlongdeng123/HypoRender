"""Small, CPU-safe helpers for the S1 35K / original-camera ReCam run."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/recam')
UPSTREAM = Path('/root/autodl-tmp/_wsjob/S1_front3_vehicle_box_only_20261210')
BASE = Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
ENV_PYTHON = BASE / 'env/bin/python'
VENDOR = BASE / 'vendor/ReCamDriving'
CHECKPOINT_SHA = '1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
MODEL_SHA = '873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6'
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT')
WINDOWS = ((0, 120), (78, 198))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def object_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def hardware():
    return dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                hostname=subprocess.check_output(['hostname'], text=True).strip(),
                gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,memory.total',
                                             '--format=csv,noheader'], text=True).strip())


def run_checked(args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def ffmpeg_binary():
    from imageio_ffmpeg import get_ffmpeg_exe

    binary = Path(get_ffmpeg_exe()).resolve(strict=True)
    assert binary.is_file() and os.access(binary, os.X_OK), binary
    return binary


def decode_rgb24_video(path, frame_count):
    """Verify dimensions, exact 10 Hz timestamps, and decoded RGB payloads."""
    result = run_checked([ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', path,
                          '-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
                          '-f', 'framehash', '-hash', 'sha256', 'pipe:1'],
                         capture_output=True, text=True, timeout=120).stdout.splitlines()
    assert '#dimensions 0: 832x480' in result and '#tb 0: 1/10' in result, result[:10]
    frames = [line.split(',') for line in result if line and not line.startswith('#')]
    assert len(frames) == frame_count, (path, len(frames), frame_count)
    hashes = []
    for index, fields in enumerate(frames):
        assert len(fields) == 6 and [int(value) for value in fields[:-1]] == [0, index, index, 1, 832*480*3], fields
        digest = fields[-1].strip()
        assert len(digest) == 64
        hashes.append(digest)
    assert len(set(hashes)) == frame_count, path
    return hashes


def register_spec(name, argv, receipt):
    """Only this route owns job_specs; its paths are relative to the experiment root."""
    path = ROOT / 'job_specs.json'
    specs = read(path) if path.exists() else {}
    specs[name] = dict(argv=[str(a) for a in argv], receipt=receipt,
                       ready_files=['recam/runner_ready.json'])
    write(path, specs)


def dependency_identity():
    revision = subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(VENDOR), 'status', '--porcelain'], text=True)
    assert revision.startswith('f4ef01ed') and not dirty, (revision, dirty)
    model, vae = BASE / 'weights/ReCamDriving.ckpt', BASE / 'weights/Wan2.1_VAE.pth'
    assert sha(model) == MODEL_SHA
    ffmpeg = ffmpeg_binary()
    return dict(vendor_commit=revision, model=str(model), model_sha256=MODEL_SHA,
                vae=str(vae), vae_sha256=sha(vae),
                ffmpeg=str(ffmpeg), ffmpeg_sha256=sha(ffmpeg),
                pipeline_sha256=sha(VENDOR / 'src/recamdriving/pipeline.py'),
                camera_sha256=sha(VENDOR / 'src/recamdriving/camera.py'),
                video_preprocessing_sha256=sha(VENDOR / 'src/recamdriving/video.py'))
