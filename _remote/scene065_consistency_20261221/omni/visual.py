"""Score matched RGB images on CPU with PSNR, SSIM and LPIPS Alex v0.1."""
import argparse
import hashlib
import io
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path

CACHE = Path('/root/autodl-tmp/_wsjob/scene065_consistency_20261221/omni/metric_cache')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TORCH_HOME'] = str(CACHE)
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import cv2
import lpips
import numpy as np
import torch
from PIL import Image

CAMS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT')
WEIGHTS = {'alexnet-owt-7be5be79.pth': '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02',
           'alex.pth': 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def filesha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def network():
    paths = (CACHE / 'hub/checkpoints/alexnet-owt-7be5be79.pth',
             Path(lpips.__file__).parent / 'weights/v0.1/alex.pth')
    for p in paths:
        require(filesha(p) == WEIGHTS[p.name], 'LPIPS weights ' + p.name)
    model = lpips.LPIPS(net='alex', version='0.1', verbose=False).cpu().eval()
    require(not torch.cuda.is_initialized() and not model.training, 'CPU eval only')
    return model


def decode(buf):
    with Image.open(io.BytesIO(buf)) as im:
        require((im.format, im.size, im.mode, im.n_frames) == ('PNG', (832, 480), 'RGB', 1),
                'expected one 832x480 RGB PNG')
        return np.array(im)


def blur(x):
    return cv2.GaussianBlur(x, (11, 11), 1.5)


def pixel_scores(ref, others):
    x = ref.astype('float64')
    mx = blur(x)
    xx = mx * mx
    vx = blur(x * x) - xx
    c1, c2 = (.01 * 255)**2, (.03 * 255)**2
    for im in others:
        y = im.astype('float64')
        mse = float(np.mean((x - y)**2))
        my = blur(y)
        yy = my * my
        vy = blur(y * y) - yy
        xy = mx * my
        cov = blur(x * y) - xy
        ssim = ((2 * xy + c1) * (2 * cov + c2)) / ((xx + yy + c1) * (vx + vy + c2))
        yield dict(psnr=10 * math.log10(255**2 / mse) if mse else None,
                   ssim=float(ssim[5:-5, 5:-5].mean()))


@torch.inference_mode()
def metrics(model, images):
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    # The native metric broadcasts a single reference over the candidate batch.
    values = model(batch[:1], batch[1:]).flatten().tolist()
    require(len(values) == len(images) - 1 and np.isfinite(values).all(), 'LPIPS values')
    return [dict(row, lpips=value) for row, value in zip(pixel_scores(images[0], images[1:]), values)]


def groups(rows, candidates):
    buckets = {}
    for row in rows:
        split = 's1_holdout' if row['raw'] % 5 == 4 else 's1_fit'
        cam = row['camera']
        for group in ('all', cam, split, split + '_' + cam):
            buckets.setdefault(group, []).append(row['scores'])
    results = {}
    for key, data in buckets.items():
        results[key] = {}
        for route in candidates:
            scores = [d[route] for d in data]
            perfect = sum(x['psnr'] is None for x in scores)
            avg = {m:None if m == 'psnr' and perfect else float(np.mean([x[m] for x in scores]))
                   for m in ('psnr', 'ssim', 'lpips')}
            results[key][route] = dict(n=len(scores), exact=perfect, **avg)
    return results


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')) + '\n')
    os.replace(tmp, path)


def validate(data):
    routes = data['routes']
    require(routes[0] == 'real' and len(routes) >= 2 and len(set(routes)) == len(routes), 'routes')
    seen = set()
    for r in data['rows']:
        key = (r['raw'], r['camera'])
        require(type(key[0]) is int and 0 <= key[0] < 199 and key[1] in CAMS and key not in seen, 'index')
        require(set(r['images']) == set(routes), 'image routes')
        seen.add(key)
    require(seen, 'empty index')
    return routes


def run(out, threads):
    require(out.is_absolute(), 'use an absolute path')
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    src = (out / 'inputs.json').read_bytes()
    data = json.loads(src)
    routes = validate(data)
    dst = out / 'visual.json'
    signature = dict(inputs_sha256=sha(src), script_sha256=filesha(__file__), weights=WEIGHTS,
                     torch=torch.__version__, lpips=version('lpips'), torchvision=version('torchvision'),
                     cv2=cv2.__version__, numpy=np.__version__, pillow=version('Pillow'), threads=threads)
    progress = out / 'visual.partial.json'
    prior = json.loads((dst if dst.exists() else progress).read_bytes()) if dst.exists() or progress.exists() else None
    if prior is not None:
        require(prior['signature'] == signature and sha(pack(prior['rows'])) == prior['scores_sha256'],
                'different input, environment or corrupted resume')
    rows = prior['rows'] if prior else []
    done = len(rows)
    total = len(data['rows'])
    require(done <= total, 'resume count')
    model = None
    for i, spec in enumerate(data['rows']):
        images = []
        for route in routes:
            record = spec['images'][route]
            path = out / record['path']
            buf = path.read_bytes()
            require(sha(buf) == record['sha256'], 'image bytes changed ' + str(path))
            if i >= done:
                images.append(decode(buf))
        key = dict(raw=spec['raw'], camera=spec['camera'])
        if i < done:
            require(all(rows[i][k] == v for k, v in key.items()) and
                    set(rows[i]['scores']) == set(routes[1:]), 'resume row')
            continue
        if model is None:
            model = network()
        rows.append(dict(**key, scores=dict(zip(routes[1:], metrics(model, images)))))
        if len(rows) % 3 == 0 or len(rows) == total:
            save(progress, dict(signature=signature, rows=rows, scores_sha256=sha(pack(rows))))
            if len(rows) % 15 == 0 or len(rows) == total or len(rows) == 3:
                print('scored', len(rows), '/', total, 'resumed', done, 'seconds',
                      round(time.monotonic() - start, 2), flush=True)
    result = dict(signature=signature, routes=routes, count=total, comparisons=total * (len(routes)-1),
                  groups=groups(rows, routes[1:]), rows=rows, scores_sha256=sha(pack(rows)),
                  protocol=dict(reference='real', image='832x480 RGB uint8, no resize, no mask',
                                lpips='Alex v0.1 CPU float32 [-1,1]',
                                psnr='RGB dB peak 255, null for +infinity including means with exact copies',
                                ssim='RGB 11x11 Gaussian sigma 1.5, population covariance, valid windows',
                                split='S1 holdout if raw % 5 == 4. OmniRe fitted all frames.',
                                aggregation='Arithmetic mean of image scores'))
    if dst.exists():
        require(prior == result, 'completed result mismatch')
    else:
        save(dst, result)
    print('visual.json', filesha(dst), 'seconds', round(time.monotonic()-start, 2), flush=True)


def pack(rows):
    return json.dumps(rows, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.threads)
