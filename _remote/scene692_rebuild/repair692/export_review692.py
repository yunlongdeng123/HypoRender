"""Build synchronized display sheets from the sealed 692 results, without using a GPU."""
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
from accept692 import ARMS, HERE, image, packet, read, sha, verify, write

CAMS = (1, 0, 2)
OUT = HERE / 'review692'
STAGES = ('camera', *ARMS)


def export(i, paths, metrics):
    z = packet(i)
    sheet = np.empty((4 * 640, 3 * 960, 3), dtype=np.uint8)
    boxes = {}
    for col, c in enumerate(CAMS):
        mask = z['mask'][c].astype(bool) & z['valid'][c]
        hits = int(mask.sum())
        assert hits == metrics['native'][i * 3 + c].get('hits', 0)
        if hits:
            boxes[c] = cv2.boundingRect(mask.astype(np.uint8))
        for k, stage in enumerate(STAGES):
            rgb = z['rgb'][c] if k == 0 else image(paths[stage][i, c])
            assert rgb.dtype == np.uint8 and rgb.shape == (640, 960, 3)
            if k:
                entry = metrics[stage][i * 3 + c]
                assert (entry['raw'], entry['camera']) == (i, c)
                err = cv2.absdiff(rgb, z['rgb'][c]).mean(axis=2, dtype=np.float32) / 255.
                assert abs(float(err[z['valid'][c]].mean()) - entry['mae']) < 1e-6
            sheet[k*640:(k+1)*640, col*960:(col+1)*960] = rgb[:, :, ::-1]
    ok, arr = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 95,
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    assert ok
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded.shape == sheet.shape
    min_psnr = min(cv2.PSNR(sheet[y:y+640,x:x+960], decoded[y:y+640,x:x+960])
                   for y in range(0, 2560, 640) for x in range(0, 2880, 960))
    assert min_psnr > 30
    dest = OUT / 'frames' / f'raw{i:03d}.jpg'
    tmp = dest.with_suffix('.tmp')
    tmp.write_bytes(arr.tobytes())
    os.replace(tmp, dest)
    digest = sha(dest)
    assert digest == hashlib.sha256(arr.tobytes()).hexdigest()
    return dict(raw=i, file=dest.name, size=arr.size, sha256=digest,
                person_hits_bounds=boxes, preview_min_psnr=round(min_psnr, 3))


def main():
    cv2.setNumThreads(1)
    paths, inputs = verify()
    (OUT / 'frames').mkdir(parents=True, exist_ok=True)
    acceptance = read(HERE / 'acceptance.json')
    inputs['metrics_sha256'] = sha(HERE / 'metrics.json')
    assert all(acceptance[k] == v for k, v in inputs.items())
    inputs['acceptance_sha256'] = sha(HERE / 'acceptance.json')
    inputs['decision_sha256'] = sha(HERE / 'dispatch/state.json')
    metrics = read(HERE / 'metrics.json')
    rows = []
    for i in range(198):
        rows.append(export(i, paths, metrics))
        if i % 10 == 0 or i == 197:
            print(i, sum(r['size'] for r in rows), flush=True)
    assert len(set(r['sha256'] for r in rows)) == 198
    write(OUT / 'frame_index.json', dict(inputs=inputs, steps=40000, cameras=CAMS,
        stages=STAGES, tile=[960,640], sheet=[2880,2560], encoding='JPEG Q95 4:4:4',
        program_sha256=sha(Path(__file__)), verified_rgb=1782, rows=rows))


if __name__ == '__main__':
    main()
