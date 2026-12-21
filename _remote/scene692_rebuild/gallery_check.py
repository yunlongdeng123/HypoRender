"""Run the same review export path on real packets using the CPU proxy."""
import json
import tempfile
from pathlib import Path

import cv2
import torch

from preflight import B, Bank, proxy
from train import evaluate, write
from launch import manifest


def main():
    torch.manual_seed(692)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    key = manifest()['binding']
    assert json.loads((B / 'cpu.json').read_bytes())['binding'] == key
    model = Bank()
    counts = {}
    with tempfile.TemporaryDirectory(dir=B) as folder:
        base = Path(folder)
        for phase, expected in [('four', 12), ('handoff', 12), ('clip', 51)]:
            rows = evaluate(model, base, phase, device='cpu', renderer=proxy)
            assert len(rows) == expected and len(set(r['comparison'] for r in rows)) == expected
            for row in rows:
                assert cv2.imread(str(base / row['comparison'])).shape == (320, 1440, 3)
            targets = [r for r in rows if r['pixels']]
            assert targets and max(r['restore_max'] for r in targets) <= 1e-5
            counts[phase] = dict(decoded=len(rows), target_views=len(targets),
                                 restored_max=max(r['restore_max'] for r in targets))
            print(phase, counts[phase], flush=True)
    write(B / 'gallery.json', dict(binding=key, method='CPU proxy only, no training', counts=counts))


if __name__ == '__main__':
    main()
