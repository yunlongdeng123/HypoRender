"""CPU-only delivery after the four immutable result manifests have been archived."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
os.environ['CUDA_VISIBLE_DEVICES']=''
HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'output'


def main():
    started=time.monotonic()
    pending={s for s in ('base','high','dense','low')}
    while pending:
        if json.loads((OUTPUT/'running.json').read_text())['phase']=='failed':
            raise RuntimeError('Check training failure before generating a comparison')
        for arm in sorted(pending):
            receipt=OUTPUT/arm/'archive.json'
            if not receipt.is_file():
                continue
            assert json.loads(receipt.read_text())['verified']
            pending.remove(arm)
            print('verified archive',arm,flush=True)
        if pending:
            if time.monotonic()-started>14*3600:
                raise TimeoutError(sorted(pending))
            time.sleep(12)
    subprocess.run([sys.executable,'-B','audit.py'],cwd=HERE,check=True)
    subprocess.run([sys.executable,'-B','hires_review.py','--root','hires',
                    '--export','hires/review','--results','hires/review/hires_results.json',
                    '--out','hires/review/hires.html'],cwd=HERE.parent,check=True)


if __name__=='__main__':
    main()
