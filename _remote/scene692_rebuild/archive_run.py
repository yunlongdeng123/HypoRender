"""Archive immutable milestones after the corresponding stage has accepted them."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
CLOUD = Path('/cloud/cloud-s3fs/HypoRender-065-20261219/_wsjob/scene692_rebuild')


def digest(file):
    checksum = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--stage', choices=['5k', 'review'], required=True)
    args = parser.parse_args()
    if not args.run.isdecimal():
        raise ValueError('Expected a run identifier')
    fs = subprocess.check_output(['findmnt', '-n', '-o', 'FSTYPE', '-T', '/cloud/cloud-s3fs'],
                                 text=True).strip()
    if fs != 'fuse.s3fs':
        raise RuntimeError('Cloud volume is not mounted')
    run = ROOT / 'runs' / args.run
    formal = load(run / 'formal.json')
    valid = load(run / 'passed.json')
    train = run / formal['run']
    binding = valid['binding']
    assert formal['binding'] == binding and formal['stats']['steps'] == 5000
    if args.stage == '5k':
        paths = [run / 'passed.json', run / 'formal.json', train / 'trace.jsonl',
                 train / 'finished.json', train / 'four.json', *train.glob('four_*.png')]
        for name in ('keep_200', 'keep_2000', 'final'):
            state = train / (name + '.pt')
            metapath = state.with_suffix('.json')
            metadata = load(metapath)
            assert metadata['phase'] == 'formal' and metadata['binding'] == binding
            assert metadata['step'] == {'keep_200': 200, 'keep_2000': 2000, 'final': 5000}[name]
            assert state.stat().st_size == metadata['bytes'] and digest(state) == metadata['sha']
            paths.extend([state, metapath])
        assert len(list(train.glob('four_*.png'))) == 12
    else:
        clip = run / 'clip'
        val = run / 'validation'
        for name, count in [('clip', 51), ('handoff', 12)]:
            assert len(load(clip / (name + '.json'))) == count
            assert len(list(clip.glob(name + '_*.png'))) == count
        assert len(load(val / 'validation.json')) == 117
        paths = [*clip.glob('*.png'), clip / 'clip.json', clip / 'handoff.json', val / 'validation.json']

    receipts = run / 'archive'
    receipts.mkdir(exist_ok=True)
    version = args.stage + '-' + binding[:12]
    base = CLOUD / ('gpu-' + args.run) / version

    def copy(path):
        relative = path.relative_to(run)
        target = base / relative
        signature = digest(path)
        if not target.exists():
            with path.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        assert target.stat().st_size == path.stat().st_size and digest(target) == signature, str(relative)
        return dict(path=relative.as_posix(), bytes=path.stat().st_size, sha256=signature)

    base.mkdir(exist_ok=True, parents=True)
    for relative in sorted({p.parent.relative_to(run) for p in paths}):
        (base / relative).mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(copy, sorted(paths)))
    result = dict(run=args.run, stage=args.stage, destination=str(base), binding=binding, files=files,
                  total_bytes=sum(x['bytes'] for x in files), verified=True)
    output = receipts / (args.stage + '.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    (base / 'archive').mkdir(exist_ok=True)
    copy(output)
    print(args.stage, len(files), result['total_bytes'], digest(output))


if __name__ == '__main__':
    main()
