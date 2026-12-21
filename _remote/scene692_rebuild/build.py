"""Build the CPU review page. Omit --media for a portable records-only page."""
import argparse
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent


def read(name):
    return json.loads((B / (name + '.json')).read_text(encoding='utf8'))


def checked(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(path)
    return path.resolve().as_uri()


def build(out, media):
    init, cpu, pose = (read(k) for k in ('init_all', 'cpu', 'pose/verified'))
    rows = sorted(init['samples'], key=lambda x: x['n'])
    assert [r['n'] for r in rows] == list(range(198)) and cpu['verified']
    flags = [2] * len(rows)
    for n in cpu['invalid']:
        flags[n] = 3
    for r in pose['projection_samples']:
        n = r['raw']
        assert flags[n] == 2 and n % 5 != 4
        flags[n] = ('FRONT', 'FRONT_LEFT').index(r['camera'])
    assert [flags.count(i) for i in range(4)] == [70, 65, 42, 21]
    data = dict(hits=[r['hits'] for r in rows], flags=flags)
    if media:
        data['photos'] = []
        for folder, receipt in [('upper', 'upper_projection'), ('', 'projection')]:
            photos = {}
            for r in read(receipt)['samples']:
                key = f"{r['raw']:03}_{r['camera']}"
                photos[key] = checked(media / folder / (key + '.jpg'), r['sha256'])
            assert len(photos) == 7
            data['photos'].append(photos)
        data['fit'] = [
            checked(media / 'pose_four.jpg', '941a51d60c2a768873fa102198991db0182c959b56048df50ee0b70e956debcd'),
            checked(media / 'pose_clip.jpg', '2995d42083bf74f05e76029a62e631a621cbc02def2e056fa6d0a13f536ad3fa')]
    html = (B / 'viewer.html').read_text(encoding='utf8')
    html = html.replace('EMBED', json.dumps(data, separators=(',', ':')))
    html = html.replace('BASE/', '../../../_remote/scene692_rebuild/')
    html = html.replace('UNI/', '../../../_remote/ego692_e2e_20261220/uniad_check/')
    out.mkdir(exist_ok=True, parents=True)
    (out / 'index.html').write_bytes(html.encode('utf8'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--media', type=Path)
    opt = p.parse_args()
    build(opt.out, opt.media)
