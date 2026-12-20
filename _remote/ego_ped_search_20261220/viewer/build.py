"""Generate an offline ego-pedestrian comparison. Only reference explicitly supplied media."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

HERE = Path(__file__).resolve().parent
MODES = ('log', 'coast', 'brake')


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def box(x):
    return isinstance(x, list) and len(x) == 5 and all(map(finite, x)) and min(x[-2:]) > 0


def media_src(name, media, out):
    if not name or media is None:
        return None
    rel = PurePosixPath(name.replace('\\', '/'))
    require(not rel.is_absolute() and '..' not in rel.parts and ':' not in name, 'Invalid image path')
    require(rel.suffix.lower() in ('.jpeg', '.jpg', '.png', '.webp'), 'Unsupported image format')
    target = (media / rel).resolve()
    require(media in target.parents and target.is_file(), 'Missing or external image ' + name)
    try:
        return quote(Path(os.path.relpath(target, out)).as_posix(), safe='/-._~')
    except ValueError:
        return target.as_uri()


def prepare(source, media, out):
    raw = source.read_bytes()
    d = json.loads(raw.decode('utf-8-sig'))
    require(all(finite(d[k]) and d[k] >= 0 for k in ('hit_s', 'speed', 'brake', 'delay')), 'Check dynamics')
    frames = d['frames']
    require(len(frames) > 1 and frames[0]['raw'] == d['raw0'] and abs(frames[0]['t']) < 1e-5, 'Incorrect start')
    require(any(f['raw'] == d['hit_raw'] for f in frames), 'Missing display frame for first overlap')
    for i, f in enumerate(frames):
        require(isinstance(f['raw'], int) and finite(f['t']), 'Invalid clock')
        if i:
            prev = frames[i-1]
            require(prev['raw'] < f['raw'] and prev['t'] < f['t'], 'Non-monotone raw or time')
        require(all(box(f[key]) for key in (*MODES, 'ped')) and all(map(box, f['others']))
                and all(map(box, f.get('peers', []))), 'Invalid BEV box')
        b = f.get('bbox')
        require(b is None or (len(b) == 4 and all(map(finite, b)) and b[2] > b[0] and b[3] > b[1]), 'Invalid FRONT box')
        f['image'] = media_src(f.get('image'), media, out)
    for row in [d, *frames]:
        require(all(finite(row['gaps'][s]) for s in MODES), 'Missing gap')
    require(all(isinstance(x, str) for x in d.get('notes', [])), 'Notes must be strings')
    for s in d.get('sources', []):
        u = urlsplit(s['url'])
        require(u.scheme in ('https', 'http') and u.netloc and isinstance(s['label'], str), 'Invalid reference')
    d['input_sha256'] = hashlib.sha256(raw).hexdigest()
    d['available'] = sum(bool(f['image']) for f in frames)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--media', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    opts = ap.parse_args()
    out = opts.out.resolve()
    media = opts.media.resolve() if opts.media else None
    d = prepare(opts.data, media, out)
    payload = json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    page = (HERE / 'case.html').read_text(encoding='utf8')
    for tag, body in [('STYLE', (HERE / 'style.css').read_text(encoding='utf8')),
                      ('SCRIPT', (HERE / 'viewer.js').read_text(encoding='utf8')), ('DATA', payload)]:
        token = '/*' + tag + '*/'
        require(page.count(token) == 1, 'Bad template ' + tag)
        page = page.replace(token, body)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / 'index.html'
    require(opts.data.resolve() != dst.resolve() and (HERE / 'case.html') != dst.resolve(), 'Would overwrite input')
    dst.write_bytes(page.encode('utf8'))
    print(json.dumps(dict(output=str(dst), frames=len(d['frames']), images=d['available'],
                          hit_raw=d['hit_raw'], bytes=dst.stat().st_size, source=d['input_sha256'])))


if __name__ == '__main__':
    main()
