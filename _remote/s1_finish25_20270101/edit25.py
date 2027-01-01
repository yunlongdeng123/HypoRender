"""Cold F25 edits on the 83 frozen sensor-supported actor views.

Run drivingeditor/bin/python -IBu edit25.py --check or --verify with CUDA hidden.
Use --gpu with CUDA_VISIBLE_DEVICES=0 and EXPECTED_BOOT set as for render_new.py.
"""
import argparse
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError('Assertions required')
SCRIPT = Path(__file__).resolve()
H = SCRIPT.parent
G = H.parent / 's1_geometry_20261231'
N = Path('/root/autodl-tmp/_wsjob') / G.name
D = N / 'finish25'
OUT = D / 'edits'
CK = D / 'formal/complete_025000.pt'
REF = N / 'F25'
SUPPORT = N / 'editgeo/support'
ELIGIBLE = '194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee'
EXPORT = 'b5c790fc7dc1d9a53b064e4e673502e83bbba3e3f815fcfc21f7c611e3eb44cb'
RENDER = '4b2b6416590e1ed6308b083e523e025ee4cde2741e77fcc5aba76860322295a8'
VIEWS = 83
MAX_BYTES = 13_000_000  # Four RGB PNGs and four uncompressed geometry records.
assert hashlib.sha256((G / 'editgeo_export.py').read_bytes()).hexdigest() == EXPORT
sys.path.insert(0, str(G))
import editgeo_export as geo
from editgeo_export import a, np, OPS, sha, read, where, validate

assert geo.HERE == G and geo.OUT == N / 'editgeo' and geo.BASE == a.HERE
assert OPS == ['identity', 'delete', 'left', 'right']


def space(extra=0):
    free = min(shutil.disk_usage(p).free for p in ('/', H, D, OUT if OUT.exists() else D))
    if free <= 10_000_000_000 + extra:
        raise OSError(f'Insufficient free space, available {free}, reserved for edits {extra}')
    return free


def exporter():
    """Specialize only the hardcoded reference, step, view count and byte reserve.

    The pinned exporter retains its native pose, opacity, depth, no-update and
    replay checks. No files or functions in the shared training runtime change.
    """
    scope = dict(vars(geo), space=space)
    for fn, edits in [
        (geo.frame, [("c.job/'F10'/filename", "c.job/'F25'/filename", 1)]),
        (geo.export, [('10000', '25000', 4), ('210', str(VIEWS), 3),
                      ('10_000_000', str(MAX_BYTES), 1)]),
    ]:
        source = inspect.getsource(fn)
        for old, new, count in edits:
            assert source.count(old) == count, (fn.__name__, old)
            source = source.replace(old, new)
        exec(compile(source, str(geo.SRC), 'exec'), scope)
    return scope['export']


def select(c):
    """Validate the full paired-edit contract before filtering by sensor keys."""
    assert sha(SUPPORT / 'manifest.json') == ELIGIBLE
    frozen = read(SUPPORT / 'manifest.json')
    assert frozen['plan'] == a.PIN and frozen['script'] == sha(G / 'editgeo_support.py')
    assert frozen['views'] == len(frozen['rows']) == VIEWS and frozen['actor_views'] == 210
    keys = []
    for r in frozen['rows']:
        k = r['actor'], r['raw'], r['camera']
        assert k in c.keys and r['file'] == '%s_%03d_%s.npz' % k
        assert sha(SUPPORT / r['file']) == r['sha256']
        keys.append(k)
    assert len(set(keys)) == VIEWS
    keep = set(keys)
    requests = [dict(r, keys=[v for v in r['keys']
                              if (r['actor'], v['raw'], v['camera']) in keep])
                for r in c.plan['requests']]
    assert len(requests) == 14 and all(r['keys'] for r in requests)
    assert [(r['actor'], v['raw'], v['camera']) for r in requests for v in r['keys']] == keys
    c.plan = dict(c.plan, requests=requests, actor_views=VIEWS, planned_per_model=4 * VIEWS)
    c.keys = keep


def checkpoint(c):
    done, proof, audit = (read(D / name) for name in ('done.json', 'F25.json', 'audit.json'))
    assert done['status'] == 'GPU_COMPLETE' and done['proof'] == sha(D / 'F25.json')
    assert done['audit'] == sha(D / 'audit.json') and audit['status'] == 'PASS'
    assert audit['views'] == proof['views'] == 597 and proof['status'] == 'PASS'
    assert audit['formal']['restore'] == 'exact' and audit['formal']['updates'] == 4000
    assert proof['tag'] == 'F25' and not proof['smoke'] and proof['updates'] == 0
    assert proof['dense'] == sha(N / 'F25_contributions.json')
    mf = REF / 'manifest.json'
    ref = read(mf)
    assert ref['status'] == 'PASS' and ref['tag'] == 'F25' and ref['optimizer_updates'] == 0
    assert ref['physical'] and not ref['legacy_front'] and not ref['calibrated'] and not ref['corrected']
    assert ref['views'] == len(ref['files']) == ref['training_views'] == 597
    assert ref['resolution'] == [960, 640] and ref['training_split'] == 'all_597'
    assert ref['views_sha'] == c.plan['bindings']['views'] and ref['runtime'] == str(c.rt)
    assert ref['code'] == proof['code'] == RENDER == sha(c.src / 'render_new.py')
    assert ref['pins'] == proof['pins'] == c.pin == read(CK.parent / 'bound.json')['pins']
    assert ref['checkpoint_path'] == proof['checkpoint_path'] == str(CK)
    assert done['manifest'] == proof['manifest'] == sha(mf)
    m = c.ch.checkpoint(CK)
    assert m['method'] == 'SH' and m['status'] == 'COMPLETE_STATE_SAVED' and m['bytes'] == CK.stat().st_size
    assert m['sha256'] == done['checkpoint'] == proof['checkpoint'] == ref['checkpoint']
    assert audit['formal']['checkpoint_sha256'] == m['sha256']
    assert audit['updates'] == m['step'] == done['step'] == proof['step'] == ref['step'] == 25000
    assert set(map(int, proof['actors'])) == set(c.actors)
    for k in sorted({(i, cam) for _, i, cam in c.keys}):
        name = c.rn.hist.name(k)
        item = ref['files'][name]
        assert item['physical'] and not item['legacy_front'] and (item['raw'], item['camera']) == k
        assert all(item[x] == c.rows[k][x] for x in ('model_timestamp', 'timestamp_s'))
        assert item['native_path'] == str(REF / name) and sha(REF / name) == item['native']
    c.ck, c.meta, c.ref, c.refpin = CK, m, ref, done['manifest']
    c.pinset = dict(model='F25', plan=a.PIN, code=sha(SCRIPT), pins=c.pin, checkpoint=m['sha256'],
                    source_manifest=c.refpin, support=ELIGIBLE, exporter=EXPORT, proof=done['proof'],
                    views=VIEWS, grid=[960, 640], sample='[::2,::2]', operations=OPS,
                    geometry=['owner', 'static_mass', 'alpha', 'z_mean_m'],
                    layout='4x320x480 float16 little-endian', step=25000, optimizer_updates=0)


def verify(c):
    rows = []
    for req in c.plan['requests']:
        for key in req['keys']:
            row = validate(c, req, key)
            folder = OUT / where(req, key)
            k = key['raw'], key['camera']
            for op, item in row['ops'].items():
                rgb = c.rn.hist.image(folder / (op + '.png'), item['png'])
                path = folder / (op + '.bin')
                assert path.resolve() == path
                g = np.fromfile(path, dtype='<f2').reshape(4, 320, 480).astype('f')
                assert np.isfinite(g).all() and g[:3].min() >= -.001 and g[:3].max() <= 1.002
                assert (g[0] + g[1] - g[2]).max() <= .002 and (op != 'delete' or not g[0].any())
                np.testing.assert_array_equal(item['camera_box']['K'], c.rows[k]['K'])
                if op == 'identity':
                    name = c.rn.hist.name(k)
                    base = c.rn.hist.image(REF / name, c.ref['files'][name]['native'])
                    delta = geo.cv2.absdiff(base, rgb)
                    assert int(delta.max()) == item['max_error'] and float(delta.mean()) == item['mae']
            rows.append(row)
    manifest = OUT / 'manifest.json'
    assert len(rows) == VIEWS and read(manifest) == dict(**c.pinset, status='PASS', rows=rows)
    for suffix in ('*.bin', '*.png'):
        assert len(list(OUT.glob('a*/*/' + suffix))) == VIEWS * len(OPS)
    print('VERIFIED', c.model, len(rows) * len(OPS), sha(manifest), 'free', space(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for action in ('check', 'gpu', 'verify'):
        group.add_argument('--' + action, action='store_true')
    args = parser.parse_args()
    assert sys.flags.isolated and os.environ.get('CUDA_VISIBLE_DEVICES') == ('0' if args.gpu else '')
    assert OUT.resolve() == OUT and D.is_dir()
    print('SPACE', space(), flush=True)
    run = exporter()
    a.HERE, a.J = G, N
    a.protect()
    c = a.bind('F25', light=args.check)
    assert c.job == N and c.src == G and sha(G / 'render_new.py') == RENDER
    a.inventory(c)
    select(c)
    c.out = c.rgbs = OUT
    if args.check:
        with tempfile.TemporaryDirectory(prefix='.check-edits-', dir=D) as tmp:
            torch = a.setup_route(c, Path(tmp))
            assert not torch.cuda.is_initialized()
        print('ROUTE_OK', c.model, len(c.keys), len(OPS), sha(SCRIPT), flush=True)
        return
    checkpoint(c)
    if args.gpu:
        assert os.environ['EXPECTED_BOOT'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        with c.ch.SLOT.open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                                '--format=csv,noheader']).strip()
            OUT.mkdir(exist_ok=True)
            if not (OUT / 'manifest.json').exists():
                space(VIEWS * MAX_BYTES)
                with tempfile.TemporaryDirectory(prefix='.cold-', dir=OUT) as tmp:
                    run(c, Path(tmp))
    verify(c)


if __name__ == '__main__':
    main()
