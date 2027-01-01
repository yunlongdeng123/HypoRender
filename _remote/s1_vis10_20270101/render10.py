"""Physical-camera V10 export from the independent all-view 10K run.

Use drivingeditor/bin/python -IBu render10.py --check, --gpu or --verify.
CUDA is hidden except during --gpu, when EXPECTED_BOOT and device 0 are required.
"""
import argparse
import hashlib
import inspect
import os
from pathlib import Path
import sys
import tempfile

if not __debug__:
    raise RuntimeError('Assertions required')
SCRIPT = Path(__file__).resolve()
H = SCRIPT.parent
G = H.parent / 's1_geometry_20261231'
N = Path('/root/autodl-tmp/_wsjob') / G.name
X = N / 'vis10'
CK = X / 'fit/10000/complete_010000.pt'
OUT = X / 'V10'
PROOF = X / 'V10.json'
DENSE = X / 'V10_contributions.json'
PROBES = X / 'V10_probes'
RENDER = '4b2b6416590e1ed6308b083e523e025ee4cde2741e77fcc5aba76860322295a8'
PIXEL = '5a6190755ae3839fe57c46e46e73ad8c9175f8984c9d56da086034cfe0a9dbb5'
assert hashlib.sha256((G / 'render_new.py').read_bytes()).hexdigest() == RENDER
sys.path.insert(0, str(G))
import render_new as rn
from render_new import read, sha, hist
import pixel_audit
import outside

assert rn.HERE == G and rn.J == rn.ch.J == hist.WORK == pixel_audit.J == N
assert Path(pixel_audit.__file__) == G / 'pixel_audit.py' and sha(pixel_audit.__file__) == PIXEL
assert Path(outside.__file__) == G / 'outside.py'
assert sha(outside.__file__) == '994f36d67200a9bf48f58151732376712cfde2fea86f07a825fef66df23c9afa'
assert sha(hist.SRC) == '7ca6f6f13c7de892b65c32f84b742f5efea9a6ab40d52a64638c3306aaa54ecf'


def info():
    native = rn.info()
    assert native['code'] == RENDER
    return dict(native, adapter=sha(SCRIPT))


def contributions(tag, meta):
    # Only the output stem changes. pixel_audit.J must still read N/masks.
    assert tag == 'V10' and meta['step'] == 10000 and meta['checkpoint_path'] == str(CK)
    assert PROBES.resolve() == PROBES and DENSE.resolve() == DENSE
    hook = pixel_audit.Contributions('vis10/V10', meta)
    assert hook.path == DENSE and hook.fold == PROBES and pixel_audit.J == N
    return hook


def exporter():
    """Reuse the pinned cold loader and all native no-update checks in a local scope."""
    source = inspect.getsource(rn.run)
    for old, new in [("tag=='F'+str(step//1000)", "tag=='V10' and step==10000"),
                     ('from pixel_audit import Contributions', 'Contributions = contributions')]:
        assert source.count(old) == 1
        source = source.replace(old, new)
    # Keep rn.ch.J and rn.info bound to the original sensor and runtime inputs.
    scope = dict(vars(rn), J=X, info=info, contributions=contributions)
    exec(compile(source, rn.__file__, 'exec'), scope)
    return scope['run']


def audit_checkpoint():
    audit = read(X / 'audit.json')
    assert audit['status'] == 'PASS' and audit['kind'] == 'fit' and audit['root'] == str(X / 'fit')
    assert audit['through'] == '10000' and audit['updates'] == 10000 and audit['views'] == 597
    assert audit['checkpoint_check'] == 'sha256' and audit['stages']['10000']['restore'] == 'exact'
    meta = read(CK.with_suffix('.pt.json'))
    assert CK.resolve() == CK and meta['bytes'] == CK.stat().st_size
    assert meta['status'] == 'COMPLETE_STATE_SAVED' and meta['step'] == 10000 and meta['method'] == 'SH'
    assert meta['sha256'] == audit['stages']['10000']['checkpoint_sha256']
    assert read(CK.parent / 'bound.json')['pins'] == sha(rn.ch.LOCK)
    return meta


def verify(meta, full):
    proof = read(PROOF)
    manifest = OUT / 'manifest.json'
    expected = dict(info(), step=10000, checkpoint=meta['sha256'], checkpoint_path=str(CK))
    assert all(proof[k] == v for k, v in expected.items())
    assert proof['status'] == 'PASS' and proof['tag'] == 'V10' and not proof['smoke']
    assert proof['updates'] == 0 and proof['views'] == 597 and len(proof['actors']) == 16
    assert proof['manifest'] == sha(manifest) and proof['dense'] == sha(DENSE)
    # render_all verifies the decoded 597 images before publishing the manifest.
    # Repeat that check on CPU for --verify and when reopening an existing export.
    if full:
        assert rn.ch.checkpoint(CK) == meta
        doc = hist.verify(OUT, expected)
    else:
        doc = read(manifest)
        assert all(doc[k] == v for k, v in expected.items())
    assert doc['tag'] == 'V10' and doc['status'] == 'PASS' and doc['optimizer_updates'] == 0
    assert doc['physical'] and not doc['legacy_front'] and not doc['calibrated'] and not doc['corrected']
    assert doc['resolution'] == [960, 640] and doc['views'] == len(doc['files']) == 597
    assert doc['script'] == sha(hist.SRC) and doc['cameras'] == list(hist.CAMS)
    dense = read(DENSE)
    assert dense['views'] == len(dense['rows']) == 597 and dense['updates'] == 0
    assert dense['code'] == PIXEL and dense['checkpoint'] == meta['sha256']
    probes = set()
    for i, camera in hist.ALL:
        key = f'{i:03}_{hist.CAMS.index(camera)}'
        item = dense['rows'][key]
        entry = doc['files'][hist.name((i, camera))]
        assert item['error'] == entry['extra']['closure'] < .001
        if 'probe' in item:
            p = PROBES / (key + '.png')
            assert p.resolve() == p and sha(p) == item['probe']['sha256']
            probes.add(p)
    assert len(probes) == 11 and probes == set(PROBES.glob('*.png'))
    if (X / 'done.json').exists():
        done = read(X / 'done.json')
        assert done['status'] == 'GPU_COMPLETE' and done['step'] == 10000
        assert done['checkpoint'] == meta['sha256'] and done['manifest'] == proof['manifest']
        assert done['adapter'] == sha(SCRIPT) and done['proof'] == sha(PROOF)
        assert done['audit'] == sha(X / 'audit.json')
    print('VERIFIED V10', doc['views'], len(probes), sha(PROOF), flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for action in ('check', 'gpu', 'verify'):
        group.add_argument('--' + action, action='store_true')
    args = parser.parse_args()
    assert sys.flags.isolated and os.environ.get('CUDA_VISIBLE_DEVICES') == ('0' if args.gpu else '')
    assert X.is_dir() and all(p.resolve() == p for p in (X, OUT, PROOF, PROBES, DENSE, OUT / 'manifest.json'))
    hist.WORK = X
    hist.space(2_000_000_000 if args.gpu and not PROOF.exists() else 0)
    run = exporter()
    if args.check:
        with tempfile.TemporaryDirectory(prefix='.check-render-', dir=X) as tmp:
            tr, cap = rn.route(Path(tmp))
            rows, transform = hist.geometry(read(rn.R / 'views.json'), info())
            from native_rgb import get_physical_rgb
            assert list(get_physical_rgb(79, 'CAM_FRONT').shape) == [3, 640, 960]
            assert not tr.torch.cuda.is_initialized() and tr.ROOT == rn.R
            assert len(rows) == 597 and transform.shape == (4, 4)
            print('ROUTE_OK V10', len(rows), cap.n.__file__, sha(SCRIPT), flush=True)
        return
    meta = audit_checkpoint()
    fresh = args.gpu and not PROOF.exists()
    if fresh:
        assert not (X / 'done.json').exists()
        run(CK, 'V10', PROOF)
    verify(meta, full=not fresh)
    hist.space()


if __name__ == '__main__':
    main()
