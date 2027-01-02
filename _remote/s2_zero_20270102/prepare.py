"""Freeze 25K edit inputs and separate 10K visibility controls. Only the evaluator opens cross-time sensor labels.

Run in hyporender-cpu with python -IBu prepare.py [--verify].
Score native, composited RGB PNGs using --score OUT --case s1.
"""
import argparse
import io
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 's1_finish25_20270101'
sys.path.insert(0, str(PRIOR))
import handoff as h
from handoff import cv2, np

W = Path('/root/autodl-tmp/_wsjob')
ROOT = W / 's1_geometry_20261231'
ED = ROOT / 'finish25/edits'
SIDE = ROOT / 'finish25/handoff'
SUP = ROOT / 'editgeo/support'
IN = W / 's2_zero_20270102/inputs'
PINS = dict(checkpoint='6b1f701af47e638e2f0c164a1cab3d96746489bd7a067575bfcd5bcc393498c0',
            source='c610eeeb9e65c5827a2481bea9da62a046f227f22d7bf86b0637cc2472e3f4fd',
            handoff='d477397e1cf5130a4f429d5e728099a4627cc99d6a8a8fdfb5d093273f544c67',
            sensor='194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee')
BASE, STEP = 'F25', 25000
PAIR = PRIOR / 'pair.json'
PAIR_HASH = '1497e4faf45eecdf33b54e6237a2d78bd5a018d814a3d4407909739ec7130991'
# Coverage probes, selected before generation. v1 deliberately reuses s1 at
# the middle timestamp. Never aggregate this as eleven independent views.
PLAN = [
    ('s1', 'delete', 'a19', 'CAM_FRONT_LEFT', [196]),
    ('s2', 'delete', 'a3', 'CAM_FRONT_RIGHT', [99]),
    ('s3', 'delete', 'a9', 'CAM_FRONT', [141]),
    ('s4', 'delete', 'a17', 'CAM_FRONT_RIGHT', [53]),
    ('v1', 'delete', 'a19', 'CAM_FRONT_LEFT', list(range(194, 199))),
    ('left', 'left', 'a9', 'CAM_FRONT', [141]),
    ('right', 'right', 'a9', 'CAM_FRONT', [141]),
]


def use_visibility_controls():
    global ED, SIDE, IN, PINS, PLAN, BASE, STEP, PAIR, PAIR_HASH
    ED, SIDE = ROOT/'vis10/edits', ROOT/'vis10/handoff'
    IN = W/'s2_zero_20270102/controls'
    PINS = dict(checkpoint='d378795d485e42dc1681f018c914fa9fb081429261bfdd720443f041b22b22e8',
                source='3c17b8cf7c92c60c412de2f7dc2dfaad6f2848e8a993da3bdcf40ddf271470cd',
                handoff='4e693cfc535b60f35eb04d9135efbe3635b6568047af91ac8d139feebe3f7f08',
                sensor=PINS['sensor'])
    BASE, STEP = 'V10', 10000
    PLAN = [('alt3', 'delete', 'a3', 'CAM_FRONT_RIGHT', [99]),
            ('alt17', 'delete', 'a17', 'CAM_FRONT_RIGHT', [53])]
    PAIR = HERE.parent / 's1_vis10_20270101/pair.json'
    PAIR_HASH = 'cae6eb2ff503cce20a59f30cab9b3351b84460da457af1ff3e46ad4d372cf4f0'


def encode(doc):
    return (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + '\n').encode()


def key(r):
    return r['actor'], r['camera'], r['raw']


def frame(row, op, prefix, verify):
    assert int(row['code']) == int(row['actor'][1:]) + 1
    packet = h.load_packet(ED, SIDE, row, op)
    mask = h.image_mask(packet)
    assert mask.dtype == np.bool_ and mask.shape == (640, 960) and mask.any()
    assert np.array_equal(packet['protect'], ~packet['repair'])
    assert not (packet['repair'] & packet['foreground']).any()
    assert not (packet['repair'] & ~packet['exposed']).any()
    assert not (packet['repair'] & (packet['geometry'][0] >= h.POLICY['dynamic_min'])).any()
    if op != 'delete':
        assert packet['geometry'][0].max() > .5
    rgb = h.checked(ED / h.relative(row) / (op + '.png'), row['ops'][op]['png'])
    ok, png = cv2.imencode('.png', mask.astype('u1') * 255)
    assert ok
    h.publish(IN / (prefix + '.png'), rgb, verify)
    h.publish(IN / (prefix + '_mask.png'), png.tobytes(), verify)
    y, x = np.nonzero(mask)
    return dict(raw=row['raw'], rgb=prefix + '.png', mask=prefix + '_mask.png',
                rgb_sha256=h.digest(rgb), mask_sha256=h.digest(png.tobytes()),
                pixels=int(mask.sum()), xyxy=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)])


def prepare(verify):
    doc = json.loads(h.checked(ED / 'manifest.json', PINS['source']))
    side = json.loads(h.checked(SIDE / 'manifest.json', PINS['handoff']))
    assert doc['status'] == 'PASS' and doc['optimizer_updates'] == 0
    assert doc['model'] == side['model'] == BASE and doc['step'] == side['step'] == STEP
    assert doc['checkpoint'] == side['checkpoint'] == PINS['checkpoint']
    assert side['source_manifest'] == PINS['source'] and side['policy'] == h.POLICY
    assert side['script'] == h.digest(Path(h.__file__).read_bytes())
    rows = {key(r): r for r in doc['rows']}
    assert len(rows) == len(doc['rows']) == 83
    cases = []
    for name, op, actor, cam, raws in PLAN:
        assert raws == list(range(raws[0], raws[0]+len(raws)))
        frames = [frame(rows[actor, cam, raw], op, f'{name}/{i:03}', verify) for i, raw in enumerate(raws)]
        cases.append(dict(id=name, actor=actor, camera=cam, op=op, frames=frames))
    if BASE == 'F25':
        for field in ('raw', 'rgb_sha256', 'mask_sha256'):
            assert cases[0]['frames'][0][field] == cases[4]['frames'][2][field]
    result = dict(cases=cases, pins=PINS, size=[960, 640], model=BASE, step=STEP,
                  white='repair', black='protected', center_pair=['s1/000', 'v1/002'] if BASE == 'F25' else [])
    h.publish(IN / 'manifest.json', encode(result), verify)
    return result


def png_array(data, shape):
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    image = cv2.imdecode(np.frombuffer(data, 'u1'), cv2.IMREAD_UNCHANGED)
    assert image is not None and image.shape == shape and image.dtype == np.uint8
    return image[:, :, ::-1] if len(shape) == 3 else image


def errors(rgb, out, mask, sensor, op):
    """Keep reference-free cells out of both the numerator and denominator."""
    if not np.array_equal(rgb[~mask], out[~mask]):
        raise ValueError('Protected pixels changed')
    roi = sensor['reveal']
    ids = roi if op == 'delete' else sensor[op + '_reveal']
    pos = np.searchsorted(roi, ids)
    assert np.array_equal(roi[pos], ids)
    target = sensor['ref_rgb'][pos].astype('i2')
    active = mask[::2, ::2].reshape(-1)[ids]
    def difference(frame):
        selected = frame[::2, ::2].reshape(-1, 3)[ids].astype('i2')
        return np.abs(selected - target).sum(axis=1)
    before, after = difference(rgb), difference(out)
    return dict(protected_changes=0, pixels=int(mask.sum()),
                edited_pixels=int(np.any(rgb != out, axis=2).sum()),
                referenced=len(ids), tested=int(active.sum()),
                raw_l1=int(before.sum()), output_l1=int(after.sum()),
                raw_hit_l1=int(before[active].sum()), output_hit_l1=int(after[active].sum()),
                improved=int((after < before).sum()), worsened=int((after > before).sum()))


def score(case, root):
    """None means unavailable, including when references exist only outside the mask."""
    sup = json.loads(h.checked(SUP / 'manifest.json', PINS['sensor']))
    refs = {key(r): r for r in sup['rows']}
    prior = json.loads(h.checked(PAIR, PAIR_HASH))
    counters = {(key(r), r['op']): r['counts'] for r in prior['rows']}
    op = case['op']
    rows = []
    for frame_info in case['frames']:
        k = case['actor'], case['camera'], frame_info['raw']
        ref = refs[k]
        rgb = png_array(h.checked(IN / frame_info['rgb'], frame_info['rgb_sha256']), (640, 960, 3))
        matte = png_array(h.checked(IN / frame_info['mask'], frame_info['mask_sha256']), (640, 960))
        assert np.all((matte == 0) | (matte == 255))
        output = rgb if root is None else png_array((root / frame_info['rgb']).read_bytes(), rgb.shape)
        with np.load(io.BytesIO(h.checked(SUP / ref['file'], ref['sha256'])), allow_pickle=False) as sensor:
            counts = errors(rgb, output, matte == 255, sensor, op)
        for field in ('referenced', 'tested', 'raw_l1', 'raw_hit_l1'):
            assert counts[field] == counters[k, op][field]
        rows.append(dict(raw=k[-1], counts=counts, output_rgb_sha256=h.digest(output.tobytes())))
    sums = {f: sum(r['counts'][f] for r in rows) for f in rows[0]['counts']}
    def mae(suffix, count):
        n = sums[count]
        return {tag: sums[tag + suffix]/(3*n) if n else None for tag in ('raw', 'output')}
    return dict(id=case['id'], op=op, actor=case['actor'], camera=case['camera'], frames=rows,
                counts=sums, masked_mae=mae('_hit_l1', 'tested'), all_mae=mae('_l1', 'referenced'),
                manifest=h.digest((IN / 'manifest.json').read_bytes()), identity_test=root is None)


def check_generation(case, root):
    folder = root / case['id']
    proof = (HERE/'preflight.json').read_bytes()
    preflight = json.loads(proof)
    pin = 'inputs' if BASE == 'F25' else 'controls'
    assert preflight[pin] == h.digest((IN/'manifest.json').read_bytes())
    assert preflight['code'] == h.digest((HERE/'vace.py').read_bytes())
    row = json.loads((folder/'receipt.json').read_bytes())
    assert root.name in ('keep','hole') and row['mode'] == root.name and row['case'] == case['id']
    assert row['proof'] == h.digest(proof) and row['seed'] == preflight['seed']
    assert row['peak'] > 0 and row['seconds'] > 0
    x, y, w, ht = preflight['conditions'][case['id']]['rect']
    assert set(row['files']) == {f'{i:03}{suffix}.png' for i in range(len(case['frames']))
                                for suffix in ('', '_proposal')}
    drift = []
    for i, f in enumerate(case['frames']):
        original = png_array(h.checked(IN/f['rgb'], f['rgb_sha256']), (640, 960, 3))
        mask = png_array(h.checked(IN/f['mask'], f['mask_sha256']), (640, 960)) == 255
        def read(suffix, shape):
            n = f'{i:03}{suffix}.png'
            return png_array(h.checked(folder/n, row['files'][n]), shape)
        out = read('', original.shape)
        proposal = read('_proposal', (ht, w, 3))
        region = np.s_[y:y+ht, x:x+w]
        inside = mask[region]
        assert int(inside.sum()) == f['pixels']
        assert np.array_equal(out[region][inside], proposal[inside])
        assert np.array_equal(out[~mask], original[~mask])
        diff = np.abs(proposal.astype('i2') - original[region].astype('i2'))
        drift.append(float(diff[~inside].mean()))
    return dict(proof=row['proof'], mode=root.name, seed=row['seed'], proposal_outside_mae=drift,
                receipt=h.digest((folder/'receipt.json').read_bytes()))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--verify', action='store_true')
    group.add_argument('--score', type=Path)
    parser.add_argument('--visibility', action='store_true')
    parser.add_argument('--case')
    args = parser.parse_args()
    if args.visibility:
        use_visibility_controls()
    if args.case and args.case not in {row[0] for row in PLAN}:
        parser.error('Case not in selected input set')
    if bool(args.case) != bool(args.score):
        parser.error('Use --case and --score together')
    if not __debug__:
        raise RuntimeError('Assertions must be active')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert min(shutil.disk_usage(p).free for p in ('/', HERE, IN.parent)) > 10_100_000_000
    result = prepare(args.verify or args.score is not None)
    if args.score is not None:
        case = next(c for c in result['cases'] if c['id'] == args.case)
        receipt = check_generation(case, args.score)
        scored = score(case, args.score)
        scored['generation'] = receipt
        scored['unchanged'] = scored['counts']['edited_pixels'] == 0
        h.publish(args.score / args.case / 'score.json', encode(scored), False)
        print('SCORED', args.case, scored['counts'], scored['masked_mae'])
    else:
        audit = [score(case, None) for case in result['cases']]
        assert sum(s['counts']['edited_pixels'] for s in audit) == 0
        if BASE == 'F25':
            assert audit[4]['counts']['tested'] == 1193
        else:
            assert [s['counts']['tested'] for s in audit] == [23, 448]
        h.publish(IN / 'baseline.json', encode(audit), args.verify)
        print('INPUTS_OK', h.digest(encode(result)), [(r['id'], r['counts']['pixels'], r['counts']['tested']) for r in audit])


if __name__ == '__main__':
    main()
