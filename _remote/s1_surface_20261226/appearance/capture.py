"""Stream a frozen S1 checkpoint through physical cameras, separately from training.

Training images enter only sufficient statistics. Evaluation caches contain the
unquantized composed RGB and supported transmittance, never supervision.
"""
from pathlib import Path
import hashlib, io, json, time
import cv2
import numpy as np
import scipy.sparse as sp

CAMS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
TRAIN = tuple(i for i in range(199) if i % 5 != 4)
HELD = tuple(range(4, 199, 5))
VIEWS = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/prepared/views.json')
VIEWS_SHA = '193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'
N = 360 * 181
SAMPLES = (1534772, 1536000, 1534552)
PAIRS = (598398, 513298, 358499)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, item):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(item, indent=1, allow_nan=False) + '\n')
    tmp.replace(p)


def views():
    assert __debug__ and sha(VIEWS) == VIEWS_SHA
    v = {(x['raw'], x['camera']): x for x in read(VIEWS)}
    assert len(v) == 597 and not set(TRAIN).intersection(HELD)
    return v


def design(row, x, y):
    r = np.asarray(row['T_source_world_from_camera'])[:3, :3]
    xyz = np.column_stack([x + .5, y + .5, np.ones(len(y))]) @ (r @ np.linalg.inv(row['K'])).T
    a, b, h = xyz.T
    u = (np.degrees(np.arctan2(b, a)) + 180) % 360
    t = np.clip(np.degrees(np.arctan2(h, np.hypot(a, b))) + 90, 0, 180 - 1e-8)
    k = np.floor(u).astype('i')
    j = np.floor(t).astype('i')
    du, dt = u - k, t - j
    one = k % 360 + 360 * j
    two = (k + 1) % 360 + 360 * j
    ids = np.column_stack((one, two, one+360, two+360))
    w = np.column_stack(((1-du)*(1-dt), du*(1-dt), (1-du)*dt, du*dt))
    assert np.max(abs(w.sum(1) - 1)) < 1e-12
    return ids, w


def frame(b, row):
    i, c = row['raw'], row['camera']
    camera = b.scene.get_physical(i, c)
    assert camera.raw == i and camera.camera_name == c and not camera.legacy_front
    K = np.asarray(row['K'])
    np.testing.assert_allclose([camera.fx, camera.fy, camera.cx, camera.cy, camera.timestamp],
        [K[0,0], K[1,1], K[0,2], K[1,2], row['model_timestamp']], rtol=0, atol=1e-7)
    package = b.render(camera, aux=False)
    def hwc(name):
        return np.ascontiguousarray(package[name].detach().permute(1, 2, 0).cpu().numpy())
    rgb = hwc('render')
    env = hwc('env_rgb')
    t = 1 - hwc('alpha')[:, :, 0]
    assert rgb.shape == env.shape == (320, 480, 3) and t.shape == (320, 480)
    assert rgb.dtype == t.dtype == env.dtype == np.float32
    assert np.isfinite(rgb).all() and np.isfinite(env).all() and np.isfinite(t).all()
    assert t.min() >= -1e-4 and t.max() <= 1.0001
    return rgb, t * (env != .5).any(axis=2)


def statistics(b, v, k):
    c = CAMS[k]
    G = sp.csr_matrix((N, N), dtype='d')
    P = np.zeros((N, 7))
    Q = np.zeros((7, 7))
    H, U, T = G.copy(), P.copy(), Q.copy()
    pairs = 0
    for i in TRAIN:
        row = v[i,c]
        assert i not in HELD and row['raw'] == i and row['camera'] == c
        for key in ('image', 'valid', 'semantic'):
            assert sha(row[key]) == (row['sha256'] if key == 'image' else row['input_sha256'][key])
        valid = cv2.imread(row['valid'], 0) > 0
        y, u = np.nonzero(valid[(i//4)%4::4, i%4::4])
        y, u = 4*y + (i//4)%4, 4*u + i%4
        gt = cv2.imread(row['image'], 1)[y, u, ::-1].astype('d')/255
        x, t = frame(b, row)
        ids, w = design(row, u, y)
        w *= t[y, u, None]
        B = sp.csr_matrix((w.ravel(), ids.ravel(), 4*np.arange(len(y)+1, dtype='i')), shape=(len(y), N))
        B.eliminate_zeros()
        block = np.column_stack([x[y,u].astype('d') - .5, np.ones(len(y)), gt - .5])
        G += B.T @ B
        P += B.T @ block
        Q += block.T @ block
        sky = (np.load(row['semantic'], allow_pickle=False) == 10) & valid
        interior = cv2.erode(sky.astype('B'), np.ones((3,13),'B'), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        j = np.flatnonzero((u <= 467) & (interior[y,(u+6).clip(0,479)] > 0))
        z = np.searchsorted(y*480+u, y[j]*480+u[j]+12)
        assert (u[z] == u[j]+12).all() and (y[z] == y[j]).all()
        g, q = B[z] - B[j], block[z] - block[j]
        H += g.T @ g
        U += g.T @ q
        T += q.T @ q
        pairs += len(z)
    assert Q[3,3] == SAMPLES[k] and pairs == PAIRS[k] and np.max(abs(T[3])) == 0
    scale = Q[3,3] / (2*pairs)
    a = (G + scale*H).tocsr()
    keep = a.diagonal() > 0
    p = P + scale*U
    assert not np.any(p[~keep])
    return dict(ptr=a.indptr, indices=a.indices, values=a.data, keep=keep, p=p[keep], q=Q+scale*T)


def encoded(x, t):
    keep = t != 0
    out = io.BytesIO()
    np.savez(out, rgb=x, values=t[keep], mask=np.packbits(keep))
    return out.getvalue()


def decoded(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        mask = np.unpackbits(f['mask']).reshape(320,480) > 0
        t = np.zeros((320, 480), dtype='f')
        t[mask] = f['values']
        return f['rgb'], t


def run(b, digest, out, dst, save_held=True):
    assert __debug__ and not b.args.neg_fov and b.handoff is None
    v = views()
    tic = time.monotonic()
    dst.mkdir(parents=True, exist_ok=True)
    stamp = dst/'capture.json'
    if stamp.exists():
        old = read(stamp)
        assert old['checkpoint'] == digest and old['capture'] == sha(__file__)
        assert old['save_held'] == save_held and old['views_sha'] == VIEWS_SHA
        for key, item in old['files'].items():
            if item['stored']:
                assert sha(dst / key) == item['sha']
        return old
    stats = {}
    for k, c in enumerate(CAMS):
        a = statistics(b, v, k)
        f = dst/(c+'.npz')
        np.savez(f, **a)
        stats[f.name] = dict(sha=sha(f), bytes=f.stat().st_size, stored=True)
        print('appearance fitted inputs',c,SAMPLES[k],PAIRS[k],flush=True)
    # No evaluation image, semantic or valid mask is read by statistics().
    max_error = 0
    for i in HELD:
        for c in CAMS:
            x, t = frame(b, v[i,c])
            stem = f'{i:03}_{c}'
            ref = cv2.imread(str(out/'pred'/(stem+'.png')), 1)[:,:,::-1]
            y = np.rint(x.clip(0,1)*255).astype('B')
            err = np.abs(ref.astype(int)-y)
            assert err.max() <= 1 and err.mean() < 1e-4
            max_error = max(max_error, int(err.max()))
            data = encoded(x, t)
            if save_held:
                (dst/(stem+'.npz')).write_bytes(data)
            else:
                a,beta = decoded(data)
                assert np.array_equal(a,x) and np.array_equal(beta,t)
            stats[stem+'.npz'] = dict(sha=hashlib.sha256(data).hexdigest(), bytes=len(data),
                stored=save_held, prediction=sha(out/'pred'/(stem+'.png')))
    spec = dict(checkpoint=digest, capture=sha(__file__), views_sha=VIEWS_SHA,
        train=list(TRAIN), held=list(HELD), cameras=list(CAMS), samples=list(SAMPLES), pairs=list(PAIRS),
        raw_replay_max=max_error, save_held=save_held, files=stats,
        projected_bytes=sum(x['bytes'] for x in stats.values()), elapsed=time.monotonic()-tic)
    save(stamp, spec)
    print('appearance collected',digest,spec['elapsed'],spec['projected_bytes'],flush=True)
    return spec


def collect(b, p, out):
    """Call with the frozen renderer inside the formal, no_grad physical export phase."""
    import torch
    p, out = Path(p), Path(out)
    assert not torch.is_grad_enabled()
    info = read(p.with_suffix('.pt.json'))
    assert info['step'] == 5000 and info['method'] == 'SH' and info['sha256'] == sha(p)
    assert not info.get('smoke', False)
    return run(b, info['sha256'], out, out.parent.parent/'appearance')

