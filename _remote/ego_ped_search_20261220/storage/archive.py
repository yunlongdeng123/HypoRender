"""Plan + verify a content-addressed archive of the sealed scene-065 training run.
Prepare never mutates a source file. Only immutable files below the explicit catalog qualify.
"""
from pathlib import Path
import concurrent.futures as cf
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess as sp
import time
import uuid

HERE = Path(__file__).resolve().parent
W = Path('/root/autodl-tmp/_wsjob')
JOB = W / 'scene065_articulated31_r2'
RUN = JOB / 'runs'
E = W / 'scene065_traffic35_20261220'
H = RUN / 'traffic35_v1'
MOUNT = Path('/cloud/cloud-s3fs')
CLOUD = MOUNT / 'HypoRender-065-20261219/_wsjob' / E.name / 'verified'
BIND = 'bf74e3f23288accf8846f65215292ad0e15f783c637092d133ebf241e65935af'
FINAL = 'ad7bd92c2b1b68452ea44b4a0ced30c6091a15b946fa10658442a1125f32d147'
BASE = '77dfd5772ef654796b0a9b8d79d6593b85841e8fd585d6a0624a24d330f5860d'
PROOF = HERE / 'prepared.json'
RUNS = {'1797697599953892924': ('r_smoke', 'r_replay', 'sh_transition', 'r_formal'),
        '1797700222344123998': ('r_formal', 'sh_5k'),
        'traffic35_v1': ('formal_001', 'smoke_001', 'replay_001')}


def catalog():
    for run, dirs in RUNS.items():
        for folder in dirs:
            sub = RUN / run / folder
            yield sub/'training_confidence.pt', sub/'confidence_receipt.json', 'aux', None
            yield sub/'frozen_training_witnesses.pt', sub/'observed_witnesses.json', 'aux', None
    for rel, step in [('smoke_001/complete_005200.pt', 5200),
                      ('smoke_001/complete_005814.pt', 5814),
                      ('smoke_001/rolling/step_005800.pt', 5800),
                      ('replay_001/complete_005211.pt', 5211),
                      ('replay_001/restore_probe_complete.pt', 5200)]:
        yield H/rel, H/(rel+'.json'), 'engineering', step
    for step in (10000, 20000, 30000):
        src = H/'formal_001'/f'complete_{step:06}.pt'
        yield src, Path(str(src)+'.json'), 'milestone', step


def check(ok, *msg):
    if not ok:
        raise RuntimeError(str(msg))


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path, size, sha):
    p = Path(path)
    check(p.is_file() and p.stat().st_size == size and digest(p) == sha, 'data mismatch', str(p))


def mounted():
    check(sp.check_output(['findmnt', '-nr', '-T', str(MOUNT), '-o', 'TARGET,FSTYPE'],
                          text=True).strip() == '/cloud/cloud-s3fs fuse.s3fs', 'object mount')
    check(CLOUD.is_dir() and CLOUD.resolve() == CLOUD, 'wrong project root')


def protected():
    mounted()
    check(RUN.resolve() == RUN and H.resolve() == H and E.resolve() == E, 'unexpected run paths')
    check(not list(RUN.glob('*/active.lock')), 'active supervisor')
    check(read(H/'queue.json')['state'] == 'training_verified' and
          read(E/'checks/complete.json')['step'] == 35000, 'incomplete run')
    meta = read(H/'formal.json')
    check(meta['binding'] == BIND and meta['formal_updates'] == 35000 and
          meta['initial'] == BASE and meta['sha256'] == FINAL, 'unexpected training record')
    check(read(H/'extension_smoke_passed.json')['binding'] == BIND, 'engineering gate')
    final = H/'formal_001/complete_035000.pt'
    seed = RUN/'1797700222344123998/sh_5k/complete_005000.pt'
    check(str(final) == meta['checkpoint'] and seed.samefile(H/'parent'/seed.name), 'parent paths')
    snapshots = {}
    for p, expected in [(final, FINAL), (seed, BASE), (H/'formal_001/rolling/step_035000.pt', None)]:
        m = read(str(p)+'.json')
        check(p.resolve() == p and p.is_file() and p.stat().st_size == m['bytes']
              and (expected is None or m['sha256'] == expected), 'protected state', p)
        snapshots[str(p)] = [m['bytes'], m['sha256'], p.stat().st_ino, p.stat().st_mtime_ns]
    return snapshots


@contextlib.contextmanager
def locked():
    with contextlib.ExitStack() as ctx:
        for path, mode in [(HERE/'.storage.lock', 'a'), (JOB/'exclusive.lock', 'r'), (H/'queue.lock', 'r')]:
            f = ctx.enter_context(path.open(mode))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def describe(item):
    path, side, group, step = item
    st = path.lstat()
    check(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1,
          'expected single SSD file', path)
    check(side.resolve() == side and side.is_file(), 'sidecar', side)
    doc = read(side)
    sha = digest(path)
    if group != 'aux':
        check(doc['step'] == step and doc['method'] == 'SH' and doc['bytes'] == st.st_size and
              doc['sha256'] == sha and doc['status'] == 'COMPLETE_STATE_SAVED', 'checkpoint', path)
    elif path.name == 'training_confidence.pt':
        check(doc['map_sha256'] == sha and not doc['heldout_frames_used'], 'map', path)
    check(st.st_mtime_ns == path.stat().st_mtime_ns and st.st_ino == path.stat().st_ino, 'modified', path)
    return dict(source=str(path), group=group, step=step, sha256=sha, bytes=st.st_size,
                mode=stat.S_IMODE(st.st_mode), uid=st.st_uid, gid=st.st_gid, mtime_ns=st.st_mtime_ns,
                sidecar=str(side), sidecar_sha256=digest(side), sidecar_text=side.read_text())


def reuse(row):
    step = row['step']
    existing = read(E/'archive_receipts'/f'step_{step:06}.json')
    receipt = existing.pop('receipt')
    prefix = CLOUD / f'step_{step:06}' / existing['version']
    check(prefix.resolve() == prefix and str(prefix / 'verified.json') == receipt['path']
          and existing['binding'] == BIND and existing['metadata']['checkpoint'] == row['sha256'],
          'receipt mismatch', step)
    verify(receipt['path'], receipt['bytes'], receipt['sha256'])
    check(read(receipt['path']) == existing, 'receipt mismatch', step)
    src = {f['source']: f for f in existing['files']}
    for key, field in [('source', 'sha256'), ('sidecar', 'sidecar_sha256')]:
        f = src[row[key]]
        dst = prefix / Path(row[key]).relative_to(W)
        check(str(dst) == f['path'] and dst.resolve() == dst and f['sha256'] == row[field],
              'unmatched existing file', key)
        verify(dst, f['bytes'], row[field])
    row.update(cloud=src[row['source']]['path'], receipt=receipt['path'], receipt_sha256=receipt['sha256'])
    print('reused and verified', step, flush=True)


def put_once(dst, content):
    # No atomic rename, hard link or overwrite on the object mount.
    mounted()
    check(dst.is_relative_to(CLOUD) and dst.resolve() == dst and not dst.exists(), 'unsafe destination', dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('xb') as out:
        if isinstance(content, bytes):
            out.write(content)
        else:
            with content.open('rb') as f:
                shutil.copyfileobj(f, out, 4 << 20)


def upload(pair):
    target, row = pair
    print('upload', target.name, row['bytes'], flush=True)
    put_once(target, Path(row['source']))
    verify(target, row['bytes'], row['sha256'])
    print('verified', target.name, flush=True)


def encoded(d):
    return (json.dumps(d, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode()


def prepare():
    with locked():
        pins = protected()
        if PROOF.exists():
            proof = read(PROOF)
            verify(proof['manifest'], proof['bytes'], proof['sha256'])
            for row in {r['sha256']: r for r in read(proof['manifest'])['files']}.values():
                verify(row['cloud'], row['bytes'], row['sha256'])
            print('existing manifest rechecked', proof['sha256'])
            return
        print('checking SSD sources', flush=True)
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(describe, catalog()))
            check(len(rows) == 26, 'unexpected count')
            folder = CLOUD / 'traffic35_cold' / ('v1-'+uuid.uuid4().hex)
            pending = {}
            for row in rows:
                if row['group'] != 'milestone':
                    obj = folder/'objects'/(row['sha256']+'.pt')
                    row['cloud'] = str(obj)
                    pending.setdefault(obj, row)
            list(pool.map(upload, pending.items()))
            list(pool.map(reuse, [r for r in rows if r['group'] == 'milestone']))
        check(pins == protected(), 'protected states changed')
        gate = {str(p): p.read_text() for p in [H/'extension_smoke_passed.json', H/'segments.json',
                H/'smoke_001/continuation.json', H/'replay_001/continuation.json', H/'formal_001/continuation.json']}
        manifest = dict(version=1, epoch=time.time(), job=str(JOB), training_binding=BIND, files=rows,
                        protected=pins, evidence=gate, recovery='Materialize selected assets on SSD before local training or rendering.',
                        tool_sha256=digest(__file__))
        body = encoded(manifest)
        uri = folder/'verified.json'
        put_once(uri, body)
        sha = hashlib.sha256(body).hexdigest()
        verify(uri, len(body), sha)
        check(read(uri) == manifest, 'remote manifest differs')
        proof = dict(manifest=str(uri), bytes=len(body), sha256=sha, logical_files=len(rows),
                     logical_bytes=sum(r['bytes'] for r in rows), reused_objects=3, new_objects=len(pending),
                     new_object_bytes=sum(r['bytes'] for r in pending.values()), checked_at=time.time())
        # Receipts on SSD only. A partial receipt does not authorize migration.
        with PROOF.open('xb') as f:
            f.write(encoded(proof))
            f.flush()
            os.fsync(f.fileno())
        print('VERIFIED', proof, flush=True)


if __name__ == '__main__':
    prepare()
