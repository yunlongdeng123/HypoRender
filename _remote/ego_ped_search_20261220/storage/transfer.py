"""Reversible SSD migration for the allowlisted files in a verified archive.
Default is a check. An actual switch or restore requires --apply and the full receipt digest.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import stat
import time
import uuid

from archive import (BIND, CLOUD, HERE, PROOF, RUN, catalog, check, digest, encoded,
                     locked, mounted, protected, read, verify)


def syncdir(path):
    d = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def exchange(a, b):
    # SSD only. Both pre-existing entries survive at all points, even across interruption.
    # Unsupported renameat2 is an error, never fallback to unlink + symlink.
    fn = ctypes.CDLL(None, use_errno=True).renameat2
    if fn(-100, os.fsencode(a), -100, os.fsencode(b), 2):
        raise OSError(ctypes.get_errno(), 'RENAME_EXCHANGE failed')
    syncdir(a.parent)


def no_open_handles(path):
    # A short-lived process can become unreadable during exit. Retry the
    # entire scan. A live inaccessible process still blocks the exchange.
    for attempt in range(5):
        try:
            return scan_handles(path)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.2)


def scan_handles(path):
    for proc in Path('/proc').glob('[0-9]*'):
        if proc.name == str(os.getpid()):
            continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    check(os.readlink(fd) != str(path), 'open file', path, proc.name)
                except FileNotFoundError:
                    pass
            if (proc/'maps').exists():
                check(str(path) not in (proc/'maps').read_text(errors='ignore'), 'mapped', path, proc.name)
        except (FileNotFoundError, ProcessLookupError):
            pass


def sources(receipt_sha):
    proof = read(PROOF)
    check(proof['sha256'] == receipt_sha, 'approval digest mismatch')
    uri = Path(proof['manifest'])
    check(uri.is_relative_to(CLOUD/'traffic35_cold') and uri.resolve() == uri and uri.name == 'verified.json',
          'invalid URI')
    verify(uri, proof['bytes'], receipt_sha)
    plan = read(uri)
    check(plan['training_binding'] == BIND and plan['version'] == 1, 'unexpected binding')
    allowed = {str(p): (str(s), g, t) for p, s, g, t in catalog()}
    check(len(plan['files']) == len(allowed) == 26 and
          {r['source'] for r in plan['files']} == set(allowed), 'scope')
    for r in plan['files']:
        check((r['sidecar'], r['group'], r['step']) == allowed[r['source']], 'foreign target')
        target = Path(r['cloud'])
        check(target.is_relative_to(CLOUD) and target.resolve() == target, 'invalid cloud path')
        check(Path(r['source']).parent.resolve() == Path(r['source']).parent, 'symlink in run path')
    return plan


def validate_side(r):
    side = Path(r['sidecar'])
    check(side.resolve() == side and digest(side) == r['sidecar_sha256'], 'sidecar changed', side)


def inspect(path, r, *, full=True):
    st = path.lstat()
    check(st.st_nlink == 1, 'refuse multiply linked path', path)
    if stat.S_ISLNK(st.st_mode):
        check(os.readlink(path) == r['cloud'], 'unexpected symlink', path)
        return 'cloud'
    check(stat.S_ISREG(st.st_mode) and path.resolve() == path, 'not a local file', path)
    check((st.st_size, stat.S_IMODE(st.st_mode), st.st_uid, st.st_gid) ==
          (r['bytes'], r['mode'], r['uid'], r['gid']), 'SSD metadata mismatch', path)
    if full:
        verify(path, r['bytes'], r['sha256'])
    return 'ssd'


def build_copy(stage, r):
    check(shutil.disk_usage(stage.parent).free > r['bytes'] + 2**30, 'low SSD space')
    # A crash before the verified hard link leaves a distinct incoming file for manual inspection.
    part = stage.with_name(stage.name+'.incoming-'+uuid.uuid4().hex)
    with Path(r['cloud']).open('rb') as a, part.open('xb') as b:
        shutil.copyfileobj(a, b, 4 << 20)
        b.flush()
        os.fchown(b.fileno(), r['uid'], r['gid'])
        os.fchmod(b.fileno(), r['mode'])
        os.utime(b.fileno(), ns=(r['mtime_ns'], r['mtime_ns']))
        os.fsync(b.fileno())
    check(inspect(part, r) == 'ssd', 'bad SSD copy')
    os.link(part, stage)
    part.unlink()
    syncdir(stage.parent)


def record(f, source, event):
    f.write(json.dumps(dict(t=time.time(), source=str(source), event=event))+'\n')
    f.flush()
    os.fsync(f.fileno())


def migrate(row, want, pin, log):
    p = Path(row['source'])
    stage = p.with_name('.'+p.name+'.traffic35-'+pin[:20]+'.swap')
    validate_side(row)
    no_open_handles(p)
    before = inspect(p, row)
    # A .swap with the alternate verified object represents a pending or interrupted exchange.
    if os.path.lexists(stage):
        check(inspect(stage, row) != before, 'unexpected pending file', stage)
        no_open_handles(stage)
    elif before == want:
        record(log, p, 'already_'+want)
        return 0
    else:
        record(log, p, 'stage_'+want)
        if want == 'cloud':
            stage.symlink_to(row['cloud'])
            syncdir(p.parent)
        else:
            build_copy(stage, row)
    mounted()
    no_open_handles(p)
    validate_side(row)
    check(inspect(p, row, full=False) == before, 'source changed', p)
    if before != want:
        check(inspect(stage, row, full=False) == want, 'stage changed')
        exchange(p, stage)
    try:
        # Read through the installed path, including each SSD -> cloud symlink.
        check(inspect(p, row, full=False) == want, 'installation failed')
        verify(p, row['bytes'], row['sha256'])
        validate_side(row)
        check(inspect(stage, row, full=False) != want, 'pending mismatch')
        mounted()
        no_open_handles(stage)
    except Exception:
        if before != want:
            exchange(p, stage)
        raise
    record(log, p, 'verified_'+want)
    # Only the verified exchanged copy may be released. Never unlink the catalog path.
    stage.unlink()
    syncdir(p.parent)
    record(log, p, 'committed_'+want)
    return row['bytes'] if before != want else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation', choices=['switch', 'restore'])
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--group', choices=['aux', 'engineering', 'milestone', 'all'], default='all')
    ap.add_argument('--step', type=int, help='Optional exact training step')
    ap.add_argument('--relative', help='Exact path relative to scene065_articulated31_r2/runs')
    ap.add_argument('--apply', action='store_true', help='Allow atomically exchanging selected files')
    opt = ap.parse_args()
    with locked():
        saved = protected()
        plan = sources(opt.sha256)
        # Inodes may change after instance restart. Compare immutable size and digest metadata.
        check({p: v[:2] for p, v in saved.items()} == {p: v[:2] for p, v in plan['protected'].items()},
              'protected records changed')
        targets = [r for r in plan['files'] if opt.group in ('all', r['group']) and
                   (opt.step is None or r['step'] == opt.step) and
                   (opt.relative is None or str(Path(r['source']).relative_to(RUN)) == opt.relative)]
        check(targets, 'empty selection')
        want = 'cloud' if opt.operation == 'switch' else 'ssd'
        for r in targets:
            validate_side(r)
            inspect(Path(r['source']), r, full=False)
        for r in {r['cloud']: r for r in targets}.values():
            verify(r['cloud'], r['bytes'], r['sha256'])
        print('CLOUD_CHECKED', len(targets), flush=True)
        if not opt.apply:
            for r in targets:
                inspect(Path(r['source']), r)
            print('CHECK_ONLY')
            return
        start = shutil.disk_usage(RUN).free
        actions = {}
        tag = f"{opt.operation}-{time.time_ns()}"
        with (HERE/(tag+'.jsonl')).open('x') as log:
            for r in targets:
                check(saved == protected(), 'protected paths changed')
                actions[r['source']] = migrate(r, want, opt.sha256, log)
                print(want, r['source'], actions[r['source']], flush=True)
        check(saved == protected(), 'protected paths changed')
        result = dict(epoch=time.time(), method=opt.operation, group=opt.group, selected=len(targets),
                      changed=sum(bool(b) for b in actions.values()), logical_bytes=sum(actions.values()),
                      manifest_sha256=opt.sha256, ssd_free_before=start,
                      ssd_free_after=shutil.disk_usage(RUN).free, actions=actions, protected=saved)
        with (HERE/(tag+'.json')).open('xb') as f:
            f.write(encoded(result))
            f.flush()
            os.fsync(f.fileno())
        print('VERIFIED', tag, result['changed'], result['logical_bytes'], flush=True)


if __name__ == '__main__':
    main()
