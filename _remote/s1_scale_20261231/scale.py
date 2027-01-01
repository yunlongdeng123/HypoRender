"""Run only the reviewed G10 continuation. Keep the old 10K entry closed."""
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
G = H.parent / 's1_geometry_20261231'
N = Path('/root/autodl-tmp/_wsjob') / G.name
FIT = N / 'fit1'
S = N / 'scale25'
PILOT = S / 'pilot'
DECISION = N / 'probe_v3/decision.json'
RESULTS = H.parent / 's1_surface_20261231/results.json'
T = '/root/autodl-tmp/envs/drivingeditor/bin/python'
G10 = '97902ed241ba3bd4ef31b126e096882320d700edf5fd6f9498dfd8906ccd2e32'
BOUND = 'f442a16876b1c90387340dec48561366e386090babe81ab8df6c3ca9e2a82fa8'
PAUSE = '328a69237e0a25796ab4f9d1265ceede00b1491806bf3178363bc8c4a5af0636'
PINS = {
    N/'bound.json': BOUND,
    N/'PAUSE_AFTER_STAGE': PAUSE,
    N/'STOP_AT_10000.json': 'f2db438715123e41a4bf4e3f14f2d6847b3fdd48237e0dc166aabb2626a3467b',
    N/'handoff_verified.json': 'd303ea8b31a7c81fde87b767b78ba49ea40f4efb165b8f79cce149403712a1c0',
    N/'admission.json': '8447fffe8df670695896e8290f064ecc410045a27611836d20008a39bef5bb20',
    G/'review.json': 'f6134b8fe41202a52e524324529042432d38473483ecfcd9fe83a91cac53a1ba',
    G/'evidence.json': '01baf57c599dcad44140e5494cff6f043525766d2cabe613feca1f71b42f2760',
    G/'check_steps.py': '30f7b47ffe76bf03a1b90094f201138873a8a2c9ad06eb9a1240343865183e06',
    G/'render_new.py': '4b2b6416590e1ed6308b083e523e025ee4cde2741e77fcc5aba76860322295a8',
    G/'child597.py': '4e3cbba23ecf3748c0ff73820f3f84a2a3e753a558705e5b9b39f2129f123c66',
    G/'identity_gate.py': '63c7ac1071b7d4d9af15560a0cfd1d93105884fafd89158f94169a5d3b82fd52',
}
# Each pair is (first completed step, last completed step). No pilot file can
# be the parent of a counted update. All six children use native formal math.
TRIAL = {'warm': (10000,10400), 'next': (10400,10600), 'replay': (10400,10411)}
FORMAL = {str(i): (i-5000,i) for i in (15000,20000,25000)}
STEPS = {**TRIAL, **FORMAL}
sys.path[:0] = [str(G), str(H)]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(',',':'))


def store(p, data, replace=False):
    require(p.resolve() == p and p.is_relative_to(S), p)
    if p.exists() and not replace:
        require(read(p) == data, f'Conflicting receipt {p}')
        return
    tmp = p.with_name(f'.{p.name}.{os.getpid()}.new')
    with tmp.open('x') as f:
        f.write(dump(data)+'\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def ck(folder, step):
    return folder / f'complete_{step:06}.pt'


def plan(name):
    first, stop = STEPS[name]
    # check_steps.scan reserves a folder literally named 'replay' for steps 601..611.
    pilot_folder = 'replay10400' if name=='replay' else name
    out = (PILOT / pilot_folder) if name in TRIAL else (FIT / name)
    source = (PILOT / 'warm') if first == 10400 else (FIT / str(first))
    return first, stop, out, ck(source, first)


def checked_decision():
    require(DECISION.resolve() == DECISION and RESULTS.resolve() == RESULTS, 'Decision path')
    d = read(DECISION)
    require(d['decision']=='scale_to_25000' and d['checkpoint']==G10, 'No reviewed promotion')
    require(d['evidence']==str(RESULTS) and d['evidence_sha256']==sha(RESULTS), 'Evidence mismatch')
    return sha(DECISION)


def no_hold():
    require(sha(N/'PAUSE_AFTER_STAGE')==PAUSE, 'Original 10K review marker changed')
    for p in (S/'PAUSE_AFTER_STAGE', N.parent/'s1_vehicle_timing_20261229/hold'):
        require(not p.exists() and not p.is_symlink(), f'Pause active {p}')


def frozen():
    require(__debug__ and N.resolve()==N and S.resolve()==S and FIT.resolve()==FIT, 'Storage paths')
    no_hold()
    for p, h in PINS.items():
        require(p.resolve()==p and sha(p)==h, f'G10 drift {p}')
    import identity_gate as gate
    require(Path(gate.__file__)==G/'identity_gate.py', 'Identity policy import')
    gate.iq.require(gate.decide(), read(gate.RECEIPT), 'reviewed-G10-extension')
    require(gate.pins()==read(N/'bound.json'), 'Input pins')
    prior = read(G/'review.json')['training']
    require(prior['completed_10k'] and not prior['completed_25k'] and prior['checkpoint']==G10, 'G10')
    require(read(N/'STOP_AT_10000.json')['checkpoint']==G10, 'Stop receipt')
    return prior


def prefix():
    prior = frozen()
    import check_steps as audit
    actual = audit.check(FIT, '10000', kind='fit', verify_sha=True)
    require(actual==prior['formal'] and actual['stages']['10000']['checkpoint_sha256']==G10, '10K audit')
    return actual


def output(*args):
    return subprocess.check_output(args, text=True, timeout=20).strip()


def smi(fields):
    return output('nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits')


def idle():
    pids = output('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')
    require(not pids, 'Concurrent GPU process')


def hardware():
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    uid = smi('uuid')
    require(boot==os.environ['EXPECTED_BOOT'] and uid==os.environ['ACTUAL_GPU']
            and uid.startswith('GPU-') and '\n' not in uid, 'Device or boot changed')
    return dict(boot=boot, gpu=uid, device=smi('name,memory.total,driver_version'),
                decision=checked_decision(), parent=G10, pins=BOUND,
                code={f:sha(H/f) for f in ('scale.py','worker.py','launch.sh')})


def space():
    return {str(p):dict(free=shutil.disk_usage(p).free,
                        mount=output('findmnt','-T',str(p),'-no','TARGET,FSTYPE'),
                        device=os.stat(p).st_dev) for p in (Path('/'),N,H)}


def monitor(name, pid=None, strict=False):
    usage = space()
    remaining = min(x['free'] for x in usage.values())
    rec = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               event=name, pid=pid, space=usage)
    if name in STEPS:
        folder = plan(name)[2]
        p = folder / 'status.json'
        if p.exists():
            r = read(p)
            rec.update({k:r[k] for k in ('step','loss','memory_peak_mib','training_cuda_event_seconds',
                                        'static_points','dynamic_points','camera_name','raw')})
    try:
        rec['gpu'] = smi('uuid,utilization.gpu,memory.used,temperature.gpu')
    except Exception as e:
        if strict:
            raise
        rec['telemetry_error'] = str(e)
    with (S/'monitor.jsonl').open('a') as f:
        f.write(dump(rec)+'\n')
    store(S/'status.json',rec,replace=True)
    if remaining < 20_000_000_000 and not (S/'warning.json').exists():
        store(S/'warning.json',rec)
        with (S/'inventory.txt').open('x') as f:
            subprocess.run(['nice','-n','19','du','-x','-B1','-d','2',str(N)],
                           stdout=f, stderr=f, check=False)
    if strict:
        no_hold()
        require(hardware()==read(S/'plan.json')['hardware'], 'Changed run binding')
        require(remaining>20_000_000_000, 'Insufficient overlap space')
        idle()
    return remaining


def launch(name, args):
    free = monitor(name, strict=True)
    if name=='warm':
        require(free>40_000_000_000, 'Check free space for pilot, formal and export')
    start = time.monotonic()
    print('START',name,'available',free,'UTC',datetime.datetime.now(datetime.timezone.utc))
    with (S/(name+'.log')).open('a') as out:
        proc = subprocess.Popen([T,'-IBu',*args], stdin=subprocess.DEVNULL,
                                stdout=out, stderr=out, env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        while True:
            try:
                code = proc.wait(timeout=45)
                break
            except subprocess.TimeoutExpired:
                try:
                    monitor(name, proc.pid)
                except Exception as exc:
                    print('TELEMETRY',repr(exc))
    store(S/(name+'.exit'), code, replace=True)
    print('EXIT',name,code,'wall_seconds',round(time.monotonic()-start,3),'available',monitor(name))
    require(code==0, f'Failed {name}, see {S}/{name}.log')


def audit_stage(name):
    import check_steps as checks
    first,stop,folder,parent = plan(name)
    target = ck(folder,stop)
    result = read(folder/'finished.json')
    restore = read(folder/'restore.json')
    meta = checks.checkpoint(target,stop,'SH',True,True)
    pred = checks.checkpoint(parent,first,'SH',True,True)
    probe = checks.checkpoint(folder/'restore_probe_complete.pt',first,'SH',True,True)
    require(restore['exact'] and not restore['exclusions'] and restore['parent']==pred['sha256']
            and restore['probe']==probe['sha256'] and min(restore['tensors'],restore['arrays'])>0,
            'Restore mismatch')
    require(meta['origin']==pred['origin']==probe['origin']==result['origin'], 'Origin drift')
    bound = read(folder/'bound.json')
    require(bound['first']==first and bound['stop']==stop and not bound['shared'] and
            bound['pins']==BOUND and bound['argv'][-2:]==['--resume',str(parent)], 'Wrong parent')
    require(result['step']==result['counters']['optimizer_updates']==stop and
            not result['counters']['smoke'] and result['phase']=='formal' and result['method']=='SH'
            and result['status']=='TRAIN_CHECKPOINT_COMPLETE' and result['checkpoint']==str(target),
            'Incomplete stage')
    loaded = read(folder/'loaded_protocol.json')
    require(loaded['train_raws']==list(range(199)) and loaded['train_views']==597
            and loaded['validation_views']==0 and not loaded['validation_raws'], 'Data contract')
    receipt = checks.scan(folder, first, stop, False, checks.schedule(stop), result, {}, hashlib.sha256())
    require(0 < receipt['peak_mib'] < 24564 and receipt['cuda_seconds']>0, 'GPU proof')
    with (folder/'steps.jsonl').open() as rows:
        for line in rows:
            row = json.loads(line)
            st = row['stats']
            require(math.isfinite(st['covered_term']), 'Missing coverage')
            if row['camera_name']=='CAM_FRONT_RIGHT':
                require(st['surface_arm']=='D', 'Right camera geometry policy')
    grads = json.loads((folder/'gradient_audit.jsonl').read_text().splitlines()[0])
    require(grads['step']==first+1 and all(math.isfinite(g) for g in grads['gradients'].values()
                                         if g is not None) and grads['gradients']['static._xyz']>0,
            'Missing gradient audit')
    lr = json.loads((folder/'lr.jsonl').read_text().splitlines()[0])
    expected = math.exp(math.log(.00016)*(1-(first+1)/30000) + math.log(.0000016)*(first+1)/30000)
    require(lr['step']==first+1 and abs(lr['actual']-expected)<1e-12, 'Position schedule')
    receipt.update(checkpoint_sha256=meta['sha256'], parent=pred['sha256'], probe=probe['sha256'],
                   restore='exact', log=sha(folder/'steps.jsonl'), native_wall=result['wall_seconds'])
    return receipt


def compare_replay(reference, repeat):
    require(len(repeat)==11 and len(reference)==11, 'Replay count')
    errors = []
    for left,right in zip(reference,repeat):
        require(left['step']==right['step']==10401+len(errors), 'Replay range')
        require(all(left[k]==right[k] for k in ('raw','camera_name','pose_timestamp','time_shift')),
                'Replay sample mismatch')
        err = abs(left['loss']-right['loss'])
        require(math.isfinite(err) and err<1e-4, 'Replay loss error')
        errors.append(err)
    return dict(identical_draws=len(errors),max_abs_loss_error=max(errors))


def pilot_proof(hw):
    arms = {k:read(S/(k+'.json')) for k in TRIAL}
    def rows(name):
        with (plan(name)[2]/'steps.jsonl').open() as f:
            return [json.loads(next(f)) for _ in range(11)]
    replay = compare_replay(rows('next'),rows('replay'))
    for k,v in arms.items():
        first, stop, folder, _ = plan(k)
        expected = G10 if first==10000 else arms['warm']['checkpoint_sha256']
        require(v['parent']==expected and v['start']==first and v['stop']==stop
                and v['restore']=='exact' and v['log']==sha(folder/'steps.jsonl'), f'Pilot {k}')
    proof = read(S/'preview.json')
    require(proof['checkpoint']==arms['next']['checkpoint_sha256'] and proof['views']==18
            and proof['status']=='PASS' and proof['updates']==0 and proof['step']==10600
            and len({row['digest'] for row in proof['preview']})==18, 'Preview mismatch')
    seconds = arms['warm']['cuda_seconds']+arms['next']['cuda_seconds']
    require(seconds>=600, f'Pilot CUDA seconds {seconds}')
    return dict(status='PASS',hardware=hw,arms=arms,cuda_seconds=seconds,updates=600,
                replay=replay,replay_updates=11,replay_cuda_seconds=arms['replay']['cuda_seconds'],
                native_phase='formal',counted_updates=0,preview=sha(S/'preview.json'))


def admission(name):
    require(name in STEPS or name=='preview', 'Unapproved stage')
    no_hold()
    hw = hardware()
    require(hw==read(S/'plan.json')['hardware'], 'Plan mismatch')
    require(read(S/'controller.json')['pid']==os.getppid(), 'Orphan worker')
    if name in FORMAL:
        gate = read(S/'pilot_pass.json')
        require(gate==pilot_proof(hw), 'Current-boot pilot required')
    if name=='preview':
        return read(S/'next.json')['checkpoint_sha256']
    previous = list(STEPS).index(name)
    for prior in list(STEPS)[:previous]:
        require((S/(prior+'.json')).is_file(), 'Stage order')
    first,stop,out,parent = plan(name)
    require(out.resolve()==out and parent.resolve()==parent and stop<=25000, 'Unexpected path')
    source = 'warm' if first==10400 else str(first)
    pinned = G10 if first==10000 else read(S/(source+'.json'))['checkpoint_sha256']
    require(read(parent.with_suffix('.pt.json'))['sha256']==pinned, 'Wrong checkpoint')
    return pinned


def train(name):
    folder = plan(name)[2]
    if not (folder/'finished.json').is_file():
        require(not folder.exists(), f'Preserve incomplete attempt {folder}')
        launch(name,[H/'worker.py',name])
    receipt = audit_stage(name)
    if name in FORMAL:
        import check_steps as audit
        proof = audit.check(FIT,name,kind='fit',verify_sha=False)
        require(proof['updates']==int(name) and proof['stages'][name]['restore']=='exact', 'Continuity')
    store(S/(name+'.json'),receipt)
    print('VERIFIED',name,dump(receipt))


def final(hw):
    import check_steps as audit
    checked = audit.check(FIT,'25000',kind='fit',verify_sha=True)
    require(checked['complete'] and checked['updates']==25000 and checked['views']==597, 'Full audit')
    dest = S/'F25.json'
    if not dest.exists():
        launch('F25',[G/'render_new.py','--checkpoint',ck(FIT/'25000',25000),
                      '--tag','F25','--proof',dest])
    result = read(dest)
    dense = read(N/'F25_contributions.json')
    manifest = read(N/'F25/manifest.json')
    checkpoint = checked['stages']['25000']['checkpoint_sha256']
    require(result['status']=='PASS' and result['step']==manifest['step']==25000 and
            result['views']==manifest['views']==dense['views']==597 and result['tag']=='F25'
            and result['updates']==dense['updates']==manifest['optimizer_updates']==0
            and not result['smoke'] and manifest['training_split']=='all_597'
            and result['checkpoint']==manifest['checkpoint']==dense['checkpoint']==checkpoint
            and result['manifest']==sha(N/'F25/manifest.json')
            and result['dense']==sha(N/'F25_contributions.json') and len(dense['rows'])==597,
            'F25 export mismatch')
    for name, item in manifest['files'].items():
        require(Path(name).name==name and sha(N/'F25'/name)==item['native'], 'F25 file mismatch')
    require(len(manifest['files'])==597 and len(result['actors'])==16, 'F25 coverage')
    idle()
    no_hold()
    require(hardware()==hw, 'Final device')
    proof = dict(status='GPU_COMPLETE',step=25000,checkpoint=checkpoint,manifest=result['manifest'],
                 proof=sha(dest),formal=checked,pilot=pilot_proof(hw),hardware=hw,
                 new_formal_updates=15000,extension_cuda_seconds=sum(
                     checked['stages'][k]['cuda_seconds'] for k in FORMAL))
    store(S/'done.json',proof)
    print('GPU_COMPLETE',sha(S/'done.json'))


def run():
    require(Path(sys.argv[4])==DECISION, 'Decision path')
    hw = hardware()
    require(hw['boot']==sys.argv[2] and hw['gpu']==sys.argv[3], 'Boot binding')
    with (N/'sequence.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = prefix()
        require(not (S/'done.json').exists(), 'Already complete')
        S.mkdir(exist_ok=True)
        store(S/'plan.json',dict(hardware=hw,steps={k:list(v) for k,v in STEPS.items()},
                                 prefix=prior['sample_sha256']))
        store(S/'controller.json',dict(pid=os.getpid(),utc=time.time()),replace=True)
        try:
            monitor('start',strict=True)
            for name in TRIAL:
                train(name)
            if not (S/'preview.json').exists():
                launch('preview',[H/'worker.py','preview'])
            gate = pilot_proof(hw)
            store(S/'pilot_pass.json',gate)
            print('PILOT_PASS',gate['cuda_seconds'],gate['replay_cuda_seconds'])
            for name in FORMAL:
                train(name)
            final(hw)
            monitor('complete')
            store(S/'done.exit',0,replace=True)
        except BaseException:
            store(S/'done.exit',1,replace=True)
            raise


def check():
    print('SPACE',dump(space()))
    old = prefix()
    print('10K_VERIFIED',old['sample_sha256'])
    import check_steps as audit
    draws = audit.schedule(25000)
    require(len(draws)==25001 and len({x[:2] for x in draws[1:]})==597, 'Schedule')
    for script in (G/'child597.py',G/'render_new.py',H/'worker.py'):
        subprocess.run([T,'-IBu',str(script),'--check'],check=True)
    if DECISION.exists():
        print('DECISION',checked_decision())
    print('CPU_READY',dump(STEPS))


if __name__=='__main__':
    require(__debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='', 'CPU controller only')
    if sys.argv[1:]==['check']:
        check()
    elif sys.argv[1:]==['status']:
        for name in ('status.json','warning.json','done.exit','done.json'):
            if (S/name).exists():
                print(name,dump(read(S/name)))
    elif len(sys.argv)==5 and sys.argv[1]=='run':
        run()
    else:
        raise SystemExit('Use launch.sh')
