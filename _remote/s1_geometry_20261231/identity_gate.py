"""Admit a 10K diagnostic under the frozen control. No promotion or continuation."""
from pathlib import Path
import os,sys,json,functools
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
from motion_proj.hyporender import instance_quality as iq
from build_runtime import J,R,I,D,CONTROL,read,save,sha,control_sha,links,runtime,workers
RECEIPT=J/'admission.json'
def insist(cond,why):
    if not cond:raise iq.QualityError(str(why))
def check(p,h):
    insist(sha(p)==h,p)
    return h
@functools.lru_cache(maxsize=1)
def pins():
    insist(__debug__,'Run without -O')
    for p,h in control_sha.items():check(p,h)
    for p,q in links.items():insist(p.is_symlink() and p.resolve()==q,p)
    from build_runtime import PRIOR
    baseline=read(PRIOR/'bound.json')
    files=baseline['files'].copy()
    for p,h in files.items():check(p,h)
    for p,b in list(runtime())+list(workers()):
        insist(p.read_bytes()==b,p)
        files[str(p)]=sha(p)
    cover=J/'cover'
    for rel,digest in read(cover/'manifest.json')['files'].items():
        p=cover/rel
        insist(p.resolve().is_relative_to(cover),p)
        files[str(p)]=check(p,digest)
    test=read(J/'rolling/rolling_test.json')
    for rel,h in test['runtime'].items():check(R/rel,h)
    insist(test['synced']['views']==597 and test['synced']['fast']['rolling']['mean']<test['synced']['fast']['mid']['mean'],'Sensor alignment')
    paths=[HERE/'identity_gate.py',HERE/'build_runtime.py',HERE/'cover_beams.py',HERE/'cover_build.py',HERE/'cover_runtime.py',*HERE.glob('rolling*.py'),J/'rolling/rolling_test.json',
           cover/'manifest.json',J/'rolling/rolling.json',J/'data_verified.json',J/'delete_plan.json']
    for p in paths+list(control_sha):files[str(p)]=sha(p)
    return dict(baseline,files=files,steps=10000,diagnostic_only=True,deployment=False,ablation='joint_support_column_readout')
@functools.lru_cache(maxsize=1)
def decide():
    from build_runtime import PRIOR
    proof=pins()
    old=read(PRIOR/'admission.json')
    iq.require(old,old,'bound control')
    data=read(J/'data_verified.json')
    insist(data==read(PRIOR/'data_verified.json') and data['status']=='PASS_CPU_DATA','Input drift')
    insist(sha(R/'views.json')==data['inputs'] and data['views']['verified_physical_files']==3582,'Input coverage')
    findings=[v for v in old['findings'] if v['code']!='BACKGROUND_HOLD']+[iq.issue('BACKGROUND_HOLD','info','Joint 10K diagnostic only. Re-evaluate geometry, registration and edits before any release.')]
    bindings=dict(old['bindings'],inputs=iq.digest(proof['files']),projection=sha(R/'code/rendering.py'),
                  initialization=sha(J/'cover/manifest.json'),code=sha(Path(__file__)))
    return iq.decide(old['scene']+'/geometry',bindings,findings)
def ready(stage):
    val=iq.require(decide(),read(RECEIPT),stage)
    insist(not (J/'PAUSE_AFTER_STAGE').exists() and not (J.parent/'s1_vehicle_timing_20261229/hold').exists(),'Pause active')
    return val
def enforce(until,phase,out,parent):
    ready('before-update')
    insist(pins()==read(J/'bound.json'),'Frozen input mismatch')
    insist(not (J/'STOP_AT_10000.json').exists() and 0<until<=10000,'10K CPU review required')
    insist(out.resolve()==out and out.parent.parent==J,'Outside run')
    if phase=='formal':
        gate=read(out.parent/'gate.json')
        pilot=Path(gate['pilot'])
        check(pilot/'pass.json',gate['gate'])
        evidence=read(pilot/'pass.json')
        hw=evidence['hardware']
        insist(hw==gate['hardware'] and hw['pins']==sha(J/'bound.json') and hw['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'Unverified smoke')
        insist(evidence['verification']['cuda_seconds']>=600 and evidence['verification']['replay_updates']==11 and read(pilot/'preview.json')['views']==18,'Incomplete GPU check')
        insist((until==2000 and not parent) or (until in (5000,10000) and parent and Path(parent).parent.parent==out.parent),'Unexpected formal step')
    else:insist(phase in ('smoke','replay') and until<=2001,'Invalid smoke')
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--write']) and os.environ['CUDA_VISIBLE_DEVICES']==''
    gate=decide()
    if '--write' in sys.argv:save(RECEIPT,gate)
    print('INPUTS',ready('CPU'),gate['status'])
