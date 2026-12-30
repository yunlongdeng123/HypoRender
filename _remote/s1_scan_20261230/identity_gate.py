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
    baseline=read(I/'bound.json')
    files=baseline['files'].copy()
    for p,h in files.items():check(p,h)
    for p,b in list(runtime())+list(workers()):
        insist(p.read_bytes()==b,p)
        files[str(p)]=sha(p)
    timing=HERE.parent/'s1_robust_20261230/timing_evidence.json'
    plan=HERE.parent/'s1_robust_20261230/edit_plan.json'
    inputs=R/'base_code/scan_inputs.json'
    audit=read(HERE/'scan_test.json')
    for k,p in dict(original=D/'base_code/editable_models.py',patched=R/'base_code/editable_models.py',
                    render=R/'code/rendering.py',scan_inputs=inputs,source=HERE/'scan_clock.py',
                    test=HERE/'test_scan.py',timing=timing).items():check(p,audit['sha'][k])
    insist(audit['gradient_nonzero']>0 and audit['legacy_front_views']==199 and audit['physical_views']==597,'Clock verification')
    paths=[HERE/x for x in ['identity_gate.py','build_runtime.py','scan_clock.py','scan_test.json','test_scan.py','probe_data.py','outside.py']]
    for p in paths+list(control_sha)+[timing,plan,inputs,J/'data_verified.json',J/'delete_plan.json']:
        files[str(p)]=sha(p)
    return dict(baseline,files=files,steps=10000,diagnostic_only=True,deployment=False,ablation='scan_clock')
@functools.lru_cache(maxsize=1)
def decide():
    proof=pins()
    old=read(I/'admission.json')
    iq.require(old,old,'bound control')
    insist(read(CONTROL/'background_gate.json')['status']=='BLOCK','Control status changed')
    data=read(J/'data_verified.json')
    insist(dict(read(I/'data_verified.json'),script=sha(HERE/'probe_data.py'))==data and data['status']=='PASS_CPU_DATA','Data changed')
    findings=old['findings']+[iq.issue('BACKGROUND_HOLD','info','Isolated timing diagnostic only. Deployment blocked. No 25K continuation.')]
    bindings=dict(old['bindings'],inputs=iq.digest(proof['files']),projection=sha(HERE/'scan_test.json'),code=sha(Path(__file__)))
    return iq.decide(old['scene']+'/scan-clock-diagnostic',bindings,findings)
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
