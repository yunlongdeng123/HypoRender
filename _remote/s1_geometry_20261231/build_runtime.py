"""Rebuild G10 exclusively from the sealed S10 worker, data and runtime snapshots."""
import sys,os,json,hashlib,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
W=Path('/root/autodl-tmp/_wsjob')
SCAN=HERE.parent/'s1_scan_20261230'
CONTROL=HERE.parent/'s1_identity_20261230'
OLD=HERE.parent/'s1_vehicle_full_20261230'
I=W/CONTROL.name; F=W/OLD.name; J=W/HERE.name; PRIOR=W/SCAN.name
D=I/'runtime';R=J/'runtime';S=I/'seeds';M=I/'masks'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
ACT=[2,3,4,8,10,11,12,13,14,18,19,20,21,23,24,26]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def put(p,data):
    assert p.resolve()==p and (p.is_relative_to(J) or p.parent==HERE)
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==data,p
    else:
        with p.open('xb') as f:f.write(data)
def save(p,d):put(p,(json.dumps(d,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode())
def one(s,b,c):
    assert s.count(b)==1,b
    return s.replace(b,c)
def space():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert min(shutil.disk_usage(p).free for p in ('/',J))>30e9
control_sha={PRIOR/'bound.json':'4f754b02916ae40aa79577e150c1ce14ab637fe104757e85450b41c657c47170',
 PRIOR/'admission.json':'9fb14d8973c6d116e82d9e3e59de02b01a81e93bd79f8efe277090fd58e8b962',
 PRIOR/'delete_plan.json':'21cdcfc6f0d5dc935550f5aa6efa45c14799364b267811f0d50f0646a5d37edf'}
links={J/'masks':M,J/'seeds':S,R/'cache':D/'cache',R/'inputs':D/'inputs',R/'labels':D/'labels'}
def workers():
    for name in ['child597','check_steps','sequence','render_new','handoff_cpu','deletion_check','pixel_audit','probe_data','outside']:
        f=SCAN/(name+'.py')
        source=f.read_text()
        if name=='child597':
            source=one(source,"    write(out/'rgb_input.json',info)","    import cover_runtime\n    cover_runtime.install(tr)\n    write(out/'rgb_input.json',info)")
        compile(source,str(f),'exec')
        yield HERE/f.name,source.encode()
def runtime(base=False):
    old=PRIOR/'runtime'
    if base:
        updates={}
    else:
        import rolling_build
        updates=dict(rolling_build.runtime())
        assert 'code/rendering.py' in updates
    for k in ['base_code','code','engine','evidence']:
        for p in sorted((old/k).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts:continue
            rel=p.relative_to(old)
            if base and str(rel)=='code/rendering.py':continue
            data=updates.pop(str(rel),p.read_bytes())
            if p.suffix=='.py':compile(data,str(p),'exec')
            yield R/rel,data
    for rel,data in updates.items():
        assert (R/rel).resolve().is_relative_to(R)
        if rel.endswith('.py'):compile(data,rel,'exec')
        yield R/rel,data
    for k in ['config_C.json','views.json']:yield R/k,(old/k).read_bytes()
    yield J/'rgb/verified.json',(PRIOR/'rgb/verified.json').read_bytes()
    yield J/'delete_plan.json',(PRIOR/'delete_plan.json').read_bytes()
    desc=read(old/'protocol.json')
    desc['prior_clock_ablation']=desc.pop('clock_ablation')
    desc['geometry']=dict(readout='sensor column per Gaussian',static='measured geometry support',scope='joint_diagnostic',stop=10000,
         snapshot=sha(PRIOR/'bound.json'),fixed_initial_counts=[495874,672078])
    yield R/'protocol.json',(json.dumps(desc,sort_keys=True,separators=(',',':'))+'\n').encode()
def configure(base):
    space()
    assert not any((J/q).exists() for q in ['bound.json','admission.json','STOP_AT_10000.json'])
    for p,h in control_sha.items():assert sha(p)==h,p
    for p,q in links.items():
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():p.symlink_to(q,target_is_directory=True)
        assert p.is_symlink() and p.resolve()==q
    for p,b in list(workers())+list(runtime(base)):put(p,b)
    print('G10 isolated runtime',R,'base only',base)
if __name__=='__main__':configure('--base' in sys.argv)
