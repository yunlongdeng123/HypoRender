"""Isolated S10 scan-anchor ablation. Share the immutable I10 data, never its run directories."""
from pathlib import Path
import os,sys,json,hashlib,shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import scan_clock
W=Path('/root/autodl-tmp/_wsjob')
CONTROL=HERE.parent/'s1_identity_20261230'
OLD=HERE.parent/'s1_vehicle_full_20261230'
I=W/CONTROL.name; F=W/OLD.name; J=W/HERE.name
D=I/'runtime';R=J/'runtime';S=I/'seeds';M=I/'masks'
CAMS=scan_clock.CAMS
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
control_sha={I/'bound.json':'f2ba4dafa86020c9581d48673ff3c37fa0c0d454226512a5121f1cdc3e90349a',
 I/'admission.json':'73dc7be5bf6e9ea8c0127ee2d1d89c904c28774270b261b500cc302347ebfec4',
 I/'REVIEW_HOLD.json':'c7fe6b0bab48d6131ceaa90a794227845dc1828916db0ff41191126bf3583ff7',
 CONTROL/'background_gate.json':'6c06d559681c6c2b4239a79534f29530373ac0690ef7116cbd60aac1ddb011ae',
 CONTROL/'deletion_check.py':'8bab2535be56c5ba986ff88585bf5947ae8e42957356caa3e215017f95270a79',
 CONTROL/'handoff_cpu.py':'bc11a48bba7c27e78d6815a3d986ab9804660b6d942d0ef2f016877f259bc274'}
links={J/'masks':M,J/'seeds':S,R/'cache':D/'cache',R/'inputs':D/'inputs',R/'labels':D/'labels'}
def workers():
    for name in ['child597','check_steps','sequence','render_new','handoff_cpu','deletion_check','pixel_audit']:
        f=CONTROL/(name+'.py')
        source=f.read_text()
        if name=='deletion_check':
            source=one(source,"Path(__file__).resolve().parent/'mask_quality.json'","Path(__file__).resolve().parent.parent/'s1_identity_20261230/mask_quality.json'")
        if name=='pixel_audit':
            source=one(source,'        self.rows[key]=report',
                "        from outside import measure\n        report['outside']=measure(cam,pkg,lab,rgb,row)\n        self.rows[key]=report")
        if name=='child597':
            source=one(source,' fx.loaders(out)',""" source=Path(read(R/'config_C.json')['source_path'])
 assert source==(R/'inputs').resolve()
 fx.R=source.parent
 try:fx.loaders(out)
 finally:fx.R=R""")
            source=one(source,'    cams=scene.getTrainCameras()',"""    assert hasattr(b.bank,'_scan_offset') and len(b.bank._scan_offset)==199
    assert len(b.bank._scan_time)==199 and b.bank.residual.shape[:2]==(199,16)
    cams=scene.getTrainCameras()
    assert sum(int(bool(c.legacy_front)) for c in cams)==199""")
        compile(source,str(f),'exec')
        yield HERE/f.name,source.encode()
def runtime():
    for k in ['base_code','code','engine','evidence']:
        for p in sorted((D/k).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts:continue
            rel=p.relative_to(D);data=p.read_bytes()
            if str(rel)=='base_code/editable_models.py':data=scan_clock.patch(data.decode()).encode()
            if str(rel)=='code/rendering.py':data=scan_clock.patch_rendering(data.decode()).encode()
            if p.suffix=='.py':compile(data,str(p),'exec')
            yield R/rel,data
    for k in ['config_C.json','views.json']:yield R/k,(D/k).read_bytes()
    yield J/'rgb/verified.json',(I/'rgb/verified.json').read_bytes()
    desc=read(D/'protocol.json')
    desc['clock_ablation']=dict(anchor='azimuth scan to centre exposure',native_front='raw',scope='diagnostic_only',stop=10000,
         snapshot=sha(I/'bound.json'),clock_inputs=hashlib.sha256(scan_clock.payload()).hexdigest())
    yield R/'protocol.json',(json.dumps(desc,sort_keys=True,separators=(',',':'))+'\n').encode()
def configure():
    space()
    assert not any((J/q).exists() for q in ['bound.json','admission.json','STOP_AT_10000.json'])
    for p,h in control_sha.items():assert sha(p)==h,p
    for p,q in links.items():
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():p.symlink_to(q,target_is_directory=True)
        assert p.is_symlink() and p.resolve()==q
    for p,b in list(workers())+list(runtime()):put(p,b)
    print('scan',scan_clock.prepare(R/'base_code'))
    assert (D/'protocol.json').read_bytes()!=(R/'protocol.json').read_bytes()
    print('read-only control',I,'isolated runtime',R)
if __name__=='__main__':configure()
