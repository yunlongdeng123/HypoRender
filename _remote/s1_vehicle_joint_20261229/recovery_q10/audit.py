"""Independent Q10 recovery audit. Never creates or amends the original controller receipt, exit code, gate, or cloud archive."""
import os,sys,time,math,json,hashlib,shutil,importlib.util,subprocess,datetime
from pathlib import Path
A=Path(__file__).resolve().parent
B=A.parent
W=Path('/root/autodl-tmp/_wsjob')
J=W/B.name
Y=J/A.name
F=J/'scale_z/10000'
R=F/'run'
S=J/'Q05/job'
H=J/'score/Q10'
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES'] and B.name=='s1_vehicle_joint_20261229'
assert shutil.disk_usage(J).free>10**10 and subprocess.check_output(['findmnt','-n','-o','FSTYPE','/cloud/cloud-s3fs']).strip()==b'fuse.s3fs'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def load_module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(path,obj):
    encoded=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.exists(): assert path.read_bytes()==encoded
    else:
        with path.open('xb') as out: out.write(encoded)
def witness():
    original={'extend.exit':'4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865',
      'extend.log':'e5c68c29d4a0247203ea34f8ce08f4a1bf8e620d6f48d3b77966125e61bba9ec',
      'scale_z/10000/stage.json':'47ce0af5414743edf5e55375ae69d06db419048f46119f61da2aca76c6937cdc',
      'score/Q10/manifest.json':'2ddc5389be7651d85a280fddd60aed250318ceb324849181e321bb7a53bb7ff2'}
    for name,h in original.items():assert sha(J/name)==h,name
    assert (J/'extend.exit').read_text().strip()=='1' and 'RuntimeError: GPU occupied' in (J/'extend.log').read_text()
    assert not os.path.lexists(F/'receipt.json') and not os.path.lexists(F/'archive.json')
    return original
def rows(p):
    with p.open() as f:
        for line in f:
            v=json.loads(line)
            assert math.isfinite(v['loss'])
            yield [v[k] for k in ('step','camera_name','raw','observation_id','pose_timestamp','time_shift')]
def history(j,t):
    return [v for p in [j/t/'job'/a/'steps.jsonl' for a in ('formal_R','formal_SH')]+[j/'scale_z/10000/run/steps.jsonl'] for v in rows(p)]
def main():
    original=witness()
    m=read(F/'stage.json')
    assert m['sha256']=='602e4e9ba8c7aa3a858941fb3ad3d11bf6fc1362ceb95c2c00d2e16565bf275d'
    assert m['parent']==m['pins']['seed']=='cb56fcf3f6a179911137a358af3b45e80ec5ecb7181135896658d3faa720dc4e'
    assert m['controller']==sha(B/'extend/driver.py')=='e4ed68d2a54ce02873741ecd835e01d3c3c97cd03033f4afa600e4432b80e664'
    assert all(sha(p)==h for p,h in m['pins']['files'].items())
    assert m['child_record']==sha(R/'verified_z.json') and all(m[k]==v for k,v in read(R/'verified_z.json').items())
    assert sha(R/'finished.json')==m['proof'] and sha(R/'request_z.json')==m['request']
    assert read(R/'finished.json')['counters']==m['counters'] and m['counters']['optimizer_updates']==10000 and m['counters']['smoke'] is False
    dv=load_module('joint_driver',B/'extend/driver.py')
    assert dv.seal()==m['pins'] and dv.files()==m['pins']['files']
    gate=Path(m['gate_path'])
    assert gate.parent.parent==J/'scale_z/engineering' and sha(gate)==m['gate']
    dv.ENGINE=gate.parent
    g=dv.validate_gate('low',m['pins'],m['hardware'])
    assert g['parent']==m['parent']
    events=dv.verified(F,m,dv.SEED,'low','formal',10000)
    assert len(events)==5000 and m['first']==5001 and m['last']==10000 and m['updates']==5000
    assert max(t['memory_peak_mib'] for t in events)==m['peak']
    assert dv.pass_lr(F,m)==m['lr']
    print('PASS training pins, capacity, LR, replay and exact restoration',flush=True)
    ck={}
    def filecheck(p,want=None):
        md=read(p.with_suffix('.pt.json'))
        assert md['bytes']==p.stat().st_size and md['status']=='COMPLETE_STATE_SAVED'
        assert want is None or md['sha256']==want
        assert md['sha256']==sha(p),p
        ck[str(p.relative_to(J))]={'step':md['step'],'sha256':md['sha256'],'bytes':md['bytes']}
        print('PASS',md['step'],p.name,flush=True)
        return md
    q2=S/'formal_R/complete_002000.pt'; q5=dv.SEED; q10=R/'complete_010000.pt'
    a=filecheck(q2,'602d0fcd2d8f6b56eff058c4e6527065acae85718a67487595cc9729f5ff488a')
    b=filecheck(q5,m['parent'])
    c=filecheck(q10,m['sha256'])
    assert [x['step'] for x in (a,b,c)]==[2000,5000,10000] and c['bytes']==829008519
    assert b['origin']==c['origin'] and b['origin']['sha256']==a['sha256'] and not b['origin']['pretrained_C_parameters_used']
    assert not q10.is_symlink() and str(q10)==m['checkpoint']
    rr=read(R/'roundtrip.json')
    assert rr['equal']['exact'] and not rr['equal']['exclusions'] and rr['parent']==b['sha256']
    for p in dv.snapshots(F,m):
        if p!=q10:filecheck(p,rr['restored'] if p.name=='restore_probe_complete.pt' else None)
    for name,h in rr['cache'].items():assert sha(R/name)==h,name
    ours=history(J,'Q05')
    assert len(ours)==10000 and ours==history(W/'s1_vehicle_lr_20261228','L05')
    assert [v[0] for v in ours]==list(range(1,10001))
    trace=hashlib.sha256()
    for v in ours[5000:]: trace.update(json.dumps([v[0],*v[3:]]).encode()+b'\n')
    assert trace.hexdigest()==m['draws']==m['B0_draws']['reference'] and m['B0_draws']['equal']
    print('PASS 10000 draw records, 6 fields per row',flush=True)
    ev=dv.check_eval(F,m)
    assert ev==original['score/Q10/manifest.json']
    z=load_module('joint_bindings',dv.CAP.with_name('bindings.py'))
    cap=z.verify(H,'10000',full=True)
    assert cap['checkpoint']==m['sha256'] and cap['checkpoint_path']==str(q10) and cap['boot']==m['hardware']['boot']
    assert cap['views']==117 and cap['held']==list(range(4,199,5)) and cap['step']==10000
    assert cap['optimizer_updates']==0 and cap['formal'] and cap['status']=='PASS'
    print('PASS full cold export; views',cap['views'],flush=True)
    assert dv.seal()==m['pins'] and original==witness()
    result={'status':'PASS_INDEPENDENT_CPU_AUDIT','tag':'Q10','scope':'Checkpoint lineage, exact 5K restore record, replay gate, 10K sampling, and every saved cold evaluation file. No replacement of original controller receipt or GPU occupancy check.',
       'source_sha256':sha(__file__),'original_files':original,'original_exit':1,'original_failure':'GPU occupied after cold export',
       'original_receipt_present':False,'original_post_export_hardware_gate_passed':False,'archive_claimed':False,
       'formal_updates':len(ours),'new_optimizer_updates':0,'new_gpu_runs':0,'matched_b0_draws':len(ours),'fields_per_draw':6,'draws_5001_10000':m['draws'],
       'formal_checkpoint':m['sha256'],'states':ck,'roundtrip':rr['equal'],'parent_5000':m['parent'],'training_pins_verified':len(m['pins']['files']),
       'gate':{k:g[k] for k in ['replayed','max_loss_abs','cuda_s','end']},'gate_sha256':m['gate'],'extension_training_cuda_s':m['cuda_s'],
       'manifest_sha256':ev,'result_sha256':cap['evaluation'],'views':cap['views'],'corrected_views':cap['views'],'held_times':len(cap['held']),
       'depth_files':len(cap['depth']),'body_files':len(cap['body']),'ray_files':len(cap['rays']),
       'cold_physical_psnr':cap['physical_psnr'],'composition_mae_480':cap['composition_mae_480'],'delete_a9_480':cap['delete_a9_480']}
    save(Y/'independent_q10.json',result)
    print('PASS',sha(Y/'independent_q10.json'))
if __name__=='__main__':main()

