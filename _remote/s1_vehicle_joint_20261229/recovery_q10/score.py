"""Execute the frozen Q10 scorers. Only result paths and derived figure paths are redirected to independent recovery directories."""
from pathlib import Path
import os,sys,hashlib,json,shutil,subprocess
D=Path(__file__).resolve().parent
B=D.parent
J=Path('/root/autodl-tmp/_wsjob')/B.name
Y=J/D.name
assert __debug__ and len(sys.argv)==2 and os.environ['CUDA_VISIBLE_DEVICES']=='' and B.name=='s1_vehicle_joint_20261229'
assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','/cloud/cloud-s3fs']).strip()==b'fuse.s3fs' and shutil.disk_usage(Y).free>10**10
assert D==B/'recovery_q10' and D.resolve()==D and Y.resolve()==Y
step=sys.argv[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify():
    c=read(Y/'independent_q10.json')
    assert c['source_sha256']==sha(D/'audit.py') and c['status']=='PASS_INDEPENDENT_CPU_AUDIT'
    assert all(sha(J/name)==h for name,h in c['original_files'].items())
    assert c['matched_b0_draws']==10000 and c['formal_checkpoint']=='602e4e9ba8c7aa3a858941fb3ad3d11bf6fc1362ceb95c2c00d2e16565bf275d'
    assert not os.path.lexists(J/'scale_z/10000/receipt.json')
    return c
c=verify()
spec={
'stage_geometry':('c2673d5400d3f9948ee4e3511b16879e49250aa28cd0ab192ff74ddff3196358','stage_geometry_Q10.json',[("p=B/f'stage_geometry_","p=REC/f'stage_geometry_",1)]),
'rescue_road':('075dee1e5817a1e0256f0b665eb077fe85124655a2aa3d29d50e430164b97fe4','rescue_road_Q10.json',[("stage=B/f'stage_geometry_","stage=REC/f'stage_geometry_",1),("dest=B/f'rescue_road_","dest=REC/f'rescue_road_",1),("J/'figures'","REC_JOB/'figures'",1)]),
'eval_lr':('9559af6b97cb3a179a8bcd903bf42518d07bc87008e2fcd6b37d0671654bfae4','quality_lr_Q10.json',[("dst=B/('quality_lr.json'","dst=REC/('quality_lr.json'",1),("J/'figures'","REC_JOB/'figures'",1)]),
'whole':('22467b8565aeb86b7b8b766ef88ca94cf5ed1dc3ff3e75d4fd220c5a80297e6a','whole_Q10.json',[("p=B/f'whole_","p=REC/f'whole_",1)]),
'overlap':('455be515380d22446c0c64363708415e4acc4f88b67d21393a40ef51d63b847a','overlap_Q10.json',[("quality=read(B/('quality_lr.json'","quality=read(REC/('quality_lr.json'",1),("save(B/f'overlap_","save(REC/f'overlap_",1),("J/'figures'","REC_JOB/'figures'",2)])
}
pin,dest,changes=spec[step]
path=B/(step+'.py')
assert sha(path)==pin
out=D/dest
assert not os.path.lexists(out) and not os.path.lexists(out.with_suffix('.tmp'))
if step=='overlap':
    assert read(B/'screen_Q10.json')['checkpoint']==c['formal_checkpoint']
    assert read(B/'tail_actor_Q10.json')['checkpoint']==c['formal_checkpoint']
src=path.read_text()
for old,new,n in changes:
    assert src.count(old)==n,old
    src=src.replace(old,new)
assert 'assert ' in src
sys.path.insert(0,str(B))
sys.argv=[str(path),'Q10']
ns=dict(__name__='__main__',__file__=str(path),REC=D,REC_JOB=Y)
exec(compile(src,str(path),'exec'),ns)
assert verify()==c and out.is_file()
audit=dict(source=str(path),original_sha256=pin,routed_source_sha256=hashlib.sha256(src.encode()).hexdigest(),path_changes=changes,
    output=dest,output_sha256=sha(out),wrapper_sha256=sha(Path(__file__).resolve()),optimizer_updates=0,device='cpu',manifest_sha256=c['manifest_sha256'])
with (Y/(step+'.json')).open('x') as f:json.dump(audit,f,indent=2)
print('Q10 RECOVERY',step,sha(out),flush=True)

