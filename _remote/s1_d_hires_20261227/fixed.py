"""Continue the unchanged, pinned D model. All mutable products live in a new job."""
import os,time,sys,json,hashlib,subprocess,shutil,math
from pathlib import Path
A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
BASE=A.parent/'s1_surface_20261226'
G=W/A.name
D=W/BASE.name/'D'
R=D/'runtime'
SCALE=W/'s1_d_scale_20261227'
START=G/'sources/complete_010000.pt'
CONTROL=G/'sources/complete_015000.pt'
REFERENCE='299828f2e8a065087772c71a56d7d445286d2d227a1e056231bd4983c5c35bbd'
PIN='aee512a95d8beb7e08c655ffdf17045a2dd9748b9f49a56624063f6afeebb958'
BUILD='cc0c56660dee0375c2b7d5ada99b0dc6859eb0ceaac8b2fc36691eb89b3374e0'
TRAIN='2e383fc1607911374c7ebd74f38a81adc0e88fe9b408b42c64ba7b2bdca9b4a7'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
P=Path('/root/autodl-tmp/envs/hyporender-cpu/bin/python')
LOCK=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
CLOUD=Path('/cloud/cloud-s3fs')
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as t:
        for chunk in iter(lambda:t.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp'+str(os.getpid()))
    t.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n');os.replace(t,p)
def boot():return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def mount():
    assert CLOUD.is_mount() and subprocess.check_output(['findmnt','-n','-o','FSTYPE',str(CLOUD)],text=True).strip()=='fuse.s3fs'
    top=CLOUD/'HypoRender-065-20261219/_wsjob'
    assert top.is_dir()
    return top/A.name
def verify(p,step=None):
    p=Path(p);m=read(p.with_suffix('.pt.json'))
    assert m['status']=='COMPLETE_STATE_SAVED' and m['method']=='SH'
    assert p.stat().st_size==m['bytes'] and sha(p)==m['sha256']
    if step is not None:assert m['step']==step
    return m
def bind():
    assert __debug__ and sha(D/'build.json')==BUILD and sha(R/'code/train.py')==TRAIN
    r=read(SCALE/'10k/job/complete.json')
    assert r['sha256']==verify(START,10000)['sha256']==PIN
    assert read(D/'job/complete.json')['hardware']['build']==BUILD
    control=read(SCALE/'15k/job/complete.json')
    assert control['parent_sha256']==PIN and verify(CONTROL,15000)['sha256']==control['sha256']==REFERENCE
    assert sha(SCALE/'15k/job/formal_SH/steps.jsonl')==control['log']
    for k,h in read(D/'build.json')['files'].items():assert sha(R/k)==h,k
    cfg=read(R/'config_C.json')
    assert (cfg['neg_fov'],cfg['seed'],cfg['position_lr_max_steps'],cfg['opacity_reset_interval'],cfg['densify_until_iter'],cfg['dynamic_densify_until_iter'])==(False,0,30000,3000,15000,15000)
    assert cfg['resolution_scales']==[4] and Path(cfg['source_path'])==R/'inputs'
    return dict(start=str(START),sha256=PIN,config=sha(R/'config_C.json'),protocol=sha(R/'protocol.json'),build=BUILD,training_source=TRAIN,draws=r['draws'])
def loaders(out):
    # Let the dataset code recompute its pose transform but redirect only its scratch file.
    import numpy as np
    src=R/'inputs/transform_matrix.txt'
    dst=out/'transform_matrix.txt'
    old_save,old_load=np.savetxt,np.loadtxt
    def writer(path,*a,**kw):
        if isinstance(path,(str,Path)) and Path(path)==src:
            ret=old_save(dst,*a,**kw)
            x,y=old_load(src),old_load(dst)
            delta=float(abs(x-y).max())
            assert delta<1e-9 and np.array_equal(x.astype('f'),y.astype('f'))
            save(out/'transform.json',dict(source=sha(src),export=sha(dst),max_abs=delta,float32_equal=True))
            return ret
        return old_save(path,*a,**kw)
    def reader(path,*a,**kw):
        if isinstance(path,(str,Path)) and Path(path)==src and dst.is_file():path=dst
        return old_load(path,*a,**kw)
    np.savetxt=writer;np.loadtxt=reader
def cache(out):
    for n in ('frozen_training_witnesses.pt','training_confidence.pt'):
        p=out/n;q=SCALE/'10k/job/formal_SH'/n
        assert p.is_file() and not p.is_symlink()
        h=sha(q)
        assert h==sha(p),n
        if not p.samefile(q):
            t=out/(n+'.fixed')
            assert p.stat().st_nlink==1 and q.stat().st_dev==p.stat().st_dev
            os.link(q,t);os.replace(t,p)
        assert p.samefile(q)
def cold(p,link=True):
    # Archive only closed new saves. Never change a live rolling checkpoint.
    p=Path(p);rel=p.relative_to(G);info=verify(p)
    dst=mount()/'states'/info['sha256']/rel
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():
        with p.open('rb') as src,dst.open('xb') as target:shutil.copyfileobj(src,target,4<<20)
    mount()
    assert dst.stat().st_size==info['bytes'] and sha(dst)==info['sha256']
    meta=p.with_suffix('.pt.json')
    remote=dst.with_suffix('.pt.json')
    if not remote.exists():
        with remote.open('xb') as out:out.write(meta.read_bytes())
    assert sha(remote)==sha(meta)
    if link and not p.is_symlink():
        assert p.stat().st_nlink==1 and p.resolve().is_relative_to(G.resolve())
        t=p.with_suffix('.verified')
        if not t.is_symlink():t.symlink_to(dst)
        assert t.resolve()==dst.resolve()
        os.replace(t,p)
    record=dict(sha256=info['sha256'],bytes=info['bytes'],cloud=str(dst),link=p.is_symlink(),step=info['step'])
    save(p.with_suffix('.cloud.json'),record)
    return record
def mod(name,path):
    import importlib.util
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def mem():return shutil.disk_usage(G).free

