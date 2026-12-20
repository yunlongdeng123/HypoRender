"""Remote SSD to verified versioned objects within the mounted project. Never prune source files."""
from pathlib import Path
from worker import H,F,Q,E,R,BASE_SHA,KEY,job,sha,checked,read,write
import argparse,fcntl,os,subprocess as sp,sys,shutil,time,traceback,json,uuid,hashlib

MOUNT=Path('/cloud/cloud-s3fs')
PROJECT=MOUNT/'HypoRender-065-20261219'
CLOUD=PROJECT/'_wsjob'/E.name/'verified'
LOCAL=E/'archive_receipts'
ROOT=E.parent
STEPS=[5000,10000,20000,30000,35000]

def mount():
    # Refuse an unmounted local directory, even if a directory with the same name exists.
    if sp.check_output(['findmnt','-rn','-T',str(MOUNT),'-o','TARGET,FSTYPE'],text=True).strip()!='/cloud/cloud-s3fs fuse.s3fs':
        raise RuntimeError('Missing project object store')
    assert PROJECT.is_dir() and PROJECT.resolve()==PROJECT

def put(src,dst):
    assert src.is_file() and src.resolve().is_relative_to(ROOT) and dst.is_relative_to(CLOUD)
    meta={'path':str(dst),'bytes':src.stat().st_size,'sha256':sha(src),'source':str(src)}
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():raise FileExistsError(dst)
    with src.open('rb') as a, dst.open('wb') as b:
        shutil.copyfileobj(a,b,4<<20)
    assert dst.stat().st_size==meta['bytes'] and sha(dst)==meta['sha256']
    return meta

def verify_copy(receipt):
    mount()
    for entry in receipt['files']:
        target=Path(entry['path'])
        assert target.is_relative_to(CLOUD) and target.stat().st_size==entry['bytes']
        assert sha(target)==entry['sha256']

def publish(key,paths,metadata):
    mount()
    record=LOCAL/(key+'.json')
    if record.exists():
        before=read(record)
        assert before['binding']==KEY and before['metadata']==metadata
        return
    version=key+'-'+uuid.uuid4().hex
    target=CLOUD/key/version
    items=[]
    for i,src in enumerate(dict.fromkeys(paths)):
        if not i%8:mount()
        items.append(put(src,target/src.relative_to(ROOT)))
    manifest=dict(binding=KEY,metadata=metadata,version=version,files=items,version_path=str(target),
        verified_bytes=sum(x['bytes'] for x in items),checked_at=time.time())
    pending=LOCAL/(version+'.verified')
    write(pending,manifest)
    mount()
    audit=put(pending,target/'verified.json')
    assert read(target/'verified.json')==manifest
    write(record,dict(**manifest,receipt=audit))
    print('ARCHIVED',key,manifest['verified_bytes'],audit['sha256'],flush=True)

def archive_ck(path,step):
    meta=read(str(checked(path))+'.json')
    assert meta['step']==step and meta['method']=='SH'
    if step==5000:assert meta['sha256']==BASE_SHA
    files=[path,Path(str(path)+'.json'),path.parent/'effective_protocol.json',path.parent/'loaded_protocol.json',
        R/'protocol.json',R/'manifest.json',R/'config_C.json',F/'periodic_train.py',F/'smoke_passed.json',
        Q/'core/spec.py',Q/'launch.py',E/'worker.py',E/'queue35.py',H/'extension_smoke_passed.json']
    if step>5000:files.append(path.parent/'continuation.json')
    if step==35000:files.extend([H/'formal.json',H/'segments.json',path.parent/'finished.json'])
    publish(f'step_{step:06}',files,dict(step=step,checkpoint=meta['sha256'],schema='s1.person31.articulated.v1',
        training_root=str(Q),restore='Stage to versioned SSD attempt with sidecar, check digest and binding before restoring.',
        training_prefix=BASE_SHA,seed=0,python=sys.executable))

def source(step):
    if step==5000:return F/'sh_5k/complete_005000.pt'
    if step==35000:return Path(read(H/'formal.json')['checkpoint']) if (H/'formal.json').is_file() else None
    for ck in sorted(H.glob('formal_*/complete_%06d.pt'%step)):
        if Path(str(ck)+'.json').exists():return ck
    return None

def loop():
    while True:
        for step in STEPS:
            if (LOCAL/f'step_{step:06}.json').exists():continue
            path=source(step)
            if path:archive_ck(path,step)
        if all((LOCAL/f'step_{s:06}.json').exists() for s in STEPS):return
        time.sleep(80)

def results():
    r=E/'native35_v4'
    for stage in ('four','clip','full'):
        base=r/stage
        m=read(base/'manifest.json')
        ck=read(r/(stage+'_checked.json'))
        assert ck['manifest']==sha(base/'manifest.json') and ck['checkpoint']==read(H/'formal.json')['sha256']
        files=[base/'manifest.json',base/'checks.json',base/'binding.json',r/(stage+'_checked.json'),E/'physics/pair.json',
               E/'physics/verification.json',r/'body35.json',*sorted((E/'renderer').glob('*.py'))]
        for row in m['rows']:
            for v in row['views'].values():
                src=base/v['path']
                assert src.is_relative_to(base) and sha(src)==v['sha256']
                files.append(src)
        publish('native_'+stage,files,ck)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--mode',choices=('watch','results','verify'),default='watch')
    opt=arg.parse_args()
    LOCAL.mkdir(exist_ok=True)
    assert __debug__ and job.verify()==KEY
    with (LOCAL/(opt.mode+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if opt.mode=='verify':
            for p in sorted(LOCAL.glob('*.json')):
                meta=read(p)
                assert sha(Path(meta['receipt']['path']))==meta['receipt']['sha256']
                verify_copy(meta)
                print('READBACK',p.stem,meta['verified_bytes'],flush=True)
        else:
            for attempt in range(8):
                try:
                    if opt.mode=='watch':loop()
                    else:results()
                    print('COMPLETE',opt.mode,time.time(),flush=True)
                    break
                except Exception:
                    traceback.print_exc()
                    if attempt==7:raise
                    time.sleep(120)
