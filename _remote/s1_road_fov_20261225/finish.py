"""No-GPU scoring and independent archived copies. Never write to a live training path."""
from isolate import *
import time,concurrent.futures,collections
def check_mount():
    m=Path('/cloud/cloud-s3fs')
    assert m.is_mount() and subprocess.check_output(['findmnt','-n','-o','FSTYPE',str(m)],text=True).strip()=='fuse.s3fs'
    dest=m/'HypoRender-065-20261219/_wsjob'
    assert dest.is_dir()
    return dest

def archive(name,receipt):
    root,r=setup(name)
    job=root/'job'
    dest=check_mount()/D.name/name/receipt['sha256']
    a=job/'formal_R/complete_002000.pt'
    b=job/'formal_SH/complete_005000.pt'
    L.checkpoint(a);L.checkpoint(b)
    assert sha(b)==receipt['sha256'] and sha(a)==read(b.with_suffix('.pt.json'))['origin']['sha256']
    files=[a,b,job/'complete.json',job/'identity.json',job/'passed.json',job/'holdout/manifest.json',
           root/'build.json',root/'release.json',r/'config_C.json',r/'protocol.json']
    for f in (a,b):
        files.append(f.with_suffix('.pt.json'))
        for x in ('finished.json','request.json','effective_protocol.json','gradient_audit.jsonl','steps.jsonl','observed_witnesses.json'):
            files.append(f.parent/x)
    for x in read(root/'build.json')['changed_source']:files.append(r/x)
    manifest={str(f.relative_to(root)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files}
    for f in files:
        check_mount()
        path=f.relative_to(root)
        target=dest/path
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            with f.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,4<<20)
        assert target.stat().st_size==f.stat().st_size and sha(target)==manifest[str(path)]['sha256']
    check_mount()
    save(root/'archived.json',dict(dir=str(dest),files=manifest,total=sum(v['bytes'] for v in manifest.values())))
    print('cloud verified',len(files),flush=True)

def score(name,arm):
    root,r=setup(name)
    out=root/('score_'+arm)
    with (root/('score_'+arm+'.log')).open('a') as log:
        subprocess.run([L.CPU,'-Bu',A/'score.py',root/'job/holdout'/arm,out],stdout=log,stderr=subprocess.STDOUT,check=True)
    q=read(out/'summary.json')
    assert q['views']==117 and q['times']==39
    print('scored',arm,q['visual']['all']['lpips'],flush=True)
def run(name):
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not Path('/dev/nvidia0').exists()
    root,r=setup(name)
    job=root/'job'
    receipt=read(job/'complete.json')
    release=read(root/'release.json')
    assert sha(job/'complete.json')==release['worker'] and release['boot']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert sha(job/'holdout/manifest.json')==receipt['evaluation']['sha256']
    assert int((root/'worker.exit').read_text())==0
    folders=['pred']+(['swap'] if name=='fov' else [])
    for row in read(job/'holdout/manifest.json')['views']:
        for k in folders:
            record=row['output' if k=='pred' else k]
            assert sha(job/'holdout'/k/record['file'])==record['sha256']
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(archive,name,receipt)]+[pool.submit(score,name,k) for k in folders]
        for f in futures:f.result()
    if name!='fov':
        assert receipt['draws']==read(W/'s1_ablate_20261223/fov/job/complete.json')['draws']
    extra=read(root/'build.json')
    result=dict(run=receipt,release=release,archive=read(root/'archived.json'),config=extra['changed_config'],
        code=extra['changed_source'],cpu_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        scores={k:sha(root/('score_'+k)/'summary.json') for k in folders})
    save(root/'result.json',result)

if __name__=='__main__':run(sys.argv[1])
