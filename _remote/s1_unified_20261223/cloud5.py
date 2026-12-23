"""Archive only complete milestones after switching the instance to CPU mode."""
import subprocess, shutil, os, time
from pathlib import Path
from milestone import D,A,root,h,p,l,g,out,sha,save,read
mount=Path('/cloud/cloud-s3fs')
cloud=mount/'HypoRender-065-20261219'
def assert_mount():
    kind=subprocess.check_output(['findmnt','--target',str(mount),'-n','-o','FSTYPE'],text=True).strip()
    assert kind=='fuse.s3fs' and mount.is_mount() and (cloud/'_wsjob').is_dir()

def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not Path('/dev/nvidia0').exists()
    assert_mount()
    proof=read(g/'confirmed.json')
    a=root/'formal_R/complete_002000.pt'
    for b in [a,p]:l.checkpoint(b)
    assert sha(p)==proof['sha256'] and read(p.with_suffix('.pt.json'))['origin']['sha256']==sha(a)
    base=cloud/'_wsjob'/D.name/h/'r1'/('v5000-'+sha(p)[:16])
    assert not base.is_relative_to(D)
    work=[a,p,D/'ready.json',D/'assembly.json',D/'test065.json',D/'runtime/config_C.json',D/'runtime/protocol.json',
          root/'bind.json',root/'smoke_passed.json',g/'confirmed.json',out/'eval.json',g/'same5/images.json']
    for d in [a.parent,p.parent]:
        work.extend(d/name for name in ('effective_protocol.json','request.json','finished.json','steps.jsonl',
                                    'gradient_audit.jsonl','observed_witnesses.json'))
    work.extend(f.with_suffix('.pt.json') for f in [a,p])
    manifest={str(u.relative_to(D)):dict(sha256=sha(u),bytes=u.stat().st_size) for u in work}
    info=dict(artifacts=manifest,ssd=str(D),cloud=str(base),checkpoint_sha256=sha(p),cpu=h,commit_sha=subprocess.check_output(
        ['git','-C',str(A),'rev-parse','HEAD'],text=True).strip())
    if not (g/'cloud_plan.json').exists(): save(g/'cloud_plan.json',info)
    else:
        before=read(g/'cloud_plan.json')
        assert before['artifacts']==manifest and before['cloud']==str(base)
    for u in work+[g/'cloud_plan.json']:
        assert_mount()
        target=base/u.relative_to(D)
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            with u.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,4<<20)
        assert target.stat().st_size==u.stat().st_size and sha(target)==sha(u),str(target)
        print('OK',u.relative_to(D),u.stat().st_size,flush=True)
    assert_mount()
    save(g/'cloud_verified.json',dict(verified_bytes=sum(r['bytes'] for r in manifest.values()),
        files=len(manifest),at=int(time.time()),plan_sha=sha(g/'cloud_plan.json'),**info))

if __name__=='__main__':run()
