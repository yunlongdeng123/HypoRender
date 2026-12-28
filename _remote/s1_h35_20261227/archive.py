"""Archive immutable snapshots and metadata only. A verified link can replace a closed engineering copy."""
from pathlib import Path
import sys, os, subprocess, hashlib, json, shutil,time
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'s1_d_hires_20261227'))
from fixed import W,read,save,sha,mount,boot
J=W/A.name
def disk():
    return mount().parent/A.name
def put(src,dst):
    assert src.is_file()
    size=src.stat().st_size
    h=sha(src)
    for attempt in range(3):
        disk()
        p=dst if attempt==0 else dst.with_name('v'+str(attempt)+'_'+src.name)
        assert p.is_relative_to(disk())
        p.parent.mkdir(exist_ok=True,parents=True)
        try:
            if not p.exists():
                with src.open('rb') as a,p.open('xb') as b:shutil.copyfileobj(a,b,4<<20)
            disk()
            if p.stat().st_size==size and sha(p)==h:return dict(path=str(p),bytes=size,sha256=h)
        except OSError as ex:
            print('retry',ex,flush=True);time.sleep(3)
    raise RuntimeError(src)
def archive(p,canlink=False):
    assert p.is_relative_to(J) and p.name.endswith('.pt')
    meta=p.with_suffix('.pt.json')
    info=read(meta)
    assert info['status']=='COMPLETE_STATE_SAVED' and p.stat().st_size==info['bytes'] and sha(p)==info['sha256']
    root=disk()/'states'/info['sha256']
    s=put(p,root/p.relative_to(J))
    d=Path(s['path'])
    assert s['sha256']==info['sha256']
    q=put(meta,d.with_suffix('.pt.json'))
    if canlink and not p.is_symlink():
        assert p.stat().st_nlink==1 and p.resolve().is_relative_to(J.resolve()) and d.is_relative_to(disk())
        t=p.with_suffix('.verified')
        if not t.is_symlink():t.symlink_to(d)
        assert t.resolve()==d.resolve() and sha(p)==s['sha256']
        os.replace(t,p)
    result=dict(data=s,meta=q,link=p.is_symlink(),step=info['step'])
    save(p.with_suffix('.cloud.json'),result)
    return result
def close(tag):
    root=J/'scale'/tag
    receipt=read(root/'receipt.json')
    eng=tag in ['smoke','replay']
    train=root/'run'
    if eng:
        assert read(J/'scale/smoke_passed.json')[tag]==sha(root/'receipt.json')
    else:
        assert read(J/'eval'/tag/'manifest.json')['checkpoint']==receipt['sha256']
    main=train/f"complete_{receipt['step']:06d}.pt"
    assert read(main.with_suffix('.pt.json'))['sha256']==receipt['sha256']
    files=[main,*[q for q in sorted(train.glob('complete_*.pt')) if q!=main],train/'restore_probe_complete.pt',*sorted(train.glob('rolling/step_*.pt'))]
    reports={}
    for q in files:
        reports[str(q.relative_to(J))]=archive(q,eng or q!=main)
        print('archived',q,shutil.disk_usage(J).free,flush=True)
    sdir=disk()/'meta'/receipt['sha256']
    sources=[root/'receipt.json',A/'scale/continue35.py',A/'scale/cpu.json',J/'scale/smoke_passed.json',*[train/z for z in ['steps.jsonl','roundtrip.json','finished.json','effective_protocol.json','transform.json','confidence_receipt.json']]]
    if tag!='smoke':sources.extend([root/'evaluation/result.json',J/'eval'/tag/'manifest.json'])
    for p in sources:
        rel=p.relative_to(J) if p.is_relative_to(J) else p.relative_to(A.parent)
        reports[str(rel)]=put(p,sdir/rel)
    save(root/'archive.json',dict(source=sha(__file__),tag=tag,files=reports,boot=boot(),free=shutil.disk_usage(J).free))
if __name__=='__main__':
    for k in sys.argv[1:]:close(k)
