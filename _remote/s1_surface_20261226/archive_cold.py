"""Cold storage only for new, closed engineering products. Live training stays on SSD."""
from isolate import *
from finish import check_mount
def copy_once(root,p,base):
    rel=p.relative_to(root)
    assert p.suffix=='.pt' and p.with_suffix('.pt.json').exists()
    q=read(p.with_suffix('.pt.json'))
    assert q['bytes']==p.stat().st_size and sha(p)==q['sha256']
    dst=base/q['sha256']/rel
    check_mount()
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True,parents=True)
        with p.open('rb') as source,dst.open('xb') as dest:shutil.copyfileobj(source,dest,4<<20)
    assert dst.stat().st_size==q['bytes'] and sha(dst)==q['sha256']
    check_mount()
    if not p.is_symlink():
        assert p.resolve().is_relative_to(root.resolve()) and p.stat().st_nlink==1
        link=p.with_suffix('.verified-link')
        if not link.is_symlink():link.symlink_to(dst)
        assert link.resolve()==dst.resolve()
        os.replace(link,p)
    assert p.resolve()==dst.resolve()
    return dict(path=str(dst),bytes=q['bytes'],sha256=q['sha256'])
def archive(job,gate):
    assert job==D/'D/job' and read(job/'passed.json')==gate
    assert gate['cuda']>=600 and gate['evaluation']['views']==18
    dest=check_mount()/D.name/'closed-smoke'
    out={}
    for tag in ('test_R','replay','test_SH'):
        assert (job/tag/'finished.json').is_file()
        for p in sorted((job/tag).rglob('*.pt')):
            if p.name in ('training_confidence.pt','frozen_training_witnesses.pt'):continue
            out[str(p.relative_to(job))]=copy_once(job,p,dest)
    save(job.parent/'cold.json',dict(files=out,bytes=sum(x['bytes'] for x in out.values())))
    print('Smoke archived',len(out),shutil.disk_usage(D).free,flush=True)
def close_intermediate(name):
    assert name in ('C','D','E')
    root=D/name;job=root/'job'
    assert read(job/'complete.json')['training_updates']==5000
    dest=check_mount()/D.name/'closed-stages'/name
    out={}
    for tag in ('formal_R','formal_SH'):
        for p in sorted((job/tag/'rolling').glob('step_*.pt'))+[job/tag/'restore_probe_complete.pt']:
            if p.is_file():out[str(p.relative_to(job))]=copy_once(job,p,dest)
    save(root/'cold_formal.json',dict(files=out,bytes=sum(x['bytes'] for x in out.values())))
    print('Archived closed intermediate states',name,len(out),shutil.disk_usage(D).free,flush=True)
if __name__=='__main__':close_intermediate(sys.argv[1])
