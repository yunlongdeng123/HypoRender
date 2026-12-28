"""Replace only redundant, closed scratch states by links after rechecking both hashes."""
from archive import *
def run(attempt):
    assert attempt in ['init/r1','coord/trials/z1']
    root=J/attempt
    assert read(root/'job/complete.json')['training_updates']==5000
    v=read(root/'archive.json')
    pin=sha(root/'archive.json')
    assert v['sha256']==read(root/'job/complete.json')['sha256']
    rows={}
    for key,metadata in v['files'].items():
        p=J/key
        if not key.endswith('.pt') or 'data' not in metadata:continue
        sub=p.relative_to(root/'job')
        if sub.parts[0] in ('formal_R','formal_SH') and p.name.startswith('complete_'):continue
        assert sub.parts[0] in ('test_R','test_SH','replay') or p.name.startswith(('restore_probe_complete','step_'))
        assert Path(metadata['data']['path']).is_relative_to(disk())
        if p.is_symlink():assert p.resolve()==Path(metadata['data']['path'])
        else:assert p.resolve()==p and p.stat().st_nlink==1
        r=archive(p,True)
        assert r['data']==metadata['data'] and r['link'] and sha(p)==r['data']['sha256']
        rows[key]=r
    assert sha(root/'archive.json')==pin
    save(root/'closed_links.json',dict(archive=pin,links=rows,freed=sum(v['data']['bytes'] for v in rows.values()),free=shutil.disk_usage(J).free))
    print(attempt,'closed',len(rows),shutil.disk_usage(J).free)
if __name__=='__main__':run(sys.argv[1])

