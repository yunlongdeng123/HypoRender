"""Re-read every milestone and store enough metadata to locate and verify an exact restart."""
from fixed import *
def archive(n,run):
    job=G/n/'job'
    complete=read(job/'complete.json')
    assert run['checkpoints'][n]==sha(job/'complete.json')
    p=Path(complete['checkpoint']);assert p.parent==job/'formal_SH'
    m=verify(p,complete['training_updates'])
    assert m['sha256']==complete['sha256']
    if p.is_symlink():
        receipt=read(p.with_suffix('.cloud.json'))
        assert receipt['cloud']==str(p.resolve()) and p.resolve().is_relative_to(mount())
    else:receipt=cold(p,False)
    assert sha(receipt['cloud'])==m['sha256']
    meta=[job/'holdout/manifest.json',job/'complete.json',G/'identity.json',G/'release.json',G/'completed.json',
            G/'engineering/passed.json',A/'records/preflight.json',D/'build.json',R/'config_C.json',R/'protocol.json']
    folder=p.parent
    meta.extend(folder/k for k in ('steps.jsonl','gradient_audit.jsonl','observed_witnesses.json','effective_protocol.json',
                'transform.json','roundtrip.json','finished.json','verified.json','confidence_receipt.json'))
    meta.extend(sorted((folder/'reset').glob('*.json')))
    target=mount()/'resume'/m['sha256']/n
    items={}
    for f in meta:
        assert f.stat().st_size<60000000
        path=(f.relative_to(W) if f.is_relative_to(W) else f.relative_to(A.parent))
        dst=target/path
        mount()
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            with f.open('rb') as src,dst.open('xb') as out:shutil.copyfileobj(src,out,4<<20)
        assert sha(f)==sha(dst) and f.stat().st_size==dst.stat().st_size
        items[str(path)]=dict(bytes=f.stat().st_size,sha256=sha(f))
    q=dict(checkpoint=receipt,resume_metadata=str(target),files=items)
    save(G/n/'archive.json',q)
    print('verified',n,len(items),m['sha256'],flush=True)
    return q
def run():
    assert not Path('/dev/nvidia0').exists()
    release=read(G/'release.json')
    q=read(G/'completed.json')
    assert release['identity']==q['gpu'] and release['proof']==sha(G/'completed.json') and boot()!=q['gpu']['boot']
    assert bind()==read(A/'records/preflight.json')['bind']
    result={k:archive(k,q) for k in ('10k','15k')}
    save(A/'records/archive.json',dict(archives=result,proof=q,release=release,boot=boot(),source=sha(__file__)))
if __name__=='__main__':run()
