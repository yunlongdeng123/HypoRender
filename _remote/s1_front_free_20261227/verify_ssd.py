"""Non-destructive fallback when the remote US3 mount is unavailable."""
from fixed import *
def run():
    assert not Path('/dev/nvidia0').exists() and not CLOUD.is_mount()
    q=read(G/'completed.json');rel=read(G/'release.json')
    assert rel['proof']==sha(G/'completed.json') and rel['identity']==q['gpu'] and not rel['active']
    assert boot()!=q['gpu']['boot'] and bind()==read(A/'records/preflight.json')['bind']
    assert q['updates']==5000 and q['recovery']['optimizer_updates']==0
    assert q['recovery']['source']==sha(A/'recover.py')
    for k in ('recovery','controller'):assert int((G/(k+'.exit')).read_text())==0
    j=G/'F10/job';d=read(j/'complete.json')
    assert sha(j/'complete.json')==q['checkpoints']['F10'] and d['parent_sha256']==PIN
    assert d['evaluation']['sha256']==sha(j/'holdout/manifest.json')
    h=read(j/'holdout/manifest.json')
    assert len(h['views'])==117 and h['checkpoint']==d['sha256'] and not h['smoke']
    for v in h['views']:
        assert v['held'] and v['raw']%5==4
        assert sha(j/'holdout/pred'/v['output']['file'])==v['output']['sha256']
    def checkpoint(path,s):
        assert path.exists() and not path.is_symlink() and path.is_relative_to(j)
        m=verify(path,s)
        return dict(path=str(path),bytes=m['bytes'],step=s,sha256=m['sha256'],cloud=None)
    p=Path(d['checkpoint'])
    final=checkpoint(p,10000)
    assert final['sha256']==d['sha256']
    roll=checkpoint(p.parent/'rolling/step_009000.pt',9000)
    r=dict(archives={'F10':dict(checkpoint=final,rolling=roll,images=len(h['views']))},proof=q,release=rel,boot=boot(),
           source=sha(__file__),utc_epoch=time.time(),status='SSD_VERIFIED_CLOUD_PENDING',cloud_verified=False,
           cloud_error='s3fs EIO on rolling copy. Two no-GPU boots without fuse.s3fs. US3 attach returned 8433.',
           attach_request_ids=['9f944025-4865-42e9-82d4-80c21eb844c9','43190109-dd56-4c31-9a9a-29682cb0a3bd'],
           free_bytes=mem(),retry='archive.py after verifying fuse.s3fs')
    for k in ['ssd','archive']:
        path=A/'records'/(k+'.json')
        if not path.exists():save(path,r)
        else:assert read(path)['archives']==r['archives']
    print(r['archives'],r['status'])
if __name__=='__main__':run()
