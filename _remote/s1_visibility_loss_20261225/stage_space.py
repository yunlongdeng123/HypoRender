"""Use measured stage sizes. Share closed, identical fixed inputs only, never a checkpoint."""
from isolate import *
import worker,inspect,source_transform
# Prior 5K run after fixed-cache sharing required under 4.4 GiB.
# Additional room per stage allows for transient cache copies and rolling saves.
floor={'test_R':6.2,'replay':4.9,'test_SH':4.4,'formal_R':3.8,'formal_SH':3.2}
src=inspect.getsource(L.train)
assert src.count('free<8*2**30')==1
ns={}
exec(src.replace('free<8*2**30','free<floor[tag]*2**30'),L.__dict__,ns)
L.floor=floor
original=ns['train']

def train(job,tag,*args,**kwargs):
    assert job==D/'road/job'
    out=original(job,tag,*args,**kwargs)
    assert (job/tag/'finished.json').is_file()
    source=W/'s1_camera_steps_20261223/readout'
    assert read(source/'result.json')['run']['training_updates']==5000
    rec=[]
    for key in ['training_confidence.pt','frozen_training_witnesses.pt']:
        anchor=source/'job/test_R'/key
        p=job/tag/key
        h=sha(anchor)
        assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(job.resolve())
        assert h==sha(p) and h in {z['sha'] for z in read(source/'shared_cache.json')['retained']}
        if not p.samefile(anchor):
            assert p.stat().st_nlink==1 and p.stat().st_dev==anchor.stat().st_dev
            tmp=p.with_suffix('.same')
            os.link(anchor,tmp)
            os.replace(tmp,p)
        assert p.samefile(anchor)
        rec.append(dict(tag=tag,name=key,sha256=h,bytes=p.stat().st_size))
    save(job/(tag+'-immutable.json'),dict(entries=rec,free=shutil.disk_usage(D).free))
    source_transform.reset('road',tag)
    return out

if __name__=='__main__':
    assert sys.argv[1:]==['road']
    L.train=train
    worker.run('road')
