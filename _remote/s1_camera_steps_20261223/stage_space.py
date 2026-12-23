"""After a phase closes, share only fixed input caches with the completed readout run.
Never share checkpoints, models, RNG states, optimizers, rolling files or open outputs."""
from isolate import *
import worker
original=L.train
def train(job,tag,*args,**kwargs):
    out=original(job,tag,*args,**kwargs)
    assert job==D/'pose/job'
    assert (job/tag/'finished.json').is_file()
    assert read(D/'readout/result.json')['run']['training_updates']==5000
    rec=[]
    for key in ['training_confidence.pt','frozen_training_witnesses.pt']:
        src=D/'readout/job/test_R'/key
        p=job/tag/key
        h=sha(src)
        assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(job.resolve())
        assert h==sha(p) and h in {z['sha'] for z in read(D/'readout/shared_cache.json')['retained']}
        if not p.samefile(src):
            assert p.stat().st_nlink==1 and p.stat().st_dev==src.stat().st_dev
            tmp=p.with_suffix('.same')
            os.link(src,tmp)
            os.replace(tmp,p)
        assert sha(p)==h and p.samefile(src)
        rec.append(dict(tag=tag,name=key,sha256=h,bytes=p.stat().st_size))
    save(job/(tag+'-immutable.json'),rec)
    return out
if __name__=='__main__':
    assert sys.argv[1:]==['pose']
    assert sha(A/'stage_space.py')==read(D/'pose/wrapper.json')['sha256']
    L.train=train
    worker.run('pose')
