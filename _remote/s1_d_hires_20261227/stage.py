"""Stage exact low-resolution reference states once from US3 to this task's SSD."""
from fixed import *
def stage():
    mount()
    for step,p,h in ((10000,START,PIN),(15000,CONTROL,REFERENCE)):
        parent=SCALE/f'{step//1000}k/job/formal_SH'/p.name
        meta=parent.with_suffix('.pt.json')
        q=read(meta)
        assert q['step']==step and q['sha256']==h and parent.stat().st_size==q['bytes']
        assert not parent.is_symlink() or parent.resolve().is_relative_to(mount().parent)
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            assert mem()>12000000000
            part=p.with_suffix('.part'+str(os.getpid()))
            with parent.open('rb') as f,part.open('xb') as dst:
                shutil.copyfileobj(f,dst,4<<20)
            assert sha(part)==h
            os.rename(part,p)
        dest=p.with_suffix('.pt.json')
        if not dest.exists():shutil.copyfile(meta,dest)
        assert verify(p,step)['sha256']==h and not p.is_symlink()
        print(p,h,mem(),flush=True)
    print(bind())
if __name__=='__main__':stage()
