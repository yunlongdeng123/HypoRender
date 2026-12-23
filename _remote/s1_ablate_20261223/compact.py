"""Deduplicate byte-identical, immutable confidence/witness products on the SSD.
No changes to paths, bytes, checkpoints or pre-existing experiments."""
from isolate import *
def run(name):
    root,_=setup(name)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not Path('/dev/nvidia0').exists()
    assert read(root/'result.json')['run']['training_updates']==5000
    assert (root/'worker.exit').read_text().strip()=='0'
    job=root/'job'
    report=[]
    for basename in ('training_confidence.pt','frozen_training_witnesses.pt'):
        seen={}
        for phase in ('test_R','replay','test_SH','formal_R','formal_SH'):
            folder=job/phase
            assert (folder/'finished.json').is_file()
            p=folder/basename
            assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(job.resolve())
            h=sha(p)
            if h not in seen:seen[h]=p
            src=seen[h]
            if p.samefile(src):continue
            assert p.stat().st_dev==src.stat().st_dev and p.stat().st_size==src.stat().st_size
            assert p.stat().st_nlink==1
            t=p.with_suffix('.same')
            os.link(src,t)
            os.replace(t,p)
            assert p.samefile(src) and sha(p)==h
            report.append(dict(path=str(p.relative_to(job)),source=str(src.relative_to(job)),sha=h,bytes=p.stat().st_size))
    save(root/'shared_cache.json',dict(retained=report,shared_bytes=sum(x['bytes'] for x in report)))
if __name__=='__main__':run(sys.argv[1])
