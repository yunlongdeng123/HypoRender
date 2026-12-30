"""Use the pinned LPIPS dependency from the remote experiment's existing cache."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import render_omni597 as job
loader=job.runtime
def offline(scratch):
    weights=job.O/'metric_cache/hub/checkpoints/alexnet-owt-7be5be79.pth'
    assert job.sha(weights)=='7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
    dest=scratch/'hub/checkpoints'/weights.name
    dest.parent.mkdir(parents=True)
    dest.symlink_to(weights)
    old=loader(scratch)
    assert Path(old.torch.hub.get_dir())==dest.parent.parent and dest.samefile(weights)
    print('CACHE VERIFIED',dest.name,flush=True)
    return old
job.runtime=offline
if __name__=='__main__':job.main()
