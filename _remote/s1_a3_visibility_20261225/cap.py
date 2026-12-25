"""One diagnostic ablation of the same frozen checkpoint. Cap axes only for a3."""
from anchor import *
import torch
import probe
native=probe.export
CAP=.10
info={}
def one(b,i,k,stage,out,prep,manifest):
    d=b.dynamic
    if not info:
        select=(d._actor_id==4)
        assert int(select.sum())==73242
        prev=d._scaling.detach().clone()
        expected=prev.clone()
        expected[select]=torch.clamp_max(prev[select],float(np.log(CAP*b.scale)))
        d._scaling.copy_(expected)
        diff=(prev!=d._scaling)
        assert not diff[~select].any() and float((d.get_scaling[select]/b.scale).max())<CAP+.000001
        info.update(actor='a3',count=int(select.sum()),affected=int(diff.any(1).sum()),axes=int(diff.sum()),
               cap_m=CAP,source=sha(HERE/'cap.py'),base_code=sha(HERE/'probe.py'),base_log=sha(REC/'p01.json'))
        save(out/'control.json',info)
    return native(b,i,k,stage,out,prep,manifest)
if __name__=='__main__':
    import numpy as np
    assert sys.argv[1]=='probe' and sha(HERE/'probe.py')==read(REC/'p01.json')['source']
    probe.export=one
    probe.run(*sys.argv[1:])
    save(REC/(sys.argv[2]+'_control.json'),info)
