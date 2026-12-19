"""Server-only check for the articulated layer of a locally generated S1 checkpoint."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch


@torch.no_grad()
def check(path):
    stage = path.parent.parent if path.parent.name=='rolling' else path.parent
    job = stage.parents[2]
    sys.path[:0] = [str(job), str(job/'runtime/code'),str(job/'runtime/engine'),str(job/'runtime/base_code')]
    from core import spec
    from core.person import Person, velocity_context
    assert job == spec.ROOT and stage.parent.parent == job/'runs'
    key = spec.verify()
    rec = json.loads(Path(str(path)+'.json').read_bytes())
    assert rec['sha256'] == spec.sha(path)
    with gzip.open(path,'rb') as stream:
        ck = torch.load(stream,map_location='cpu',weights_only=False)
    assert ck['schema'] == 's1.person31.articulated.v1'
    assert ck['protocol_sha256'] == spec.sha(job/'runtime/protocol.json')
    p = Person(np.loadtxt(spec.RUNTIME/'inputs/transform_matrix.txt'),'cpu')
    p.restore(ck['human'])
    stats = ck['counters']
    assert all(torch.isfinite(v).all() for v in p.state_dict().values())
    assert len(p.opt.state)==len(list(p.parameters()))
    assert all(s['step'].item()==stats['person_updates'] for s in p.opt.state.values())
    assert all(torch.isfinite(v).all() for s in p.opt.state.values() for v in s.values())
    assert not p.detected.intersection(range(4,199,5))
    assert all(not any(k%5==4 for k in velocity_context(p.active,r)) for r in p.active)
    assert set(p.keys) <= p.support and all(r%5!=4 for r in p.keys)
    record = dict(binding=key,sha256=rec['sha256'],step=ck['step'],smoke=stats['smoke'],
        person_updates=stats['person_updates'],adam_tensors=len(p.opt.state),points=len(p.rest),
        supervised_times=len(p.keys),usable=len(p.support),world_track=len(p.active),detected=len(p.detected),
        color_times=sum(int((p.conf[a:b]>=.5).any()) for a,b in p.ranges.values()),
        unsupported=sorted(p.active-p.support),editing=[],raw_validation_velocity_inputs=0,
        physical_pose_validation_used_for_evaluation=True,scope='checkpoint geometry, no RGB test')
    del ck
    for r,other in ((38,77),(51,58),(58,51),(77,38)):
        x,c,_=p.world(r)
        with p.edited(translation_m=(.4,0,0)):
            m=p.world(r)[0]
            delta=(m-x).double() @ torch.linalg.inv(p.transform[:3,:3].T)
            error=(delta-delta.new_tensor([.4,0,0])).abs().max().item()
            assert error < 1.e-4
            with p.edited(active=False):
                assert p.world(r) is None
            assert torch.equal(m,p.world(r)[0])
        with p.edited(pose_source=other):
            y,d,_=p.world(r)
            assert torch.equal(c[:,3:6],d[:,3:6])
            assert torch.equal(d[:,:3],p.sample(other)[0])
            # Subtract the mean root translation to exclude rigid translation.
            diff=(x-y)/p.scale
            rms=(diff-diff.mean(0)).square().sum(dim=1).mean().sqrt().item()
            assert rms>1.e-3
            assert torch.equal(p.affine(r), (p.transform@p.pose[r])[:3].float())
        assert torch.equal(x,p.world(r)[0]) and torch.equal(c,p.world(r)[1])
        record['editing'].append(dict(raw=r,pose_source=other,translation_error_m=error,
            pose_centered_rms_m=rms,identity_rgb_delta=0,restore_max=0))
    # A fixed pair of Gaussians must change distance to demonstrate non-rigid motion.
    dists=torch.stack([torch.pdist(p.sample(r)[0]) for r in [38,51,58,77]])
    record['pairwise_distance_change_p95_m']=float(torch.quantile(dists.amax(0)-dists.amin(0),.95))
    assert record['pairwise_distance_change_p95_m']>1.e-3
    record['heldout_in_supervision']=len(set(range(4,199,5)).intersection(p.keys))
    record['cuda']=torch.cuda.is_initialized()
    assert not record['cuda']
    return record


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('state',type=Path)
    arg.add_argument('output',type=Path)
    a=arg.parse_args()
    data=check(a.state.resolve(strict=True))
    with a.output.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
    print(json.dumps(data))
