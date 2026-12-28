"""Read two non-model training caches on CPU. No weights or GPU access.
python -Bu coord/targets/audit_training.py check
python -Bu coord/targets/audit_training.py /absolute/.../coord/trials/r1/job/test_R
"""
from target_paths import *
cpu()
import torch
import numpy as np
from collections import Counter
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
OLD=D.parent/'job/formal_SH'
def inputs(root,allow_control=False):
    conf=read(root/'confidence_receipt.json')
    wr=read(root/'observed_witnesses.json')
    assert conf['frames']==TRAIN and conf['observations']==480 and conf['heldout_frames_used']==0
    assert not conf['model_residual_used_for_confidence'] and set(wr['source_raws'])<=set(TRAIN)
    path=root/'training_confidence.pt';p=root/'frozen_training_witnesses.pt'
    if not allow_control:
        assert root.resolve().is_relative_to(COORD/'trials')
        for file in (path,p):
            assert file.resolve().is_relative_to(COORD/'trials') and not file.samefile(OLD/file.name)
        assert read(root/'effective_protocol.json')['shadow_evidence_sha256']==sha(O/'evidence/shadow_evidence.json')
    if sha(path)!=conf['map_sha256']:raise ValueError('confidence receipt mismatch')
    def load(f):return torch.load(str(f),map_location='cpu',weights_only=True,mmap=True)
    rows=load(path)
    assert set(rows)=={f'{i:03}/{name}' for i in TRAIN for name in CAMS}
    rgb=load(p);assert len(rgb)==wr['frames'] and set(rgb)<=set(TRAIN)
    masks=set()
    for i,(colors,mask) in rgb.items():
        assert colors.shape==(3,320,480) and mask.shape==(1,320,480)
        assert torch.isfinite(colors).all() and ((mask==0)|(mask==1)).all()
        assert not (colors*(1-mask)).count_nonzero()
        take=np.flatnonzero(mask[0].numpy())
        masks.update((i,j) for j in take.tolist())
    assert len(masks)==wr['witness_pixels']
    meta=dict(confidence=conf['map_sha256'],witnesses=sha(p),agreements=conf['repeated_agreements'],
        comparisons=conf['repeated_observations'],witness_pixels=len(masks),frames=wr['frames'],source_observed_points=wr['source_observed_points'])
    return rows,masks,meta
def audit(dst):
    test=dst=='check'
    path=OLD if test else Path(dst).resolve()
    a,m,old=inputs(OLD,True);b,n,now=inputs(path,test)
    stats={c:Counter() for c in CAMS}
    for key,base in a.items():
        cam=key.split('/')[1]
        current=b[key]
        assert set(base)==set(current)=={'owner','geometry','measured'}
        for k,x in current.items():
            assert x.shape==(320,480) and torch.isfinite(x).all()
            count=(x!=base[k]).count_nonzero().item()
            stats[cam][k+'_changed_pixels']+=count
        assert ((current['geometry']>=.35)&(current['geometry']<=1)).all()
        assert torch.all(current['geometry'][~current['measured']]==.35)
        stats[cam]['measured']+=int(current['measured'].sum())
        stats[cam]['views']+=1
    delta=dict(gain=len(n-m),lost=len(m-n),retained=len(m&n))
    assert not torch.cuda.is_initialized()
    result=dict(source=sha(__file__),status='SELF_CHECK' if test else 'PASS',control=old,current=now,comparison=stats,
        witness_delta=delta,training_masks=480,heldout=0,root=str(path))
    if test:
        assert all(v['geometry_changed_pixels']==0 for v in stats.values()) and m==n
    else:
        assert sha(S/'offsets.json')==OFF
        result.update(offsets=OFF,build=sha(COORD/'D/build.json'))
        save(HERE/'records'/('audit_'+'_'.join(path.relative_to(COORD/'trials').parts)+'.json'),result)
    print(json.dumps(result),flush=True)
if __name__=='__main__':audit(sys.argv[1])

