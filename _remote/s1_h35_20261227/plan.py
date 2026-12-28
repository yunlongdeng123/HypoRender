"""Step zero: replace only the nearest-neighbor component of the original static scale.
No changes to colors, XYZ, masks, orientations, visibility, optimizer, loss or camera.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'clone'))
from audit import select,flags
from initial import *
def main():
    tools=[ROOT/k for k in ('initial.py','returns.py','space.py','audit.py','cross.py','align.py')]
    arr=[O/f for f in ('seeds.npz','returns.npz','align.npz')]
    d=select()
    g=flags(d)
    # Training observations only. Do not use fitted family sizes or the diagnostic beam mask.
    with np.load(arr[-1]) as a:
        keep=a['choose'];assert keep.shape==g['review'].shape and not (g['review']&~keep).any()
        candidate=g['review'][keep]
        s0=a['sigma0'];s1=a['sigma1']
        support=a['near'];ids=d['ids'][keep]
    sig=d['sigma'][keep]
    use=candidate&(support>=2)&(s1<s0)
    uid=ids[use].astype('i8')
    assert len(uid)>0 and np.all(np.diff(uid)>0)
    # Ratios estimated using the same uniquely timed ordinary points for both neighborhoods.
    # Reapply the ratio to the true pre-mask neighborhood scale including supplementary road seeds.
    T=np.loadtxt(P/'transform_matrix.txt');factor=np.linalg.norm(T[:3,0])
    obs=read(cfg['capture_box_receipt'])
    with np.load(cfg['capture_box_mask']) as f:
        assert np.all(uid<obs['ordinary_before']) and not f['remove'][uid].any()
        before=f['xyz_model'][uid].astype('f')
        neigh=cKDTree(f['xyz_model'].astype(float)).query(before,k=4)[0][:,1:]/factor
        np.testing.assert_allclose(sig[use],np.sqrt((neigh**2).mean(1)),rtol=1.e-6)
    minimum=np.sqrt(1.e-7)/factor
    target=np.maximum(minimum,sig[use]*(s1[use]/s0[use])).astype('f')
    assert np.all((target>0)&(target<sig[use])) and np.isfinite(target).all()
    assert not np.any(d['pole'][keep][use]) and np.all(d['road_core'][keep][use])
    base=O.parent/'init';base.mkdir(exist_ok=True,parents=True)
    path=base/'plan.npz'
    if path.exists():
        with np.load(path) as f:
            for k,x in zip(['uid','before','after','sigma_m'],[uid,before,before,target]):np.testing.assert_array_equal(x,f[k])
    else:
        with path.open('xb') as f:np.savez(f,uid=uid,before=before,after=before,sigma_m=target)
    pos=np.where(uid==394304)[0]
    quant=lambda x:np.percentile(x,[0,10,50,90,100]).round(6).tolist()
    receipt=dict(scope='Only isotropic initial static scale for selected ordinary road seeds. Same raw XYZ and world poses in training. Diagnostic arm, no permanent edit.',
      step=0,source=sha(__file__),sources={p.name:sha(p) for p in tools+arr+[ROOT/'space.json']},mask=sha(cfg['capture_box_mask']),
      plan=sha(path),uid_count=len(uid),before_xyz_equal_after=True,unique_train_raw=np.unique(d['raw'][keep][use]).tolist(),
      reference='ratio of three-nearest RMS after and before subtracting training-only world-Z offsets from source-matched ordinary neighbors; applied to the all-seed RMS with original CUDA floor.',
      candidates=int(candidate.sum()),n_decrease=int(use.sum()),target_probe=([int(uid[k]),float(sig[use][k]),float(target[k])] if len(pos) and (k:=int(pos[0]))>=0 else None),
      percentiles=[0,10,50,90,100],old_sigma_m=quant(sig[use]),new_sigma_m=quant(target),ratio=quant(target/sig[use]),support=quant(support[use]),
      thresholds='9x9 road, no pole/light/sign, >=3 neighboring reliable road points, >25cm high, RMS>20cm, >=3 other times support lower road at >=1m span, no strong nearby repeated original support; corrected location >=2 independent training times within 12cm; only shrink.',
      ids=uid.tolist())
    save(HERE/'plan.json',receipt);print(receipt['uid_count'],receipt['target_probe'],receipt['old_sigma_m'],receipt['new_sigma_m'])
if __name__=='__main__':main()
