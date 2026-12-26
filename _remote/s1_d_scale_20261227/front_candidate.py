"""Training-only feasibility, old front grid, no loss changes. No held-out inputs or network predictions."""
from fixed import *
import numpy as np,cv2
cv2.setNumThreads(1)
K=A.parent/'s1_directed_split_20261226'
sys.path.insert(0,str(K))
import pixel
def run():
    assert sha(K/'pixel.py')=='9db2c812ba0e99bcdcce9ae8a2c4c2030c5b3be2788b095ed0efde86f927e2e5'
    path=pixel.m.H/'world_support.npz'
    assert sha(path)=='c001df31b8af518aed27602111f6d103a29f58bbd6f2b91e77f137b9eeb5dc99'
    train=set(i for i in range(199) if i%5!=4)
    with np.load(path,allow_pickle=False) as h:xyz,raws=h['xyz'],h['raws']
    assert set(np.unique(raws))==train
    M=np.loadtxt(R/'inputs/transform_matrix.txt')
    mp=R/'cache/road_map.npz'
    with np.load(mp) as h:scale=float(h['scale']);road=h['xyz'].astype(float)
    assert np.allclose(np.linalg.norm(M[:3,:3],axis=0),scale)
    # Align the original S1 normalization with the cached training transform.
    wp=(xyz@M[:3,:3].T+M[:3,3])/scale
    rows={};files=hashlib.sha256();replay=0
    for i in sorted(train):
        pc=R/f'cache/camera_{i:03}.npz';rt=R/f'cache/road_target_{i:03}.npz'
        files.update((sha(rt)+sha(pc)).encode())
        with np.load(pc) as cam,np.load(rt) as target:
            mask=cam['accepted_labels']==4
            core=cv2.erode(mask.astype('B'),np.ones((5,5),'B'))>0
            hidden=np.zeros_like(mask)
            x,y=target['xy'][target['hidden']].T
            hidden[y,x]=True
            legacy=np.zeros(mask.shape)
            mat=cam['w2c'].astype(float);P=cam['k'].astype(float)
            legacy[y,x]=(road[target['ids'][target['hidden']]]@mat[2,:3]+mat[2,3])/scale
            mat[:3,3]/=scale
            direct=cam['depth'][0]/scale
        if not core.any():continue
        assert np.allclose(mat[:3,:3]@mat[:3,:3].T,np.eye(3),atol=2e-6)
        # pixel.targets() uses the transpose of world_from_camera rotation.
        C=np.eye(4);C[:3,:3]=mat[:3,:3].T;C[:3,3]=np.linalg.solve(mat[:3,:3],-mat[:3,3])
        v=dict(T_source_world_from_camera=C,K=P)
        near,median=pixel.targets(wp,raws,i,v,0.)
        valid=core&(median>0)
        stable=valid&(near>0)&(abs(near-median)<=pixel.s.tol(median))
        z=stable&(direct>0)
        agree=stable&hidden&(abs(median-legacy)<=pixel.s.tol(median))
        row=dict(core=core,old=core&hidden,median=valid,stable=stable,stable_old=stable&hidden,
                 old_agree=agree,new=stable&~hidden,with_depth=z,
                 confirmed_gap=z&((median-direct)>pixel.s.tol(direct)),direct_behind=z&((direct-median)>pixel.s.tol(median)))
        rows[i]={k:int(a.sum()) for k,a in row.items()}
        if i in (68,78,83,93):
            u=wp@mat[:3,:3].T+mat[:3,3]
            assert abs((wp-C[:3,3])@C[:3,:3]-u).max()<1.e-9
            replay+=1
    def total(keys):
        return {k:sum(rows[i][k] for i in keys) for k in next(iter(rows.values()))}
    out=dict(source=sha(__file__),world=sha(path),map=sha(mp),transform=sha(R/'inputs/transform_matrix.txt'),
         cache=files.hexdigest(),train_times=len(train),core_times=len(rows),supported_times=sum(r['stable']>0 for r in rows.values()),
         direct_coordinate_checks=replay,all=total(rows),early=total([i for i in rows if 65<=i<=95]),rows=rows,
         definition='Training front only. Erode accepted a3 mask 5x5. Use old training camera K and W2C. Time-separated nearest and median projected road estimates must both have repeated observations and agree within optical tolerance. Old = hidden training road target. Direct is the sparse cached train depth, not a verified actor return. New counts pixels outside old hidden targets, not extra independent 3D points. Early covers training raws 65..95.',
         updates=0)
    assert out['cache']==read(A/'records/front_support.json')['pins']['ordered_targets_and_cameras']
    save(A/'records/front_candidate.json',out)
    print(len(rows),out['supported_times'],replay,out['all'],out['early'])
if __name__=='__main__':run()
