"""Locate the same physical seed after correcting coordinates. IDs must not be reused across initializations."""
from assemble import *
import numpy as np
from scipy.spatial import cKDTree
def probe():
    p=J/'scene'
    sels=read(p/'native_selection.json')
    assert sha(p/'seed_rows.npz')==sels['seed_rows_sha256']
    offsets=read(p/'offsets.json')
    assert sha(A.parent/'clone/space.json')==offsets['source']
    ids=np.asarray(read(A.parent/'plan.json')['ids'])
    cfg=read(old/'config_C.json')
    T=np.loadtxt(old/'inputs/transform_matrix.txt');f=np.linalg.norm(T[:3,0])
    inv=np.linalg.inv(T)
    with np.load(cfg['capture_box_mask']) as a:b=a['xyz_model'][ids]
    coords=b@inv[:3,:3].T+inv[:3,3]
    with (old/'inputs/points3d.ply').open('rb') as stream:
        while stream.readline().strip()!=b'end_header':pass
        ply=np.fromfile(stream,dtype=[('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
    d,ix=cKDTree(ply['xyz']).query(coords,k=2)
    assert d[:,0].max()<1.e-4 and d[:,1].min()>1.e-4
    ix=ix[:,0]
    with np.load(p/'seed_rows.npz') as a:
        uid=a['uid'][ix];kept=a['kept'][ix];raw=a['raw'][ix]
    target=int(np.where(ids==394304)[0][0])
    assert ix[target]==429812 and raw[target]==1 and kept[target] and uid[target]==391761
    mask=read(R/'config_C.json')['capture_box_mask']
    assert sha(mask)==sels['native_mask_sha256']
    with np.load(mask) as a:
        xyz=a['xyz_model'].astype(float)
        assert not a['remove'][uid[kept]].any()
    delta=xyz[uid[kept]]-b[kept]-np.array(offsets['delta_model'])[raw[kept]]
    err=np.linalg.norm(delta,axis=1)/f
    assert err.max()<.0003
    def sigma(centers,id):
        dist=cKDTree(centers).query(centers[id],k=4)[0][:,1:]/f
        return np.maximum(np.sqrt((dist**2).mean(1)),np.sqrt(1.e-7)/f)
    s=sigma(xyz,uid[kept])
    with np.load(cfg['capture_box_mask']) as a:
        orig=sigma(a['xyz_model'].astype(float),ids[kept])
    k=np.flatnonzero(uid[kept]==uid[target]).item()
    q=lambda x:np.percentile(x,[0,10,50,90,100]).round(6).tolist()
    result=dict(source=sha(__file__),seeds=sha(mask),match=sha(p/'seed_rows.npz'),uid=int(uid[target]),
      original=394304,ply=429812,raw=1,sigma_m=[float(orig[k]),float(s[k])],kept=int(kept.sum()),prior=len(ids),
      match_error_m=float(err.max()),uids=uid[kept].tolist(),row_ids=ix[kept].tolist(),originals=ids[kept].tolist(),
      sigma_prior=q(orig),sigma_new=q(s),smaller=int((s<orig).sum()),offsets=sha(p/'offsets.json'))
    save(A/'source_probe.json',result)
    print(result['sigma_m'],result['kept'],result['smaller'],result['sigma_prior'],result['sigma_new'])
def project(attempt,tag):
    assert tag in ['Z02','Z05']
    sys.path.insert(0,str(A.parent))
    import family as f
    import trace as t
    d=read(A/'source_probe.json');offs=read(J/'scene/offsets.json')
    T=np.loadtxt(R/'inputs/transform_matrix.txt')
    assert t.seed==394304 and t.r0=='044_LF_a11_2'
    # Convert both the camera and its corresponding source only once.
    t.pose[:3,3]=t.T[:3,3]+t.T[:3,:3]@np.array(t.v['T_source_world_from_camera'])[:3,3]+np.array(offs['delta_model'][44])
    with np.load(read(R/'config_C.json')['capture_box_mask']) as x:
        f.pt=t.world(x['xyz_model'][d['uid']].astype(float))
    f.ids=np.asarray(d['uids']);f.seed=d['uid']
    assert np.linalg.norm(f.pt-t.pt-[0,0,offs['dz_m'][1]])<.0003
    root=J/'trials'/attempt/'job'
    path=root/('formal_R/complete_002000.pt' if tag=='Z02' else 'formal_SH/complete_005000.pt')
    row=f.describe(tag,path)
    save(A.parent/'families'/(tag+'.json'),dict(row,probe=t.r0,beams=len(t.p),tool=sha(__file__),source_id=d['uid'],
       projector=sha(t.__file__),family=sha(f.__file__),physical_evidence=sha(A/'source_probe.json')))
    print(tag,row['stats']['focus'],row['transmission_loss'])
if __name__=='__main__':
    if len(sys.argv)==1:probe()
    else:
        for k in ('Z02','Z05'):project(sys.argv[1],k)

