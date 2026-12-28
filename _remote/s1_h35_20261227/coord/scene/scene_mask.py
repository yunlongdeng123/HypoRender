"""Attach immutable per-PLY capture decisions to order after recalculated S1 cross-frame exclusions."""
from scene_ground import *
from scipy.spatial.transform import Rotation
from textwrap import dedent
editable=R/'base_code/editable_models.py'
assert sha(editable)=='bc8cfda919aeba6b5f6dd086da802c0dfe61f79235b4dcff3331219c85fdc060'
code=editable.read_text()
exec(dedent(code[code.index('    def reject_static('):code.index('    def regularization(')]))
def bank():
    m=SimpleNamespace()
    args=SimpleNamespace(**dict(cfg,source_path=str(O),editable_observations=str(D/'observations')))
    env=dict(self=m,args=args,json=json,np=np,Path=Path,Rotation=Rotation)
    exec(dedent(code[code.index('        self.actor_ids=list'):code.index('        for j in range(len(self.actor_ids)):')]),env)
    m.body_diag=max(np.linalg.norm(b[3]-b[2])/2 for b in m.body_boxes)
    assert len(m.body_boxes)==1788
    return m
def model(x):return (np.pad(x,((0,0),(0,1)),constant_values=1)@T.T)[:,:3]
def main():
    b=bank()
    x,y,keep=clouds()
    assert len(x)==482771 and sum(map(len,y))==672078
    native=keep.copy()
    native[keep]=~reject_static(b,model(x[keep]))
    ordinary=model(x[native])
    using=np.where(native)[0]
    z=np.load(C/'road_map.npz')
    good=np.flatnonzero((z['views']>=2)&(z['rmse_m']<.12))
    ids=good[np.linspace(0,len(good)-1,min(16384,len(good))).astype(int)]
    ids=ids[~reject_static(b,z['xyz'][ids])]
    model_xyz=np.concatenate((ordinary,z['xyz'][ids]))
    assert not reject_static(b,model_xyz).any()
    src=Path(cfg['capture_box_mask']).parent
    old=read(cfg['capture_box_receipt'])
    cap=src/'capture_row_mask.npz'
    assert read(src/'capture_boxes.json')['mask_sha256']==sha(cap)
    assert sha(P/'points3d.ply')==old['reference_static_sha256']
    orig=np.load(cap)['removed']
    assert orig.shape==(len(x),) and orig.sum()==old['captured_in_vehicle_boxes']
    removed=np.r_[orig[native],np.zeros(len(ids),bool)]
    xyz=np.ascontiguousarray(model_xyz,dtype='<f4')
    uid=np.full(len(x),-1,dtype='<i8')
    uid[native]=np.arange(len(ordinary))
    kept=native&~orig
    raw=load_ply(O/'points3d.ply')[2].astype('<i2')
    rows=D/'seed_rows.npz'
    np.savez(rows,uid=uid,raw=raw,kept=kept,native=native,road_ids=ids)
    mask=D/'native_capture_mask.npz'
    np.savez(mask,xyz_model=xyz,remove=removed)
    k=np.arange(len(xyz),dtype='<i8')[~removed]
    assert np.array_equal(k[:kept.sum()],uid[kept])
    record=dict(version='source-capture-v2-z',native_mask_sha256=sha(mask),native_seed_count=len(xyz),ordinary_before=len(ordinary),
                ordinary_after=int(kept.sum()),newly_removed=int(removed.sum()),observed_road_before=len(ids),observed_road_after=len(ids),total_after=len(k),
                kept_lineage_i64_sha256=hashlib.sha256(k.tobytes()).hexdigest(),source_capture_mask_sha256=sha(cap),
                seed_rows_sha256=sha(rows),reference_static_sha256=sha(O/'points3d.ply'),road_map_sha256=sha(C/'road_map.npz'),
                source=sha(Path(__file__)),ply429812=dict(old=394304,new=int(uid[429812]),kept=bool(kept[429812]),raw=int(raw[429812])),
                retention_note='Source capture membership is invariant to translating source points and all source boxes equally. Cross-frame gates rerun; supplement excluded from capture rejection.')
    save(D/'native_selection.json',record)
    print(record)
if __name__=='__main__':main()
