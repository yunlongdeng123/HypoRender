"""Read-only CPU replay of step-0 geometry filters. No checkpoint read. Diagnostics only.
Unlike fitted train offsets, raw%5==4 offsets used only for nontraining invariance checks are linear interpolation by raw ID.
"""
from initial import *
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from textwrap import dedent
import resource
src=(R/'base_code/editable_models.py').read_text()
src=dedent(src[src.index('    def reject_static('):src.index('    def regularization(')])
exec(src)
def loadply(f):
    with f.open('rb') as fp:
        hdr=[]
        while (line:=fp.readline().strip())!=b'end_header':hdr.append(line)
        a=np.fromfile(fp,dtype=[('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
    assert (a['normal'][:,0]==a['time']).all()
    raw=np.rint((1.98+a['time'])/.02).astype(int)
    assert abs(a['time']-(raw*.02-1.98)).max()<6e-8 and np.isin(raw,train).all()
    return a['xyz'].astype(float),raw
T=np.loadtxt(P/'transform_matrix.txt')
scale=float(np.linalg.norm(T[:3,0]))
offset_data=read(ROOT/'space.json')
shift=-np.interp(np.arange(199),train,[offset_data['offset_m'][str(i)] for i in train])
delta=shift[:,None]*T[:3,2]
def model(x):return x@T[:3,:3].T+T[:3,3]
obs=[read(Path(cfg['editable_observations'])/f'observations/{i:03d}.json') for i in range(199)]
roster=read(R/'evidence/actor_roster.json')
def bank(step):
    boxes=[];available=np.zeros((199,27),bool)
    for i in train:
        by={a['track']:a for a in obs[i]['boxes']}
        for a in cfg['dynamic_actor_ids']:
            b=by.get(roster[str(a)])
            if b is None:continue
            available[i,a]=True
            if b.get('measured_lidar_points',0)<5:continue
            obj=np.array(b['world_from_actor']).reshape(4,4)
            obj[2,3]+=shift[i]*step
            m=T@obj
            r=Rotation.from_matrix(m[:3,:3]/scale).as_matrix()
            half=np.asarray(b['dimensions'])*scale/2
            lo=-half+np.array([.05,.05,cfg['editable_contact_band_m']])*scale
            hi=half-np.array([.05,.05,.05])*scale
            if np.all(hi>lo):boxes.append((m[:3,3],r,lo,hi,a))
    return SimpleNamespace(body_boxes=boxes,body_diag=max(np.linalg.norm(b[3]-b[2])/2 for b in boxes),scale=scale,available=available)
def describe(m):
    a,b=m
    return {'original':int(a.sum()),'rebased':int(b.sum()),'lost':int((a&~b).sum()),'gained':int((~a&b).sum())}
def replay():
    t=time.time()
    x,i=loadply(P/'points3d.ply')
    paths=sorted(P.glob('points3d_dynamic_*.ply'))
    pairs=[loadply(f) for f in paths]
    y,j=map(np.concatenate,zip(*pairs));actors=np.concatenate([np.full(len(v[0]),int(f.stem.split('_')[-1])) for f,v in zip(paths,pairs)])
    capfile=Path(cfg['capture_box_mask'])
    capture=np.load(capfile.parent/'capture_row_mask.npz')['removed']
    assert sha(capfile.parent/'capture_row_mask.npz')==read(capfile.parent/'capture_boxes.json')['mask_sha256']
    assert sha(P/'points3d.ply')==read(cfg['capture_box_receipt'])['reference_static_sha256']
    stage=[[],[],[]];target=[];spread=[]
    for step in [0,1]:
        body=bank(step)
        a,b=x.copy(),y.copy()
        a[:,2]+=shift[i]*step;b[:,2]+=shift[j]*step
        tree=cKDTree(b)
        nn=tree.query(a,k=1,distance_upper_bound=.1,workers=2)[0]>=.1
        sd=tree.query(b,k=4,workers=2)[0][:,1:]
        spread.append(np.sqrt(np.mean(sd**2,axis=1)))
        native=nn.copy()
        native[nn]=~reject_static(body,model(a[nn]))
        keep=native&~capture
        if step==0:
            mask=np.load(capfile)
            n=native.sum()
            assert n==442971
            err=np.abs(mask['xyz_model'][:n]-model(a[native])).max()
            assert err<1e-6 and np.array_equal(mask['remove'][:n],capture[native])
        for k,m in enumerate([nn,native,keep]):stage[k].append(m)
        rowid=429812
        target.append(dict(kept=bool(keep[rowid]),index_pre_capture=int(native[:rowid].sum())))
        print(step,nn.sum(),native.sum(),keep.sum(),target[-1],time.time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    sd0,sd1=spread
    out=dict(inputs_static=len(x),inputs_dynamic=len(y),nactors=len(paths),raws_static=len(np.unique(i)),raws_dynamic=len(np.unique(j)),raws_nontraining=0,
             time_note='All nx==time. Model timestamps round to capture raw with abs error <6e-8. PLY row mapping retained even for duplicate xyz positions.',
             source_script=sha(Path(__file__)),transform=sha(P/'transform_matrix.txt'),offsets=sha(ROOT/'space.json'),runtime_source=sha(R/'base_code/editable_models.py'),
             original_replay_max_abs_error_model=float(err),dynamic_no_box=int((~body.available[j,actors]).sum()),dynamic_3NN_sigma_change_gt1mm=int((abs(sd0-sd1)>.001).sum()),
             dynamic_3NN_sigma_change_gt1cm=int((abs(sd0-sd1)>.01).sum()),capture_removed=int(capture.sum()),training_body_boxes=len(body.body_boxes),
             stages={name:describe(m) for name,m in zip(['after_dynamic_nn','after_all_body_boxes','after_source_capture'],stage)},target_before_after=target,
             caveats=['Ordinary rows only. Road supplements must be regenerated. Reuses rigid-invariant original capture-row flags, not the old native mask.',
                      'Pre-capture indices are relative to the new native order. No cross-run identity via UID. Only original PLY row and raw are stable.',
                      'Dynamic scales measured before canonicalization, using float64 metric kNN; runtime CUDA float32 and clamp may differ.'])
    print(out)
    save(ROOT/'entrances.json',out)
if __name__=='__main__':replay()
