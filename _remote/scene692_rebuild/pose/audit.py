"""CPU replay of the 692 actor initializer and its interface to the 480 x 320 scene.
Only training observation files are opened. No image synthesis, CUDA calls or updates.
"""
import json
from pathlib import Path
import numpy as np
import torch
import rig
from prepare_actor import ROOT, TARGET, SOURCE, STAGES, HEIGHT, N, sha, dump, put
from fit_pose import JOINTS

def read(path):
    return json.loads(path.read_bytes())

def arr(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def dist(a):
    return dict(zip(('min','median','p95','max'),np.round(np.percentile(a,[0,50,95,100]),6).tolist()))

def stage(name):
    src=ROOT/name
    fit=src/'fit'
    m=read(fit/'metrics.json')
    assert m['source_sha']==sha(src/'pose.json')
    assert m['rig_sha']==sha(fit/'rig.npz')
    assert m['rig_code_sha']==sha(ROOT/'rig.py') and m['script_sha']==sha(ROOT/'fit_pose.py')
    assert m['device']=='cpu' and m['heldout_inputs']==0 and m['smpl_template'] is False
    assert m['metrics']['weighted_px']<m['metrics']['initial_weighted_px']
    record=read(src/'pose.json')
    assert record['inputs_sha']==sha(ROOT/'inputs.json') and record['detector_sha']==sha(ROOT/'detect.py')
    assert all(x['raw']%5!=4 and x['raw'] in STAGES[name] for x in record['views'])
    data=arr(fit/'rig.npz')
    assert not data['measured'][4::5].any() and data['pose'].shape==(N,24,3)
    assert np.array_equal(data['joints'],rig.rest_joints(height=HEIGHT).numpy())
    assert np.array_equal(np.flatnonzero(data['measured']),[r['raw'] for r in m['rows']])
    assert np.all(np.isfinite(data['pose'])) and np.all(np.isfinite(data['offset']))
    for r in np.where(data['valid'])[0]:
        if r%5!=4:continue
        assert r in m['interpolated']
        a=np.flatnonzero(data['measured'][:r])[-1]
        b=r+1+np.flatnonzero(data['measured'][r+1:])[0]
        q=(r-a)/(b-a)
        for key in ('pose','offset'):
            np.testing.assert_allclose(data[key][r],(1-q)*data[key][a]+q*data[key][b],atol=1e-6)
    if name!='all':
        assert STAGES[name]==np.flatnonzero(data['valid']).tolist()
        assert m['metrics']['weighted_fraction_height']<.05
    return dict(sha=m['rig_sha'],measured=m['measured'],supported=m['valid'],inputs=record['inputs'],
                interpolated=m['interpolated'],held=m['endpoint_hold'],rejected=m['rejected'],
                metrics=m['metrics'],measured_by_camera={k:sum(r['camera']==k for r in m['rows'])
                for k in ['FRONT','FRONT_LEFT','FRONT_RIGHT']})

def complete(d):
    # Pose support stops at short interpolation and at most two-frame training endpoint holds.
    # Every other pose here is for rendering continuity only, never a person loss target.
    import io
    supported=d['valid'].copy()
    measured=d['measured'].copy()
    support_train=np.flatnonzero(supported & (np.arange(N)%5!=4))
    fill_train=np.flatnonzero(~supported & (np.arange(N)%5!=4))
    holdout=np.arange(4,N,5)
    for k in ('pose','offset'):
        z=d[k].reshape(N,-1).copy()
        # 065 uses bounded local rotation vectors; keep that parameterization for the bridge.
        for j in range(z.shape[1]):
            z[fill_train,j]=np.interp(fill_train,support_train,z[support_train,j])
        # Even low-confidence validation poses are ALWAYS interpolated from two training states.
        z[holdout]=(z[holdout-1]+z[holdout+1])*.5
        np.testing.assert_array_equal(z[measured],d[k].reshape(N,-1)[measured])
        d[k]=z.reshape(d[k].shape)
        assert np.isfinite(d[k]).all()
    d.update(supported=supported,filled=~supported,valid=np.ones(N,bool))
    buf=io.BytesIO()
    np.savez(buf,**d)
    put(ROOT/'rig.npz',buf.getvalue())
    return d


def intervals(x):
    ids=np.flatnonzero(x)
    return [[int(b.min()),int(b.max())] for b in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(b)]

def main():
    torch.set_num_threads(1)
    checks=rig.self_test()
    camera=read(ROOT/'cameras.json')
    assert camera['source']==SOURCE and camera['target']==TARGET
    assert camera['script_sha']==sha(ROOT/'prepare_actor.py')
    assert camera['poses_sha']==sha(ROOT/'poses.npz')
    motion=arr(ROOT.parent/'motion.npz')
    assert read(ROOT.parent/'motion.json')['actors'][0]['id']==TARGET
    poses=arr(ROOT/'poses.npz')
    W=poses['T_source_actor']
    assert W.dtype==np.float64 and np.linalg.det(W[:,:3,:3]).min()>.999999
    assert poses['present'].all() and np.array_equal(poses['measured'],np.arange(N)%5!=4)
    C=W.copy()
    C[:,:3,3]-=motion['origin']
    np.testing.assert_allclose(C,motion['T'][:,0],atol=1e-8,rtol=0)
    delta=float(np.max(np.abs(C-motion['T'][:,0])))
    phases={name:stage(name) for name in STAGES}
    source=ROOT/'all/fit/rig.npz'
    d=arr(source)
    assert d['valid'][70] and d['valid'][80:97].all()
    d=complete(d)
    j=torch.as_tensor(d['joints'])
    xyz,rot=rig.fk(torch.as_tensor(d['pose']),j)
    np.testing.assert_allclose(torch.linalg.det(rot).numpy(),1.,atol=1e-5)
    # Recover the same joint centres with one-hot skinning weights.
    joints=rig.lbs(j,torch.eye(24),j,xyz,rot)
    torch.testing.assert_close(xyz,joints,atol=1e-6,rtol=0)
    xyz=xyz.numpy()+d['offset'][:,None]
    raw=read(ROOT/'all/pose.json')
    train_ids=np.flatnonzero(d['measured'])
    # Compare the same fitted joints against the detector on training frames only.
    errors=[]
    for n in train_ids:
        r=next(r for r in raw['views'] if r['raw']==n)
        assert n%5!=4
        sensor=ROOT.parent/'data'/f'{n:03d}.npz'
        i=['FRONT','FRONT_LEFT','FRONT_RIGHT'].index(r['camera'])
        with np.load(sensor) as z:
            P=z['K'][i]@z['view'][i,:3]@W[n]
        J=xyz[n,JOINTS].copy()
        J[6:8,2]+=.045*HEIGHT/1.53
        def proj(M):
            uv=J@M[:,:3].T+M[:,3]
            return uv[:,:2]/uv[:,2:]
        actual=proj(P)
        synced=(proj(np.asarray(r['projection']))+.5)*.25-.5
        reference=(np.asarray(r['uv'])[5:]+.5)*.25-.5
        good=np.asarray(r['quality'])[5:]>1
        assert good.sum()>=4
        errors.append(dict(raw=int(n),camera=r['camera'],
                      observed=int(good.sum()),association=float(r['iou']),
                      median_distance_px=float(np.median(np.linalg.norm(actual-reference,axis=1)[good])),
                      median_camera_sync_delta_px=float(np.median(np.linalg.norm(actual-synced,axis=1)[good]))))
    aggregate={}
    for name in ('FRONT','FRONT_LEFT'):
        block=[x for x in errors if x['camera']==name]
        aggregate[name]={k:dist([r[k] for r in block]) for k in ('association','median_distance_px','median_camera_sync_delta_px')}
    report=dict(source=SOURCE,target=TARGET,device='cpu',frames=N,anchors=STAGES['four'],
         phases=phases,origin='Waymo world double, x forward y left z up, yaw projected onto gravity plane',
         support='Train annotations only. Validation world pose interpolated. Person loss restricted to supported training timestamps; filled poses only for display.',
         model='manual 24-joint rig and linear blend skinning, 1.70 m height, matched to a single Waymo ID',
         track_max_abs_delta=delta,supported_ranges=intervals(d['supported']),filled_ranges=intervals(d['filled']),
         supported_count=int(d['supported'].sum()),filled_count=int(d['filled'].sum()),
         heldout_from_two_training_neighbors=39,filled_training=int((d['filled'] & poses['measured']).sum()),
         supported_validation_pose_interpolations=len([n for n in phases['all']['interpolated'] if n%5==4]),
         train_pose_measurements=len(train_ids),validation_pose_measurements=0,kinematic_checks=checks,
         checks='Reproject fitted joints in 480x320 using training camera packets and common scene motion, COCO quality >1',
         center_counts=camera['counts'],projection=aggregate,
         sha256={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/k for k in
               ('fit_pose.py','rig.py','prepare_actor.py','detect.py','audit.py','poses.npz','cameras.json','inputs.json')]},
         projection_samples=errors)
    report['sha256']['rig.npz']=sha(ROOT/'rig.npz')
    dump(ROOT/'verified.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('projection_samples','sha256')}))
if __name__=='__main__':
    assert __debug__
    main()

