"""Frozen-checkpoint single-factor pose sensitivity for scene065 a3 and a17."""
import sys,os,json,time,math
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parents[1]
VD=B/'coord/vehicle_depth'
sys.path.insert(0,str(VD))
from pose import foreground,restore,load,actor_pose,only,sha,read,fac,T,b,J,W,Rotation,np,stack,digest,mean,output
from replay import torch
OBS=read(D/'observation.json')
assert sha(D/'observations.py')==OBS['source'] and sha(b.REF)==OBS['index']
assert sha(VD/'pose.py')=='f00e62cdb0f658d31b3dc395896be102f9c57b67aa484f4247b0b4b62821feec'
MODES=['stock','no_residual','no_translation','no_rotation','raw_base','mid_scan','line_relative','line_absolute','velocity_relative','velocity_center']
def eval_case(state,record,angles):
    row,x,_=record;k=row['name'];raw=row['raw'];obs=OBS['units'][k]
    assert obs['tag']==int(x['tag'][0]) and obs['raw']==raw and row['pair']=='FR'
    target=state['ids'].index(obs['tag'])
    arrays=[];reference=[];log=[];projection=[]
    for j,cam in enumerate([1,3]):
        meta=obs['cameras'][j]
        name=b.CAM[cam-1]
        assert meta['cam']==name
        v=state['views'][raw,name]
        t=float(v['model_timestamp']);t0=.02*raw-1.98
        assert abs(meta['model_ms']-(t-t0)*5000)<1e-5
        w=(t-t0)/.02;assert 0<=w<1
        residual=state['bank']['r'][raw]*(1-w)+state['bank']['r'][raw+1]*w
        delta_ms=meta['delta_line_laser_ms'][1]
        center_ms=meta['im_ms']-meta['sweep_ms'][1]
        base_times=dict(raw_base=t0,mid_scan=t-.05*.2,line_relative=t0+delta_ms/5000,line_absolute=t0+meta['line_ms'][1]/5000,
                        velocity_relative=t0,velocity_center=t0)
        vals=[];pos=[];rot=[];log_cam=[]
        for mode in MODES:
            st=dict(state,bank=dict(state['bank']),views=dict(state['views']))
            ts=base_times.get(mode,t)
            st['views'][raw,name]=dict(v,model_timestamp=ts)
            if mode in base_times:
                st['bank']['r']=np.broadcast_to(residual,state['bank']['r'].shape)
            if mode in ('no_residual','no_translation','no_rotation'):
                a=state['bank']['r'].copy()
                if mode!='no_rotation':a[:,:,:3]=0
                if mode!='no_translation':a[:,:,3:]=0
                st['bank']['r']=a
            if mode.startswith('velocity_'):
                speed=np.asarray(obs['velocity_world_mps'])@T[:3,:3].T
                p=state['bank']['base_positions'].copy()
                dt=delta_ms if mode=='velocity_relative' else center_ms
                p[:,target]+=speed*dt*.001
                st['bank']['base_positions']=p
            out=only(st,k,raw,cam,x,st)
            assert len(out['a'])==row['usable']
            vals.append(out);pos.append(out['pos']);rot.append(out['rot'])
            log_cam.append(dict(clock_model_ms=(ts-t0)*5000))
        pose=T@v['T_source_world_from_camera'];pose[:3,:3]/=fac
        camera_origin=pose[:3,3]/fac
        camera_rot=pose[:3,:3];K=np.diag([2.,2.,1.])@v['K']
        # Express every observed target surface point under the non-refined raw-frame pose.
        zero=dict(state,bank=dict(state['bank'],r=np.zeros_like(state['bank']['r'])))
        base,r0,_=actor_pose(zero,dict(v,model_timestamp=t0))
        origin=base[target]/fac;orientation=r0[target]
        assert np.max(abs(origin-(T[:3,:3]@np.array(obs['box_origin_waymo'])+T[:3,3]+state['bank']['corr'][raw])/fac))<.0001
        native=x['uv'][:,j];depth=x['gt'][:,j]
        p_ref=np.c_[native,np.ones(len(native))]@np.linalg.inv(K).T*depth[:,None]
        # Local ideal translation since the laser sample is already in the optical label.
        # Remove it once to approximate the raw rigid surface. Use same camera center throughout.
        vel=np.asarray(obs['velocity_world_mps'])@T[:3,:3].T/fac
        point=p_ref@camera_rot.T+camera_origin-delta_ms*.001*vel
        local=orientation.inv().apply(point-origin)
        projection_arm=[]
        for n,(p,q) in enumerate(zip(pos,rot)):
            qv=(q.apply(local)+p-camera_origin)@camera_rot
            uv=qv@K.T
            duv=(uv[:,:2]/uv[:,2:]-native)*[832/960,555/640]
            projection_arm.append(duv)
            log_cam[n].update(center_delta_from_raw_m=(camera_rot.T@(p-origin)).tolist(),
              center_delta_from_stock_m=(camera_rot.T@(p-pos[0])).tolist(),
              angle_delta_from_raw_deg=float((orientation.inv()*q).magnitude()*180/np.pi),
              angle_delta_from_stock_deg=float((rot[0].inv()*q).magnitude()*180/np.pi),
              rigid_mean_uv_canvas=mean(duv),rigid_z_mean_m=float(np.mean(qv[:,2]-depth)))
        projection.append(np.stack(projection_arm,axis=1))
        arrays.append({n:np.stack([v[n] for v in vals],1) for n in ['a','err']})
        log.append(log_cam)
        reference.append(dict(camera=name,center_ms=meta['im_ms'],readout_ms=meta['line_ms'][1],scan_ms=meta['sweep_ms'][1],actor_dt_ms=delta_ms,
           nominal_ms=meta['model_ms'],speed_mps=obs['speed_mps'],measured_delta_z_m=meta['reference_motion_median_z_m']))
    paired={n:np.stack([v[n] for v in arrays],1) for n in arrays[0]}
    paired['rigid_forward']=projection[1]-projection[0]
    paired['rigid_stockshift']=paired['rigid_forward']-paired['rigid_forward'][:,:1]
    actual=angles['units'][k]['trial']
    log_data=dict(observations=reference,directions=['front','front_right'],poses=dict(zip(MODES,zip(*log))),
           zncc_forward_reverse_xy=actual['xy'],match_ok=actual['ok'],px=actual['px'])
    return paired,log_data
def summary(x,obs):
    gt=digest(x)
    ok=(obs['a']>=.5)&(abs(obs['err'])<=gt['tol'])
    val=(obs['a']>=.5).all(1);h=ok.all(1);common=val.all(1)
    assert np.array_equal(ok[:,:,0],gt['solo_ok'][:,:,1])
    replay=(obs['err'][:,:,0]-gt['solo_err'][:,:,1])[gt['solo_covered'][:,:,1]]
    methods={}
    for i,m in enumerate(MODES):
        a=obs['a'][:,:,i];err=obs['err'][:,:,i]
        orig=h[:,0]
        same=val[:,0]&val[:,i]
        methods[m]=dict(both=int(h[:,i].sum()),coverage=int(val[:,i].sum()),gain=int((h[:,i]&~orig).sum()),loss=int((~h[:,i]&orig).sum()),
           miss_undercoverage=int((~val[:,i]).sum()),miss_only_front=int((~ok[:,0,i]&ok[:,1,i]).sum()),
           miss_only_right=int((ok[:,0,i]&~ok[:,1,i]).sum()),miss_both=int((~ok[:,0,i]&~ok[:,1,i]).sum()),
           cam_good=ok[:,:,i].sum(0).tolist(),common_mae_m=mean(abs(err[common])),common_bias_m=mean(err[common]),
           pair_support=int(same.sum()),pair_mae_stock_m=mean(abs(obs['err'][same,:,0])),pair_mae_this_m=mean(abs(err[same])),
           common_z_shift_m=mean(err[common]-obs['err'][common,:,0]),
           med_rigid_shift_xy=np.median(obs['rigid_forward'][:,i],axis=0).tolist(),
           relative_to_stock_xy=np.median(obs['rigid_stockshift'][:,i],axis=0).tolist())
    return dict(n=len(h),common=int(common.sum()),peak_z_replay_m=float(abs(replay).max(initial=0)),variants=methods)
def main(step):
    start=time.monotonic()
    records,_,cert=load(step)
    assert cert['reference']==OBS['index']
    state=foreground(restore(step,1))
    angle_file=VD/f'zncc_{step}.json'
    if not angle_file.exists():
        raw=read(b.HERE/'records'/f'metrics_{step}.json')
        angles=dict(units={r['name']:dict(trial=dict(xy=None,px=r['px'][2],ok=r['px'][2] is not None))
                            for r in raw['rows'] if r.get('px') is not None})
        angle_file=b.HERE/'records'/f'metrics_{step}.json'
    else:
        angles=read(angle_file);assert angles['input_hashes']==cert
    units={};arrays={}
    for k in OBS['units']:
        rec=records[k];obs,meta=eval_case(state,rec,angles)
        stats=summary(rec[1],obs)
        units[k]=dict(stats,**meta);arrays[k]=obs
        print(k,stats['n'],[v['both'] for v in stats['variants'].values()],round(time.monotonic()-start,2),flush=True)
    groups={}
    for actor in ['a3','a17']:
        keys=[k for k in arrays if records[k][0]['actor']==actor]
        x=stack([records[k] for k in keys]);obs={f:np.concatenate([arrays[k][f] for k in keys]) for f in arrays[keys[0]]}
        d=summary(x,obs)
        d['official_composed']=int(digest(x)['hit'][:,1].sum())
        d['omni40_composed']=sum(records[k][2] for k in keys)
        d['stock_tolerance_m']=np.quantile(.15+.025*x['gt'],[0,.5,1],axis=0).tolist()
        groups[actor]=d
        for m,u in d['variants'].items():print(actor,m,u['both'],u['coverage'],u['common_mae_m'],u['common_bias_m'],u['med_rigid_shift_xy'],flush=True)
    assert not torch.cuda.is_initialized()
    ledger=dict(script=sha(__file__),observations=sha(D/'observation.json'),pose=sha(VD/'pose.py'),replay=sha(VD/'replay.py'),
        checkpoint=state['info'],step=step,inputs=cert,angle_file=sha(angle_file),units=units,groups=groups,notes=[
        'All variants are camera-fixed CPU target-only sparse projections, retaining the exact shared reference beams. No training, no changes to the checkpoint, images or observations. Physical evaluation pose, K, sampled pixels, visibility and LiDAR reference remain fixed. All vectors ordered front then front-right.',
        'stock matches physical held-out S1. no_residual removes only learned actor pose correction. no_translation / no_rotation remove the corresponding component alone. Clock probes alter base motion only and retain the exact learned residual at stock exposure.',
        'raw_base evaluates base trajectory at integer raw. mid_scan subtracts 50 ms from stored camera time. line_relative uses median column exposure minus median measured point time from this pair. line_absolute uses local exposure relative to frame stamp. velocity_relative/center translate original raw box with measured velocity for line/center minus measured laser time. Last two are diagnostic proxies, not inference rules.',
        'Median clock probes apply a single rigid pose per object and view. Per-ray optical reference was independently replayed with actual readout. These tests do not simulate full rolling shutter, change the camera poses, or assume the exact physical epoch of the labeled box is known.',
        'med_rigid_shift_xy is the median front-to-right difference in image displacement of a surrogate rigid surface reconstructed from the camera rays and median reference motion. Account for observed motion exactly once. Compare direction to forward ZNCC on the 832x480 canvas. This is a geometric diagnostic, not an RGB correlation after each edit. Front-to-right means right offset minus front offset. Failed RGB offsets are untrusted.',
        'Reported misses use a fixed denominator. Common errors are on paired coverage across all variants. Pair MAE is conditional on stock and that variant. Omni40 counts are full composed depth on fitted images and are not isolated actor-only results.'])
    output(D/f'sparse_{step}.json',ledger)
if __name__=='__main__':main(int(sys.argv[1]))
