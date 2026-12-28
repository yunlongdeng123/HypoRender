"""Recover reference acquisition timing at precisely the held-out duplex vehicle samples.
This is a read-only CPU audit. No beam arrays leave the source process."""
import sys,os,hashlib,json,struct,inspect,math
from pathlib import Path
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np,cv2
D=Path(__file__).resolve().parent
B=D.parents[1];C=B.parent/'scene065_consistency_20261221'
sys.path.insert(0,str(C))
import geometry as g
cv2.setNumThreads(1)
W=g.W;J=W/B.name;M=W/'s1_registration_20261227';ref=g.read(M/'ref/index.json')
sha=lambda p:g.sha(Path(p).read_bytes())
assert sha(M/'ref/index.json')=='f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f'
assert ref['source']==sha(B.parent/M.name/'rays.py')
rows=[r for r in ref['rows'] if r['usable']>=30 and r['actor'] in ('a3','a17')]
assert len(rows)==10 and sum(r['usable'] for r in rows)==1918 and all(r['pair']=='FR' for r in rows)
def stats(a):
    return np.round(np.percentile(a,[0,50,100],axis=0),8).tolist()
def record(raw,frame):
    u,=[r for r in rows if r['raw']==raw]
    xyz,cp,beam,t=g.returns(frame,False)
    owner,v=g.moving(frame,xyz)
    actor=u['actor'];tag=u['tag'];obj=owner==tag
    vel=v[obj][0]
    assert np.max(abs(v[obj]-vel))<1.e-10
    lab,=[a for a in frame.laser_labels if a.id==g.candidates['aliases'][actor]]
    box=lab.box
    M0=g.lidar.pose(frame.pose)
    pos=g.lidar.apply(M0,np.array([[box.center_x,box.center_y,box.center_z]]))[0]
    obs=g.read(J/'coord/scene/observations/observations'/f'{raw:03}.json')
    b0,=[a for a in obs['boxes'] if a['track']==lab.id]
    p=np.asarray(b0['world_from_actor']).reshape(4,4)[:3,3]
    shift=g.read(J/'coord/scene/offsets.json')['dz_m'][raw]
    assert np.max(abs(p-pos-[0,0,shift]))<1.e-6,(raw,p,pos,shift)
    source=np.flatnonzero(obj)
    # Use return times on the observed target only. These are measured point times, not annotation timestamps.
    capt=dict(name=u['name'],raw=raw,target=actor,tag=tag,velocity_world_mps=vel.tolist(),speed_mps=float(np.linalg.norm(vel)),
          box_origin_waymo=pos.tolist(),matched_shift_m=shift,all_actor_pulse_ms=stats(t[obj]*1000),observed_return_n=int(obj.sum()),cameras=[])
    selected=None;uv_errors=[];clock_errors=[]
    for j in [1,3]:
        fname=f"{u['name']}_{j}.npz";cam=g.CAM[j]
        assert sha(M/'ref'/fname)==ref['paths'][f'{raw:03}_{cam}'][fname]
        with np.load(M/'ref'/fname) as d:
            valid=d['valid'];ids=d['beam'][valid].astype(int);uv=d['uv'][valid]/2;depth=d['z'][valid]
        lookup={n:i for i,n in enumerate(beam)}
        ix=np.array([lookup[n] for n in ids])
        assert len(ix)==u['usable'] and (owner[ix]==tag).all()
        if selected is None:selected=ids
        else:assert np.array_equal(selected,ids)
        c=next(c for c in frame.context.camera_calibrations if c.name==j)
        im=next(a for a in frame.images if a.name==j)
        old=g.V[raw,cam]
        view=g.lidar.OPT@np.linalg.inv(g.lidar.pose(c.extrinsic))@np.linalg.inv(g.lidar.pose(im.pose))
        K=np.asarray(old['K'])
        coef=c.intrinsic;native=np.array([[coef[0],0,coef[2]],[0,coef[1],coef[3]],[0.,0.,1.]])
        model_offset=(old['model_timestamp']+1.98-.02*raw)*5
        im_offset=im.pose_timestamp-frame.timestamp_micros*1.e-6
        assert abs(im_offset-model_offset)<.001
        cal=cp[ix];column=(cal[:,:,0]==j).argmax(1)
        image=cal[np.arange(len(cal)),column,1:].astype(float)
        orig=cv2.undistortPoints(image[:,None],native,np.array(coef[4:]),P=K)[:,0]
        pin=lambda u:(u@K.T)[:,:2]/u[:,2:]
        apply=lambda u:g.lidar.apply(view,u)
        roll=lambda u,w:g.lidar.rolling_shutter(c,im,u,view,w,K,native,coef[4:])
        ray=apply(xyz[ix]);fixed=roll(ray,orig)
        edge=cv2.undistortPoints(np.array([[0.,c.height/2],[c.width,c.height/2]])[:,None],native,np.array(coef[4:]),P=K)[:,0]
        width=edge[1,0]-edge[0,0]
        line_time=im.camera_readout_done_time-im.camera_trigger_time-im.shutter
        readout=lambda xy:im.camera_trigger_time-frame.timestamp_micros*1.e-6+im.shutter/2+(1-coef[2]/c.width-(xy[:,0]-K[0,2])/width)*line_time
        px=orig.copy();vec=fixed.copy()
        if np.linalg.norm(vel)>.01:
            for _ in range(3):
                dt=readout(px)-t[ix]
                vec=roll(ray+(v[ix]@view[:3,:3].T)*dt[:,None],px)
                px=orig+pin(vec)-pin(fixed)
        assert np.max(abs(uv-px))<1.e-6 and np.max(abs(depth-vec[:,2]))<1.e-6
        row_offset=readout(px);dt=row_offset-t[ix]
        # Model's global-shutter optical pose, real beam transported by the label velocity.
        # Clocks in physical seconds relative to frame.timestamp_micros.
        def ray_at(delta):
            q=apply(xyz[ix]+v[ix]*np.asarray(delta).reshape(-1,1))
            p=(pin(q)-px)*[832/480,555/320]
            return dict(mean_pixel_xy=p.mean(0).tolist(),mae_z_m=float(abs(q[:,2]-depth).mean()),median_radial_px=float(np.median(np.linalg.norm(p,axis=1))))
        clocks={'frozen_return':np.zeros(len(dt)),'actual_line':dt,'actual_im':im_offset-t[ix],
                'nominal_sweep_mid':np.full(len(dt),model_offset-.05),'nominal_raw':np.full(len(dt),model_offset)}
        pred={k:ray_at(b) for k,b in clocks.items()}
        axes=vel@view[:3,:3].T
        capt['cameras'].append(dict(cam=cam,model_ms=model_offset*1000,im_ms=im_offset*1000,line_ms=stats(row_offset*1000),
            sweep_ms=stats(t[ix]*1000),delta_line_laser_ms=stats(dt*1000),line_vs_im_ms=stats((row_offset-im_offset)*1000),
            model_velocity_z_mps=float(axes[2]),reference_motion_median_z_m=float(np.median(dt)*axes[2]),
            ideal_motion=pred,uv_replay_error_native_px=float(np.max(abs(uv-px))*2),z_replay_max_m=float(np.max(abs(depth-vec[:,2])))))
    print(u['name'],round(capt['speed_mps'],4),[(round(c['line_ms'][1],2),round(c['sweep_ms'][1],2),round(c['delta_line_laser_ms'][1],2)) for c in capt['cameras']],flush=True)
    return capt
def main():
    source=Path(g.read(g.S/'data/receipt.json')['source']);hash0=hashlib.sha256()
    units={};want={r['raw'] for r in rows}
    with source.open('rb') as f:
        for i in range(199):
            header=f.read(12)
            n=struct.unpack('<QI',header)[0]
            buf=f.read(n+4);hash0.update(header);hash0.update(buf)
            if i not in want:continue
            frame=g.pb.Frame.FromString(buf[:-4])
            packet=record(i,frame);units[packet['name']]=packet
        hash0.update(f.read())
    assert hash0.hexdigest()==ref['segment']==g.SOURCE
    ledger=dict(source=sha(__file__),segment=ref['segment'],index=sha(M/'ref/index.json'),geometry=sha(C/'geometry.py'),units=units,
      notes=['Ten observed FRONT/FRONT_RIGHT units and 1918 shared eligible beams. Camera fields ordered front, front-right. Statistics are min/median/max. Clock offsets in milliseconds from frame.timestamp_micros.',
        'Same first returns and camera-projection labels as the published benchmark. Reference UV and optical Z independently recomputed with per-column exposure, ego readout and measured actor velocity.',
        'Ideal motion diagnostics propagate an observed surface return with measured velocity and reproject it in the fixed physical camera. They separate clock sensitivity from appearance. ideal_motion uses 832x480 canvas coordinates. Not a Gaussian or RGB measurement.',
        'No assumption of an exact annotation instant. 50 ms is a mid-scan probe. Timestamp of each observed return and exposure are measured.'])
    path=D/'observation.json';buf=json.dumps(ledger,indent=1,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==buf
    else:
        with path.open('x') as f:f.write(buf)
    print('PASS',sha(path))
if __name__=='__main__':main()
