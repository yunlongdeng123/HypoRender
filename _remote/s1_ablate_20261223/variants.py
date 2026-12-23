"""Exactly one intervention per copy of historical S1. No cumulative replacements."""
from isolate import *
import numpy as np

def edit(r,path,before,after):
    target=r/path
    src=target.read_text()
    assert src.count(before)==1,(path,before)
    target.write_text(src.replace(before,after))

def constants(r,filename,data):
    path=r/'base_code'/filename
    path.write_text('DATA='+repr(data)+'\n')
    return sha(path)

def motion(r):
    # Use only the original labels, velocity and calibration. No RGB from the new observations.
    obs=read(O/'obs/all.json')
    transform=np.loadtxt(r/'inputs/transform_matrix.txt')
    ids=read(B/'config_C.json')['dynamic_actor_ids']
    cam_data={}
    for row in obs['rows']:
        raw,k=row['raw'],row['camera']
        f=O/f'obs/065/{raw:03d}_{k}.npz'
        assert sha(f)==row['sha256']
        with np.load(f) as z:
            assert (raw,k)==(int(z['raw']),int(z['camera']))
            values=z['offset_world'][ids]@transform[:3,:3].T
            assert np.isfinite(values).all() and values.shape==(16,3)
            cam_data[raw,CAMS[k-1]]=values.astype('f').tolist()
    assert len(cam_data)==597
    digest=constants(r,'clock_deltas.py',cam_data)
    # Change only the translation base. Preserve the old orientation, fitted
    # residual, velocity features and old presence query, including boundaries.
    edit(r,'base_code/editable_models.py','    def pose(self,timestamp):','''    def pose(self,timestamp):
        cam=timestamp if hasattr(timestamp,'observation_id') else None
        if cam is not None:timestamp=cam.timestamp''')
    edit(r,'base_code/editable_models.py','        p,q=self.interpolate_base(lo,hi,w)','''        p,q=self.interpolate_base(lo,hi,w)
        if cam is not None:
            from clock_deltas import DATA
            raw=cam.raw
            if not hasattr(cam,'actor_delta'):
                cam.actor_delta=p.new_tensor(DATA[raw,cam.camera_name])
            usable=self.available[raw]&self.available[int(round(f))]
            p=torch.where(usable[:,None],self.base_positions[raw]+cam.actor_delta,p)''')
    edit(r,'base_code/editable_models.py','p,q,av=self.bank.pose(cam.timestamp)','p,q,av=self.bank.pose(cam)')
    edit(r,'code/rendering.py','''        timestamp=-1.98+.02*cam.raw if historical_front(cam) else cam.timestamp
        p,q,av=self.bank.pose(timestamp)''','''        p,q,av=self.bank.pose(cam)''')
    edit(r,'code/shadow_objectives.py','bundle.bank.pose(-1.98+.02*raw)','bundle.bank.pose(bundle.scene.get(raw))')
    # Only the vehicle pose and associated shadow lookup change. Velocity regularization stays pinned.
    return dict(delta=digest,views=len(cam_data),source=sha(O/'obs/all.json'),positions='scan azimuth to camera exposure for jointly present actors. Preserve old pose residual, orientation and presence')

def camera(r):
    import cv2,struct
    import prepare065 as prep
    with prep.SRC.open('rb') as stream:
        n=struct.unpack('<Q',stream.read(12)[:8])[0]
        f=prep.g.pb.Frame.FromString(stream.read(n))
    assert f.context.name==prep.g.candidates['context_id']
    c=next(q for q in f.context.camera_calibrations if q.name==1)
    assert (c.width,c.height)==(1920,1280)
    fx,fy,cx,cy,*d=c.intrinsic
    k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    args=read(B/'config_C.json')
    for row in read(Path(args['front3_views'])):
        if row['camera']==CAMS[0]:
            assert np.max(np.abs(np.diag([.25,.25,1])@k-row['K']))<1.e-7
    y,x=np.indices((320,480),dtype='d')
    pos=np.stack([x,y],2)
    native=4*(pos+.5)-.5
    def reverse(dist):
        back=cv2.undistortPoints(native.reshape(-1,1,2),k,np.array(dist),P=k).reshape(pos.shape)
        return (back+.5)*.25-.5
    assert np.max(np.abs(reverse(np.zeros(5))-pos))<1.e-8
    u=reverse(d)
    good=((u>=0)&(u<=[479,319])).all(2)
    shift=np.linalg.norm(u-pos,axis=2)
    assert good.mean()>.97 and shift.max()<10. and shift.max()>1.
    digest=constants(r,'brown_params.py',list(c.intrinsic))
    # RGB targets and pixel-indexed supervision stay in the original sensor coordinate system.
    # The legacy renderer predicts pinhole RGB. Query it at the undistorted sensor sites.
    edit(r,'code/rendering.py','class FullRenderer:', '''def front_rgb_sensor(package):
    if not hasattr(front_rgb_sensor,'grid'):
        import cv2
        from brown_params import DATA
        fx,fy,cx,cy,*d=DATA
        k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
        y,x=np.indices((320,480),dtype='d')
        pos=np.stack([x,y],2)
        native=4*(pos+.5)-.5
        back=cv2.undistortPoints(native.reshape(-1,1,2),k,np.array(d),P=k).reshape(pos.shape)
        uv=(back+.5)*.25-.5
        good=((uv>=0)&(uv<=[479,319])).all(2)
        grid=(2*(uv+.5)/[480,320]-1.).astype('f')
        front_rgb_sensor.grid=package['render'].new_tensor(grid)[None]
        front_rgb_sensor.keep=torch.as_tensor(good,device=package['render'].device)[None]
    for key in ('render','render_s','render_d'):
        if key in package:
            x=package[key]
            y=torch.nn.functional.grid_sample(x[None],front_rgb_sensor.grid,mode='bilinear',align_corners=False)[0]
            package[key]=torch.where(front_rgb_sensor.keep,y,x)
    return package

class FullRenderer:''')
    edit(r,'code/rendering.py','''        return out
    def independent''','''        if training and historical_front(cam):
            out=front_rgb_sensor(out)
        return out
    def independent''')
    return dict(intrinsics=digest,valid=float(good.mean()),shift_px=np.percentile(shift,[50,95,100]).tolist(),
                fields=['render','render_s','render_d'],views='training front RGB only; resample predictions, preserve GT and all geometric inputs')

def depth(r):
    p='engine/utils/camera_utils.py'
    edit(r,p,'        pts_depth[0, uv[:, 1], uv[:, 0]] = uvz[:, 2]','''        pts_depth[0, uv[:, 1], uv[:, 0]] = uvz[:, 2]
        near=np.full_like(pts_depth,np.inf)
        np.minimum.at(near[0],(uv[:,1],uv[:,0]),uvz[:,2])
        near[~np.isfinite(near)]=0
        assert np.array_equal(near>0,pts_depth>0) and np.all(near<=pts_depth)''')
    edit(r,p,'    return Camera(\n        colmap_id=cam_info.uid,','    native_view=Camera(\n        colmap_id=cam_info.uid,')
    edit(r,p,'        objects=object_mask,\n    )','''        objects=object_mask,
    )
    if pts_depth is not None:
        native_view.near_target=torch.from_numpy(near).float()
    return native_view''')
    edit(r,'base_code/pair_losses.py','depth=sparse_inverse_depth_loss(depth,cam.pts_depth.cuda())',
         """depth=sparse_inverse_depth_loss(depth,getattr(cam,'near_target',cam.pts_depth).cuda())""")
    return dict(modification='legacy front sparse inverse-depth loss only; nearest return at duplicate sites; all other consumers unchanged')

def apply(name,r):
    result={'clock':motion,'camera':camera,'prior':depth}[name](r)
    save(r.parent/'intervention.json',result)
    print(result)
