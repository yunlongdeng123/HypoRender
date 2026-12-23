"""Materialize an isolated S1 runner from its immutable native source, on SSD."""
import json,hashlib,shutil,sys
from pathlib import Path

A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
B=W/'S1_front3_vehicle_box_only_20261210'
D=W/A.name
R=D/'runtime'
PY=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(4<<20),b''):h.update(data)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,d):
    tmp=p.with_suffix('.new')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def edit(path,old,new):
    src=R/path
    text=src.read_text()
    if text.count(old)!=1:raise ValueError((path,old,text.count(old)))
    src.write_text(text.replace(old,new))


def copy(src,dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.is_symlink():raise ValueError(dest)
    shutil.copyfile(src,dest)


def build():
    if (D/'runs').exists():raise ValueError('Frozen after smoke begins. Use a new version.')
    assert sha(B/'code/train.py')=='25ec0f98a17d0bdd9287fe5c3d9e4af8e4cbf0986d8d31ef51e1eea6b50708d8'
    assert sha(B/'inputs/transform_matrix.txt')=='0c4731e2d3b60d88570ec9e9744fa5b518654fc9afcfe3afa20d2c5e3d700ce6'
    assert read(D/'priors.json')['source']==sha(A/'priors.py')
    original={}
    for folder in ('engine','base_code','code'):
        for src in sorted((B/folder).rglob('*.py')):
            original[str(src.relative_to(B))]=sha(src)
            copy(src,R/src.relative_to(B))
    for f in ['capture.py','views065.py']:
        copy(A/f,R/'base_code'/f)
    copy(B/'evidence/actor_roster.json',R/'evidence/actor_roster.json')
    copy(D/'priors.json',R/'evidence/shadow_evidence.json')
    copy(B/'protocol.json',R/'protocol.json')
    (R/'inputs').mkdir(exist_ok=True)
    for src in sorted((B/'inputs').iterdir()):
        dst=R/'inputs'/src.name
        if src.is_dir():
            if not dst.exists():dst.symlink_to(src.resolve(),target_is_directory=True)
            if dst.resolve()!=src.resolve():raise ValueError(dst)
        else:
            copy(src,dst)
    args=read(B/'config_C.json')
    args.update(source_path=str(R/'inputs'),editable_root=str(R/'evidence'),
        editable_contract=str(R/'protocol.json'),neg_fov=False,unified_obs=str(D/'obs'),
        unified_sha=sha(D/'obs/all.json'),unified_priors=sha(D/'priors.json'))
    assert args['position_lr_max_steps']==30000 and args['resolution_scales']==[4]
    save(R/'config_C.json',args)

    edit('engine/scene/waymo_loader2.py',
         "    np.savetxt(os.path.join(args.source_path, 'transform_matrix.txt'), transform, fmt='%.17g')",
         """    fixed=np.loadtxt(os.path.join(args.source_path,'transform_matrix.txt'))
    if not np.allclose(transform,fixed,atol=1.e-7,rtol=0):raise ValueError('S1 world normalization drift')
    transform=fixed""")
    edit('base_code/train_pair.py','add_side_cameras(scene,args,bank.transform)',
         'from views065 import attach\n        attach(scene,args,bank.transform)')
    edit('engine/utils/hybrid30k_runtime.py','def camera_id(camera):',
         'def camera_id(camera):\n    if hasattr(camera,"offset_world"):\n        from views065 import sampler_key\n        return sampler_key(camera)')
    p='base_code/editable_models.py'
    edit(p,'class TrackBank(nn.Module):\n    def __init__(self,args):',
         "class TrackBank(nn.Module):\n    def __init__(self,args,device='cuda'):")
    first,last=(R/p).read_text().split('    def residual_at(self,raw):')
    assert first.count("device='cuda'")==7
    first=first.replace("device='cuda'","device=device").replace("args,device=device","args,device='cuda'")
    (R/p).write_text(first+'    def residual_at(self,raw):'+last)
    edit('base_code/pair_losses.py',"torch.as_tensor(cam.objects,device='cuda',dtype=torch.long)",
         "torch.as_tensor(cam.objects,device=cam.camera_center.device,dtype=torch.long)")
    edit(p,'    def pose(self,timestamp):','''    def pose(self,timestamp):
        from views065 import Exposure,pose_at
        if isinstance(timestamp,Exposure):return pose_at(self,timestamp,qmul)''')
    edit(p,'    def base_pose(self,timestamp):','''    def base_pose(self,timestamp):
        from views065 import Exposure,base_at
        if isinstance(timestamp,Exposure):return base_at(self,timestamp)''')
    edit(p,'''            dt=.01
            pp,_,_=self.bank.pose(min(1.98,float(cam.timestamp)+dt));pm,_,_=self.bank.pose(max(-1.98,float(cam.timestamp)-dt))
            den=min(1.98,float(cam.timestamp)+dt)-max(-1.98,float(cam.timestamp)-dt)
            velocity=(pp-pm)/max(den,1e-6)''','''            velocity=cam.timestamp.speed''')
    p='base_code/pair_render.py'
    # The old helper also exported settings for contribution diagnostics.
    edit(p,'def raster(cam,args,degree,state,retain=True):','def legacy_raster(cam,args,degree,state,retain=True):')
    edit(p,'def states(cam,static,dynamic,args,time_shift=None,delete=None):',
         'from views065 import draw as raster\n\ndef states(cam,static,dynamic,args,time_shift=None,delete=None):')
    p='base_code/pair_witness.py'
    edit(p,'from front3_data import historical_front','from views065 import is_front')
    edit(p,'if historical_front(c)','if is_front(c)')
    edit(p,'int(round((c.timestamp+1.98)/.02))','c.raw')
    edit(p,"            corners=local@matrix[:3,:3].T+matrix[:3,3]",'''            owner=next((int(i) for i,x in roster.items() if x==box['track']),None)
            if owner is not None and owner<len(cam.offset_world):
                matrix[:3,3]+=transform[:3,:3]@cam.offset_world[owner]
            corners=local@matrix[:3,:3].T+matrix[:3,3]''')
    # Reuse the calibrated visible-road records. No second coincidence with
    # the legacy sparse depth coordinates and no held-out colour source.
    src=(R/p).read_text()
    edit(p,src[src.index("    d=PlyData"):src.index("    if not source_points")],"""    transform=np.loadtxt(Path(args.source_path)/'transform_matrix.txt')
    cache={c.raw:c for c in scene.getTrainCameras() if is_front(c)}
    folder=Path(args.source_path).parent/'cache'
    with np.load(folder/'road_map.npz') as data:
        xyz=data['xyz'].astype('d')
    source_points=[];colors=[];source_raw=[]
    for r,cam in cache.items():
        assert r%5!=4
        with np.load(folder/f'road_target_{r:03d}.npz') as z:
            take=z['visible']
            ids,uv=z['ids'][take],z['xy'][take]
        if not len(ids):continue
        bg=erode((labels_of(cam)==0).float(),2).cpu().numpy()[0]>.5
        ok=bg[uv[:,1],uv[:,0]]
        ids,uv=ids[ok],uv[ok]
        if len(ids):
            source_points.append(xyz[ids])
            colors.append(cam.original_image[:,uv[:,1],uv[:,0]].T.numpy())
            source_raw.append(np.full(len(ids),r))
""")
    edit(p,"        mask[0,xy[:,1],xy[:,0]]=1;rgb[:,xy[:,1],xy[:,0]]=c.T",
         """        mask[0,xy[:,1],xy[:,0]]=1;rgb[:,xy[:,1],xy[:,0]]=c.T
        # Reject individual road rays intersecting a retained box. A side box
        # crossing the camera plane must not invalidate unrelated road pixels.
        origin=cam.camera_center.cpu().numpy().astype('d')
        rays=points[ids[selected]]-origin
        focal=min(cam.fx,cam.fy)""")
    edit(p,'''            uv_box,depth_box=project(corners,cam)
            if np.all(depth_box<=0):continue
            if np.any(depth_box<=0):
                # Near-plane ambiguity receives no background RGB target.
                mask[:]=0
                break
            lo=uv_box.min(0)-2;hi=uv_box.max(0)+3
            x0,y0=np.maximum(lo,[0,0]);x1,y1=np.minimum(hi,[w,h])
            if x1>x0 and y1>y0:mask[:,y0:y1,x0:x1]=0''',
         '''            _,depth_box=project(corners,cam)
            if np.all(depth_box<=0):continue
            inv=np.linalg.inv(matrix[:3,:3])
            o=inv@(origin-matrix[:3,3])
            v=rays@inv.T
            # 2 pixel dilation plus rounding in either axis, converted to
            # a conservative metric expansion at the farthest box corner.
            extent=half+np.sqrt(2.)*2.5*depth_box.max()/(focal*sgcm.model_scale)
            v=np.where(abs(v)<1e-12,1e-12,v)
            near,far=(-extent-o)/v,(extent-o)/v
            start=np.maximum(0,np.minimum(near,far).max(1))
            stop=np.minimum(1,np.maximum(near,far).min(1))
            hit=start<=stop
            mask[0,xy[hit,1],xy[hit,0]]=0''')
    edit(p,'exclude retained tracked 3D-box projections expanded25cm+2px',
         'exclude segment hits on retained boxes expanded 25cm plus conservative 2px and rounding')
    p='code/train.py'
    edit(p,'from front3_data import CAMERAS,historical_front','from views065 import CAMERAS,is_front')
    assert (R/p).read_text().count('historical_front(cam)')==3
    (R/p).write_text((R/p).read_text().replace('historical_front(cam)','is_front(cam)'))
    edit(p,"(info['labels']!=target).float()","((info['labels']!=target)&(info['labels']!=255)).float()")
    edit(p,"if cli.phase=='formal' and cli.until>10000:raise ValueError('This revision stops at10K;20K is not in the current contract.')",
         "if cli.until>40000 or not cli.checkpoint_only:raise ValueError('Use unified launcher and evaluator')")
    edit(p,'[2000,5000,10000,20000]','[2000,5000,10000,20000,25000,30000,35000,40000]')
    edit(p,'elapsed=iteration_wall_total if cli.checkpoint_only else time.time()-start','elapsed=cuda_event_total')
    edit(p,"'pose_timestamp':float(cam.timestamp)","'exposure_seconds':cam.timestamp.seconds,'pose_timestamp':float(cam.timestamp)")
    edit('code/shadow_objectives.py','bundle.bank.pose(-1.98+.02*raw)','bundle.bank.pose(bundle.scene.get(raw).timestamp)')
    # Explicitly bind every component used in the actual training directory.
    files={}
    for path in sorted(R.rglob('*.py')):
        compile(path.read_text(),str(path),'exec')
        files[str(path.relative_to(R))]=sha(path)
    for path in [R/'config_C.json',R/'protocol.json',R/'evidence/actor_roster.json',R/'evidence/shadow_evidence.json',
                 *(R/'inputs').glob('*.ply'),R/'inputs/transform_matrix.txt',R/'inputs/explicit_timeline.json']:
        files[str(path.relative_to(R))]=sha(path)
    save(D/'assembly.json',dict(parent=str(B),original=original,runtime=files,builder=sha(A/'assemble.py')))
    print('Isolated S1',len(files),'files')


if __name__=='__main__':build()

