"""CPU-only streaming check of the all-camera input and immutable B6 initialization.
Run as hyporender-cpu or drivingeditor python -IB test_data_all.py [--write].
Loads actual Camera, loadCam, TrackBank and front3_data using CPU tensors.
Renderer, optimizer training, GPU confidence maps and cold replay are separate checks.
"""
import os,sys,math,ast,types,importlib.util
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
if __name__=="__main__" and "--write" in sys.argv:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'s1_mask_roster_20261230'))
    from preflight import ready
    ready('data-promotion')
T=Path("/root/autodl-tmp/envs/drivingeditor/bin/python")
if Path(sys.executable)!=T:
    os.execv(str(T),[str(T),"-IB",str(Path(__file__).resolve()),*sys.argv[1:]])
sys.path.insert(0,str(Path(__file__).resolve().parent))
available=sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0,{available[max(0,len(available)-3)]})
import data_all as a
from data_all import R,D,F,TRAIN,CAM,ACTORS,X,INIT,FIX,packed,sha,read,digest,cv2,np,Image,image,paths
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from omegaconf import OmegaConf
from plyfile import PlyData
from types import SimpleNamespace as NS
import torch
import torch.nn.functional
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_initialized()
def module(name,path,replace=()):
    m=types.ModuleType(name)
    m.__file__=str(R/path)
    sys.modules[name]=m
    src=(R/path).read_text()
    for before,after in replace:
        assert before in src
        src=src.replace(before,after)
    exec(compile(src,m.__file__,"exec"),m.__dict__)
    return m
def selected(path,classes,scope):
    data=(R/path).read_text().replace(".cuda()",".cpu()").replace("'cuda'","'cpu'").replace('"cuda"','"cpu"')
    nodes=[n for n in ast.parse(data).body if getattr(n,'name',None) in classes]
    assert len(nodes)==len(classes)
    exec(compile(ast.Module(nodes,type_ignores=[]),path,"exec"),scope)
    return NS(**{k:scope[k] for k in classes})
def loader_modules():
    sys.modules["utils"]=types.ModuleType("utils")
    sys.modules["scene"]=types.ModuleType("scene")
    module("utils.graphics_utils","engine/utils/graphics_utils.py")
    cam=module("scene.cameras","engine/scene/cameras.py",[(".cuda()",".cpu()"),("'cuda'","'cpu'"),('"cuda"','"cpu"')])
    cal=module("waymo_calibration","engine/scene/waymo_calibration.py")
    timeline=module("timeline","engine/scene/explicit_timeline.py")
    mask=module("paper_masks","engine/utils/paper_masks.py")
    front=module("front3_data","base_code/front3_data.py")
    cm=selected("engine/utils/camera_utils.py",["loadCam"],dict(Camera=cam.Camera,CameraInfo=NS,cv2=cv2,torch=torch,np=np))
    bank=selected("base_code/editable_models.py",["qmul","raw_of","TrackBank"],
                  dict(nn=torch.nn,torch=torch,np=np,Path=Path,json=a.json,math=math,F=torch.nn.functional,
                       cKDTree=cKDTree,Rotation=Rotation))
    sys.modules["editable_models"]=bank
    hybrid=module("hybrid","engine/utils/hybrid30k_runtime.py")
    common=module("common","code/common.py")
    sgcm=module("sgcm","engine/scene/hybrid_sgcm_helpers.py")
    return NS(**locals())
def test_seed(bank):
    def ply(p):
        d=PlyData.read(p)["vertex"].data
        return np.stack([d[k] for k in ("x","y","z")],1).astype(np.float64),np.rint((d["nx"]+1.98)/.02).astype(int)
    p=R/"inputs"
    world,raw=ply(p/"points3d.ply")
    assert set(raw)=={r for r in TRAIN if r%5!=4}
    dyn=np.concatenate([ply(q)[0] for q in sorted(p.glob("points3d_dynamic_*.ply"))])
    d=cKDTree(dyn).query(world,k=1,eps=0,distance_upper_bound=.1,workers=1)[0]
    xyz=(np.pad(world[d>=.1],((0,0),(0,1)),constant_values=1)@bank.transform.T)[:,:3]
    ordinary=xyz[~bank.reject_static(xyz)]
    with np.load(R/"cache/road_map.npz",allow_pickle=False) as z:
        ids=np.flatnonzero((z["views"]>=2)&(z["rmse_m"]<.12))
        ids=ids[np.linspace(0,len(ids)-1,min(16384,len(ids))).astype(int)]
        roads=z["xyz"][ids]
        roads=roads[~bank.reject_static(roads)]
    init=np.concatenate([ordinary,roads])
    assert not bank.reject_static(init).any()
    sel=read(a.C/"scene/native_selection.json")
    with np.load(a.C/"scene/native_capture_mask.npz",allow_pickle=False) as z:
        expected=z["xyz_model"]
        removed=z["remove"]
    assert init.shape==expected.shape and len(init)==sel["native_seed_count"],(len(init),len(ordinary),len(roads))
    err=float(np.abs(init.astype(np.float32)-expected).max())
    assert err<=1e-6 and not removed[-len(roads):].any() and len(roads)==sel["observed_road_before"]
    assert int(removed.sum())==sel["newly_removed"]
    assert sha(np.flatnonzero(~removed).astype(np.int64).tobytes())==sel["kept_lineage_i64_sha256"]
    return dict(static_before=len(init),static_after=int((~removed).sum()),road=len(roads),removed=int(removed.sum()),
                dynamic=len(dyn),max_model_error=err,seed_times=len(set(raw)),seed_boxes=len(bank.seed_body_boxes),
                train_boxes=len(bank.body_boxes),seed_lineage_sha256=sel["kept_lineage_i64_sha256"])
def check_bindings():
    a.originals()
    initial=read(INIT)
    a.verify_loader(initial)
    assert initial["originals"]==a.PINS
    for k,b in {**a.code_bytes(),**a.view_config()}.items():
        assert (R/k).read_bytes()==b,k
    front=initial["front"].copy()
    for k,h in front.items():assert digest(D/k)==h,k
    patches={}
    if FIX.exists():
        receipt=read(FIX)
        assert receipt["initial_sha256"]==digest(INIT)
        for row in receipt["rows"]:
            i=row["raw"]
            ia,ib,k=paths(i)
            assert row["input_sha256"]==[digest(F/a.INST/ia.name),digest(F/a.BIN/ib.name)]
            assert set(row["output_sha256"])==set(map(str,paths(i)))
            front.update(row["output_sha256"])
            patches[i]=row
        assert len(patches)==29 and 79 in patches and sum(row["added"] for row in patches.values())==receipt["added"]
    for k,d in front.items():
        a.safe(R/k)
        assert digest(R/k)==d,k
    assert (R/"protocol.json").read_bytes()==a.protocol(digest(FIX) if patches else None)
    return patches
def frontend(cfg,m,bank,i,id0,t):
    root=R/"inputs"
    ia,ib,k=paths(i)
    idx=m.cal.selected_camera_indices(cfg)
    assert idx==[0]
    uid,name=m.cal.camera_observation_identity(i,id0,idx,0)
    K,M=m.cal.read_named_camera_calibration(root/f"calib/{id0}.txt",idx)
    K=K[0]
    pose=np.loadtxt(root/f"pose/{id0}.txt")@np.linalg.inv(M[0])
    pose=bank.transform@pose
    pose[:3,:3]/=bank.scale
    w=np.linalg.inv(pose)
    pts=np.fromfile(root/f"velodyne/{id0}.bin",dtype=np.float32).reshape(-1,6)[:,:3]
    pc=(np.pad(pts,((0,0),(0,1)),constant_values=1)@M[0].T)[:,:3]*bank.scale
    p=root/f"image/image_0/{id0}.png"
    with Image.open(p) as f:rgb=np.array(f.convert("RGB"))/255.
    with Image.open(root/f"sky/sky_0/{id0}.png") as f:sky=(np.array(f)>0).astype(np.float32)
    obj=image(R/ia)
    assert obj.shape==sky.shape==rgb.shape[:2]==(1280,1920)
    ci=NS(uid=uid,R=w[:3,:3].T,T=w[:3,3],width=1920,height=1280,fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],
          FovX=-1.,FovY=-1.,timestamp=t,image=rgb,image_name=name,image_path=str(p),object_mask=obj.astype(np.float32),
          sky_mask=sky,dynamic_image=None,pointcloud_camera=pc,pointcloud_front=None,pointcloud_back=None,
          pointcloud_left=None,pointcloud_right=None,bbx_info_1=None)
    return m.cm.loadCam(cfg,i,ci,4)
def native_split(cfg,ids):
    src=ast.parse((R/"engine/scene/waymo_loader2.py").read_text())
    nodes=[n for n in ast.walk(src) if isinstance(n,ast.If) and ast.unparse(n.test)=="args.eval"]
    assert len(nodes)==1
    scope=dict(cam_infos=ids,args=cfg,cam_num=1)
    exec(compile(ast.Module(nodes,type_ignores=[]),"native_split","exec"),scope)
    assert scope["train_cam_infos"]==ids and not scope["test_cam_infos"]
    old=NS(eval=True,testhold=5)
    scope.update(args=old)
    exec(compile(ast.Module(nodes,type_ignores=[]),"legacy_split","exec"),scope)
    assert len(scope["train_cam_infos"])==160 and len(scope["test_cam_infos"])==39
def front_checks(c,m,bank,i,patches):
    ia,ib,k=paths(i)
    dynamic=m.mask.load_dynamic_mask(str(R/"inputs"),c)[0].numpy()>0
    assert np.array_equal(dynamic,image(R/ib)>0)
    obj=c.objects
    with np.load(R/k,allow_pickle=False) as z:
        assert int(z["raw"])==i and abs(float(z["timestamp"])-c.timestamp)<1e-10
        for name,expect in a.fields(obj).items():
            assert np.array_equal(z[name],expect),(i,name)
        for name,value in dict(gt=c.original_image.numpy(),sky=c.sky_mask[0].numpy(),depth=c.pts_depth.numpy(),
                w2c=c.world_view_transform.T.numpy(),k=[[c.fx,0,c.cx],[0,c.fy,c.cy],[0,0,1]]).items():
            assert np.allclose(z[name],value,atol=1e-6,rtol=1e-6),(i,name,np.abs(z[name].astype(float)-value).max())
        if i in patches:
            with np.load(D/k,allow_pickle=False) as old:
                for name in set(z.files)-set(a.fields(obj)):
                    assert np.array_equal(z[name],old[name]),(i,name)
                src=old["labels"]
            prior=image(D/ib)>0
            added=src!=obj
            assert np.array_equal(added,dynamic!=prior)
            assert not src[added].any() and not prior[added].any() and (obj[added]==4).all() and dynamic[added].all()
            assert int(added.sum())==patches[i]["added"]
    assert m.bank.raw_of(c)==i and c.uid==i
    return dict(raw=i,owner4=int((obj==4).sum()),measured=int(((c.pts_depth>.5*bank.scale)&(c.pts_depth<80*bank.scale)).sum()))
def lighten(c):
    for name in ("image","original_image","dynamic_image","point_camera","objects","sky_mask","pts_depth","observed_dynamic_mask","valid_pixels"):
        if hasattr(c,name):setattr(c,name,None)
    c.grid=None
    return c
def test_all(m,cfg,bank,patches):
    ids=sorted(p.stem for p in (R/"inputs/calib").glob("*.txt"))
    assert ids==[f"0065{i:03d}" for i in TRAIN]
    native_split(cfg,ids)
    time=m.timeline.read_explicit_timeline(cfg.source_path,ids)
    assert time["raws"]==TRAIN and time["base_interval"]==.02
    assert len(cfg.followup_scene_spec.model_timestamps)==199
    assert cfg.followup_scene_spec.frame_ids==ids
    scope=m.common.SAME_IMAGE
    assert tuple(scope)==tuple((i,c) for i in TRAIN for c in CAM)
    assert tuple(m.common.TRAIN)==tuple(TRAIN) and not m.common.VAL
    front=[]
    stats=[]
    for i,id0 in enumerate(ids):
        t=time["by_id"][id0]
        assert abs(t-(-1.98+.02*i))<1e-12 and cfg.followup_scene_spec.model_timestamps[i]==t
        c=frontend(cfg,m,bank,i,id0,t)
        stats.append(front_checks(c,m,bank,i,patches))
        front.append(lighten(c))
        if i%50==49:print("checked native",i+1,flush=True)
    scene=NS(train_cameras={4:front},test_cameras={4:[]},resolution_scales=[4])
    scene.getTrainCameras=lambda:scene.train_cameras[4]
    scene.getTestCameras=lambda scale=4:scene.test_cameras[scale]
    # Stream actual side cameras through add_side_cameras, retaining only metadata.
    physical=m.front.PhysicalViews
    rows=m.front.read_views(cfg.front3_views,cfg.front3_views_sha256)
    t0=rows[0,CAM[0]]["frame_timestamp_us"]/1e6
    ts=read(R/"inputs/explicit_timeline.json")["frames"]
    for key,row in rows.items():
        assert row["frame_timestamp_us"]==ts[key[0]]["timestamp_micros"]
        assert abs(row["model_timestamp"]-(-1.98+.2*(row["timestamp_s"]-t0)))<1e-12
        assert row["input_sha256"]["image"]==row["sha256"]
        for k,h in row["input_sha256"].items():assert digest(Path(row[k]))==h,(key,k)
    side=[]
    class Stream(physical):
        def camera(self,raw,name,*,supervision=True):
            c=super().camera(raw,name,supervision=supervision)
            row=rows[raw,name]
            assert c.timestamp==row["model_timestamp"] and m.front.observation_key(c)==(raw,name)
            assert c.uid==199+2*raw+CAM.index(name)-1 and not c.legacy_front
            valid=c.valid_pixels[0].numpy()
            lab=c.objects
            dep=c.pts_depth[0].numpy()
            assert dep.shape==lab.shape==valid.shape==(320,480)
            assert np.array_equal(c.observed_dynamic_mask[0].numpy()>0,np.isin(lab,ACTORS))
            assert (lab[~valid]==255).all() and not dep[~valid].any()
            assert np.isin(lab[valid],[0,*ACTORS]).all()
            p,q,av=bank.pose_for(c)
            assert torch.isfinite(p).all() and torch.isfinite(q).all()
            side.append(dict(raw=raw,camera=name,valid=int(valid.sum()),actor4=int((lab==4).sum()),
                             measured=int(((dep>.5*bank.scale)&(dep<80*bank.scale)).sum())))
            return lighten(c)
    m.front.PhysicalViews=Stream
    try:m.front.add_side_cameras(scene,cfg,bank.transform)
    finally:m.front.PhysicalViews=physical
    cams=scene.getTrainCameras()
    assert tuple(map(m.front.observation_key,cams))==scope
    assert set(c.uid for c in cams)==set(range(597))
    frozen=m.sgcm.freeze_training_views(cams)
    assert len({f["id"] for f in frozen})==597
    sampler=m.hybrid.CameraSampler(cfg.seed,cams)
    ids0=[]
    for _ in range(587):
        c,shift=sampler.select(cams,.5,.02)
        ids0.append(c.uid)
    replay=m.hybrid.CameraSampler(cfg.seed,cams)
    replay.restore(sampler.capture())
    for _ in range(20):
        c,s=sampler.select(cams,.5,.02)
        d,t=replay.select(cams,.5,.02)
        assert c is d and s==t
        ids0.append(c.uid)
    assert len(set(ids0[:597]))==597
    return dict(train_raws=len(ids),native=len(stats),side=len(side),unique=len(frozen),same_image=len(scope),
        historical_training_times=160,former_holdout_now_training=39,
        native_079=stats[79],native_actor4=sum(row["owner4"] for row in stats),
        side_valid=sum(row["valid"] for row in side),side_measured=sum(row["measured"] for row in side),
        verified_physical_files=sum(len(row["input_sha256"]) for row in rows.values()),
        native_measured=sum(row["measured"] for row in stats),sampling_cycle=597,sampler_restore_steps=20,
        physical_clock="(timestamp_s - first_frame_s) / 5 - 1.98",native_clock="raw * .02 - 1.98",
        native_summary_sha256=sha(packed(stats)),side_summary_sha256=sha(packed(side)))
def confidence_contract(m,cfg,bank):
    path=R/"base_code/confidence.py"
    src=ast.parse(path.read_text())
    method=next(n for n in ast.walk(src) if isinstance(n,ast.FunctionDef) and n.name=="__init__" and "scene" in [a.arg for a in n.args.args])
    check=next(n for n in method.body if isinstance(n,ast.Assert))
    neighbors=next(n for n in ast.walk(method) if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="neighbors")
    cells=m.common.SAME_IMAGE
    ctx={"cameras":dict.fromkeys(cells),"camera_names":CAM}
    exec(compile(ast.Module([check],type_ignores=[]),"confidence_keys","exec"),ctx)
    code=compile(ast.Module([neighbors],type_ignores=[]),"confidence_neighbors","exec")
    for raw,name in cells:
        ctx.update(raw=raw,name=name)
        exec(code,ctx)
        assert len(ctx["neighbors"])==4
        if raw==79:assert ctx["neighbors"]==[78,80,77,81]
    assert bank.train_raws==TRAIN and list(bank.residual.shape)==[199,16,6]
    for i in TRAIN:assert bank.residual_at(i).data_ptr()==bank.residual[i].data_ptr()
    return dict(keys=len(cells),times=len(bank.train_raws),neighbors_079=[78,80,77,81],
                residual_shape=list(bank.residual.shape),maps="rebuild at training setup, no legacy cache reused")
def main():
    assert sys.argv[1:] in ([],["--write"])
    a.space()
    patches=check_bindings()
    m=loader_modules()
    cfg=OmegaConf.load(R/"config_C.json")
    bank=m.bank.TrackBank(cfg)
    seed=test_seed(bank)
    conf=confidence_contract(m,cfg,bank)
    print("seed and coverage checked",flush=True)
    views=test_all(m,cfg,bank,patches)
    assert not torch.cuda.is_initialized()
    result=dict(status="PASS_CPU_DATA",cuda=False,initial_sha256=digest(INIT),fixed_sha256=digest(FIX) if patches else None,
                protocol_sha256=digest(R/"protocol.json"),test_sha256=digest(Path(__file__)),build_sha256=digest(Path(a.__file__)),
                seed=seed,confidence=conf,views=views,patches=len(patches),added=sum(p["added"] for p in patches.values()),
                coverage="CPU loader, geometry, seed and sampler checks. Training, GPU maps and cold evaluation are separate.")
    if "--write" in sys.argv:
        a.save(X/("data_verified.json" if patches else "data_original_verified.json"),packed(result))
    print(packed(result).decode(),flush=True)
if __name__=="__main__":main()

