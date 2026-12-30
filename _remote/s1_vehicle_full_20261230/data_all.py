"""Build the full 199-time scene in a private tree. Use hyporender-cpu -IB.
prepare copies immutable inputs and adapts only the declared loader modules.
apply-fixed verifies paired front label patches and rebinds affected camera caches.
All destructive writes require the precise old digest. Never follows output links.
"""
import argparse, hashlib, io, json, os, shutil, sys
from pathlib import Path
if not __debug__:
    raise RuntimeError("Assertions required")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
import numpy as np
import cv2
from PIL import Image
cv2.setNumThreads(1)
W=Path("/root/autodl-tmp/_wsjob")
C=W/"s1_h35_20261227/coord"
D=C/"D/runtime"
X=W/"s1_vehicle_full_20261230"
R=X/"runtime"
F=X/"fixed"
V=C/"scene/views.json"
TRAIN=list(range(199))
CAM=("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT")
ACTORS=[2,3,4,8,10,11,12,13,14,18,19,20,21,23,24,26]
INST=Path("mask/mask_0/Annotations")
BIN=Path("dynamic_masks/dynamic_mask_0")
INIT=X/"data_initial.json"
FIX=X/"data_fixed.json"
PINS={
 "base_code/train_pair.py":"013ddd85226612776784aab41d8f4ade845a44598ac786d0b6ddeed1b8ba8326",
 "base_code/editable_models.py":"30615c55880e615e7c1e4181a84350d20024bd4a6e96d98dd7ea96a606aebe14",
 "base_code/front3_data.py":"0ecdf4460ddac5d63483df7967e66bcafacb9d1540ad1b7d410fc4b285021d2d",
 "base_code/pair_witness.py":"0a4f823ef728b342d75ae9daceb7e32a515ee0e29c110f127ac140494542ae44",
 "base_code/confidence.py":"7abf13e934c39325e5feda5362b0cd9c977b1bf5870765e9fbcf14f12cf6d761",
 "code/common.py":"dd83f0b9a072cab5415699a2acf41a888240f007e0721d12c64226d449e8e9f1",
 "config_C.json":"d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578",
 "cache/road_map.npz":"9d8bc19af4e690d3a7399b01ad63ad18c733ae48a0cb0a042d4b97f18501402f"}
EXTERNAL={V:"e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b",
 C/"scene/native_selection.json":"8a7b6155728166f68916e8e32e086595e28b50a53fd5dd176ab69f4d8c546a2e",
 C/"scene/native_capture_mask.npz":"589dd49e4af7160f868f12a18061d267fdff5abf98c93d0daee3de31e5fcf3fe"}
def sha(data):
    return hashlib.sha256(data).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2<<20),b""):
            h.update(b)
    return h.hexdigest()
def packed(o):
    return (json.dumps(o,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
def read(p):
    return json.loads(p.read_bytes())
def safe(p):
    assert X in p.parents and p.resolve()==p and not p.is_symlink(),str(p)
    if p.is_file():
        assert p.stat().st_nlink==1,str(p)
def save(p,data,old=None):
    safe(p)
    if p.exists():
        d=digest(p)
        if d==sha(data):return
        assert old is not None and d==old,("refuse overwrite",p)
    else:
        assert old is None,("source disappeared",p)
    t=p.with_name(f".{p.name}.{os.getpid()}.part")
    with t.open("xb") as f:
        f.write(data)
    assert digest(t)==sha(data)
    t.replace(p)
def space():
    for p in [Path("/"),X]:
        free=shutil.disk_usage(p).free
        assert free>13_000_000_000,(p,free)
def image(p):
    with Image.open(p) as f:
        a=np.array(f)
    assert a.dtype==np.uint8 and a.ndim==2,p
    return a
def paths(i):
    n=f"0065{i:03d}.png"
    return (Path("inputs")/INST/n,Path("inputs")/BIN/n,Path(f"cache/camera_{i:03d}.npz"))
def small(a):
    return cv2.resize(a,(480,320),interpolation=cv2.INTER_NEAREST)
def fields(lab):
    a=(lab>0).astype(np.uint8)
    dist=cv2.distanceTransform(a,cv2.DIST_L2,0)+cv2.distanceTransform(1-a,cv2.DIST_L2,0)
    return dict(labels=lab.astype(np.int16),accepted_labels=lab.astype(np.int16),edge=dist<=12,
                vehicle_region=cv2.dilate(a,np.ones((25,25),np.uint8))>0)
def originals():
    for p,h in EXTERNAL.items():assert digest(p)==h,p
    for k,h in PINS.items():assert digest(D/k)==h,k
def edits():
    return {
     "code/common.py":[
        ("TRAIN=[r for r in range(199) if r%5!=4];VAL=[r for r in range(199) if r%5==4]",
         "TRAIN=list(range(199));VAL=[]\nSAME_IMAGE=tuple((r,c) for r in TRAIN for c in ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'))")],
     "base_code/train_pair.py":[
        ("train=[r for r in range(199) if r%5!=4];test=[r for r in range(199) if r%5==4]",
         "train=list(range(199));test=[]\n    assert not args.eval and len(camera_names)==3 and len(train_views)==597"),
        ("audit={'train_count':len(train)", "audit={'same_image_views':597,'evaluation_scope':'training_fit_only','train_count':len(train)")],
     "base_code/editable_models.py":[
        ("self.body_boxes=[];self.body_by_raw={}","self.seed_body_boxes=[];self.body_boxes=[];self.body_by_raw={}"),
        ("if raw%5!=4:self.body_boxes.append(entry)",
         "self.body_boxes.append(entry)\n                        if raw%5!=4:self.seed_body_boxes.append(entry)  # Match the frozen B6 seed filter only."),
        ("self.train_raws=[r for r in range(199) if r%5!=4]","self.train_raws=list(range(199))"),
        ("torch.zeros(160,len(self.actor_ids),6","torch.zeros(len(self.train_raws),len(self.actor_ids),6"),
        ("if raw in self.train_lookup:return self.residual[self.train_lookup[raw]]\n        lower=max(r for r in self.train_raws if r<raw);upper=min(r for r in self.train_raws if r>raw)\n        w=(raw-lower)/(upper-lower)\n        return self.residual[self.train_lookup[lower]]*(1-w)+self.residual[self.train_lookup[upper]]*w",
         "return self.residual[self.train_lookup[raw]]"),
        ("Uses all reliable TRAINING body boxes, excludes the road/contact band.\n        No image-ray exclusion and no held-out masks/RGB/depth are used.",
         "Match the original B6 unscaled seed order. Use all 199 times for\n        scaled birth checks during training. Preserve the road/contact band."),
        ("for center,r,lo,hi,a in self.body_boxes:",
         "for center,r,lo,hi,a in (self.seed_body_boxes if scales is None else self.body_boxes):")],
     "base_code/front3_data.py":[
        ("if (row['W'], row['H']) != (480, 320):",
         "if row['train'] is not True:\n            raise ValueError(f'Unexpected holdout for {key}')\n        if (row['W'], row['H']) != (480, 320):"),
        ("for camera in front_train + front_test:",
         "assert not front_test and sorted(map(raw_of,front_train))==list(range(199))\n    for camera in front_train:")],
     "base_code/confidence.py":[
        ("(raw, name) for raw in range(199) if raw % 5 != 4 for name in camera_names",
         "(raw, name) for raw in range(199) for name in camera_names"),
        ("path = Path(args.model_path) / 'training_confidence.pt'",
         "assert len(serial)==len(self.rows)==len(scene.getTrainCameras())==597\n        path = Path(args.model_path) / 'training_confidence.pt'"),
        ("'heldout_frames_used': 0,","'heldout_frames_used': 0, 'train_times':199, 'split':'all_199',")],
     "base_code/pair_witness.py":[
        ("assert not np.any(raw%5==4)","assert not np.any(raw%5==4)  # Frozen B6 PLY acquisition support only."),
        ("source_points=[];colors=[];source_raw=[]","assert len(cams)==199 and set(cache)==set(range(199))\n    source_points=[];colors=[];source_raw=[]")]}
def code_bytes():
    out={}
    for k,changes in edits().items():
        s=(D/k).read_text()
        for before,after in changes:
            assert s.count(before)==1,(k,before)
            s=s.replace(before,after)
        compile(s,k,"exec")
        out[k]=s.encode()
    return out
def view_config():
    views=read(V)
    assert len(views)==597 and {(v["raw"],v["camera"]) for v in views}=={(i,c) for i in TRAIN for c in CAM}
    for v in views:
        assert v["train"]==(v["raw"]%5!=4 and not 60<=v["raw"]<=71 and not 150<=v["raw"]<=161)
        v["train"]=True
    data=packed(views)
    cfg=read(D/"config_C.json")
    assert cfg["dynamic_actor_ids"]==ACTORS and cfg["seed"]==0
    cfg.update(source_path=str(R/"inputs"),model_path=str(X/"output"),editable_root=str(R/"evidence"),
               editable_contract=str(R/"protocol.json"),front3_views=str(R/"views.json"),
               front3_views_sha256=sha(data),eval=False)
    spec=cfg["followup_scene_spec"]
    spec["source_path"]=cfg["source_path"]
    spec["actor_ply_paths"]=[str(R/"inputs"/Path(p).name) for p in spec["actor_ply_paths"]]
    return {"views.json":data,"config_C.json":packed(cfg)}
def clone():
    safe(R)
    if not R.exists():
        R.mkdir()
        for k in ("code","base_code","engine","inputs"):
            shutil.copytree(D/k,R/k,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        (R/"evidence").mkdir()
        shutil.copyfile(D/"evidence/actor_roster.json",R/"evidence/actor_roster.json")
        (R/"cache").mkdir()
        for i in TRAIN:
            a,b,k=paths(i)
            shutil.copyfile(D/k,R/k)
    rd=R/"cache/road_map.npz"
    if not rd.exists():save(rd,(D/"cache/road_map.npz").read_bytes())
    safe(rd)
    assert digest(rd)==PINS["cache/road_map.npz"]
def init_record():
    paths0=[Path("inputs")/p.name for p in sorted((D/"inputs").glob("*.ply"))]
    assert len(paths0)==17
    paths0 += [Path(p) for p in ("evidence/actor_roster.json","cache/road_map.npz","inputs/s1_dz.json",
                               "inputs/transform_matrix.txt","inputs/explicit_timeline.json")]
    assets={}
    for k in paths0:
        safe(R/k)
        assert digest(D/k)==digest(R/k),k
        assets[str(k)]=dict(source=str((D/k).resolve()),sha256=digest(R/k))
    rows={}
    for i in TRAIN:
        for k in paths(i):
            safe(R/k)
            rows[str(k)]=digest(R/k)
            assert rows[str(k)]==digest(D/k),k
    return dict(schema="full199.data.v1",source=str(D),inputs=assets,front=rows,
                external={str(p):h for p,h in EXTERNAL.items()},
                loader={k:digest(R/k) for k in [*edits(),"views.json","config_C.json"]},
                originals=PINS)
def protocol(fixed=None):
    return packed(dict(schema="full199.protocol.v1",scene="waymo-val-065",train_raws=TRAIN,train_views=597,
        validation_raws=[],validation_views=0,cameras=CAM,
        evaluation=dict(scope="training_fit_only",times=199,views=597,unseen_claim=False),
        creation=dict(source=str(D),static_dynamic_ply="original B6 160 acquisition times",
                      original_seed_filter="same reliable B6 acquisition boxes, frozen native capture mask and ordered road_map",
                      pose_parameters=199,birth_box_times=199,train_confidence="rebuild for all 597 views"),
        original_view_metadata="140 marked train (two additional blocks false), B6 used 160 via native loader",front="native timeline 199",side="physical exposure timeline 398",
        initial_manifest_sha256=digest(INIT),fixed_manifest_sha256=fixed,views_sha256=digest(R/"views.json")))
def prepare():
    if FIX.exists():raise RuntimeError("Fixed data already bound; use test_data_all.py")
    originals()
    clone()
    for k,b in {**code_bytes(),**view_config()}.items():
        save(R/k,b,PINS.get(k) if (R/k).exists() else None)
    save(INIT,packed(init_record()))
    save(R/"protocol.json",protocol())
    print(json.dumps(dict(status="PREPARED",train_views=597,initial_sha256=digest(INIT),protocol=digest(R/"protocol.json"))))
def corrections():
    safe(F)
    files={p.name for p in (F/INST).glob("*.png")}
    assert files=={p.name for p in (F/BIN).glob("*.png")}
    raws=[i for i in TRAIN if paths(i)[0].name in files]
    assert len(raws)==len(files)==29 and 79 in raws
    rows=[]
    for i in raws:
        a,b,k=paths(i)
        ia=F/INST/a.name
        ib=F/BIN/b.name
        safe(ia);safe(ib)
        la,lb=image(ia),image(ib)
        if la.shape==(320,480):
            la=cv2.resize(la,(1920,1280),interpolation=cv2.INTER_NEAREST)
            buf=io.BytesIO()
            Image.fromarray(la).save(buf,format="PNG")
            ba=buf.getvalue()
        else:ba=ia.read_bytes()
        assert la.shape==(1280,1920) and lb.shape==(320,480)
        t=small(la)
        u=small(image(D/a));v=image(D/b)
        add=(u!=t)
        assert add.any() and np.array_equal(add,lb!=v)
        assert not u[add].any() and not v[add].any() and (t[add]==4).all() and (lb[add]==255).all()
        with np.load(D/k,allow_pickle=False) as src:
            data={j:src[j] for j in src.files}
        for name,expected in fields(u).items():
            assert np.array_equal(data[name],expected),(i,name)
        data.update(fields(t))
        buf=io.BytesIO()
        np.savez_compressed(buf,**data)
        payload={str(a):ba,str(b):ib.read_bytes(),str(k):buf.getvalue()}
        rows.append((dict(raw=i,added=int(add.sum()),before=int((u==4).sum()),after=int((t==4).sum()),
                          input_sha256=[digest(ia),digest(ib)],
                          output_sha256={p:sha(b) for p,b in payload.items()}),payload))
    return rows
def verify_loader(initial):
    for k,d in initial["loader"].items():
        safe(R/k)
        assert digest(R/k)==d,k
    for k,row in initial["inputs"].items():
        safe(R/k)
        assert digest(R/k)==row["sha256"],k
def apply_fixed():
    originals()
    initial=read(INIT)
    verify_loader(initial)
    rows=corrections()
    plan=packed(dict(schema="full199.fixed.v1",initial_sha256=digest(INIT),root=str(F),actor=4,
                     rule="front native nearest; paired 0 to 4 and 0 to 255 on identical pixels",
                     rows=[row for row,_ in rows],added=sum(row["added"] for row,_ in rows)))
    before=protocol()
    after=protocol(sha(plan))
    current=(R/"protocol.json").read_bytes()
    assert current in (before,after)
    if FIX.exists():assert FIX.read_bytes()==plan
    out={k:v for row,_ in rows for k,v in row["output_sha256"].items()}
    for k,h in initial["front"].items():
        safe(R/k)
        assert digest(R/k) in (h,out.get(k)),k
    for row,updates in rows:
        for k,b in updates.items():
            save(R/k,b,initial["front"][k])
    save(FIX,plan)
    save(R/"protocol.json",after,sha(before))
    print(json.dumps(dict(status="FIXED",changed=len(rows),added=read(FIX)["added"],
                          receipt=digest(FIX),protocol=digest(R/"protocol.json"))))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","apply-fixed"))
    mode=parser.parse_args().mode
    space()
    if mode=="prepare": prepare()
    else:apply_fixed()

