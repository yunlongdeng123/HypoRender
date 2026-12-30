"""Reproduce the scene 065 black car diagnosis from signed local observations.
Run with hyporender-cpu -IB mask_report.py [--write]. Without --write, only check.
The seven paired RGB plates and the offline HTML remain outside the code tree.
"""
import os, sys, hashlib, json, shutil, subprocess, re, argparse
from pathlib import Path
if not __debug__:
    raise RuntimeError("Assertions required")
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.dont_write_bytecode=True
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
if os.nice(0)<19:os.nice(19-os.nice(0))
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np, cv2
import continuity as cont
cv2.setNumThreads(1)
W=Path("/root/autodl-tmp/_wsjob")
JOB=W/"s1_blackcar_20261230"
OUT=JOB/"review"
FULL=W/"s1_vehicle_full_20261230"
D=W/"s1_h35_20261227/coord/D/runtime"
JPG=W/"OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065/images"
SAMPLES=[77,78,79,80,81,82,97]
FR,RT="CAM_FRONT","CAM_FRONT_RIGHT"
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def text(d):return json.dumps(d,ensure_ascii=False,separators=(",",":"),allow_nan=False)
def checks():
    src={}
    for key in ("continuity","supervision","verified_repair","repair","attribution"):
        src[key]=read(HERE/(key+".json"))
    c,s,v,r,t=src.values()
    assert c["track"]==s["track"]==t["track"]==r["track"]=="FDoqPvKui7wiOzIdTqqYiw"
    assert c["train_id"]==s["owner_id"]==t["owner"]==v["actor"]==r["actor"]==4
    assert c["script"]==digest(HERE/"continuity.py")
    assert s["script"]==digest(HERE/"supervision.py") and s["status"]=="PASS_RECONSTRUCTION"
    assert t["source"]==digest(HERE/"attribution.py") and t["status"]=="PASS"
    assert v["method_sha"]==r["source"]==digest(HERE/"repair.py")
    assert len(r["rows"])==29 and v["all"]["px"]==r["changed"]==22453
    assert len(v["rows"])==len(c["scans"])==199
    assert [x["raw"] for x in s["frames"]]==[78,79,80]
    assert [x["front"]["actual_optimizer_draws"] for x in s["frames"]]==[21,0,21]
    assert [x["front_right"]["actual_optimizer_draws"] for x in s["frames"]]==[21,0,21]
    assert all(x["front"]["camera_cache_labels_different_px"]==0 and x["front_right"]["box_projection"]["mismatch_a3_px"]==0 for x in s["frames"])
    assert s["train_feature_channel"]==7
    rows=[]
    for i,y in enumerate(v["rows"]):
        f=c["views"][FR][i];z=c["views"][RT][i];b=c["front_right"][i];q=c["scans"][i]
        assert i==y["raw"]==f["raw"]==z["raw"]==b["raw"]==q["raw"]
        assert y["old"]==f["hit"] and y["visible"]==f["visible"] and y["common"]==b["common"] and y["old_both"]==b["both"]
        assert 0<=y["old"]<=y["new"]<=f["visible"] and 0<=y["old_both"]<=y["new_both"]<=b["common"]
        assert f["split"]==z["split"]==("held" if i%5==4 else "train")
        rows.append(dict(**y,front_px=f["label_px"],right_px=z["label_px"],right_hit=z["hit"],right_n=z["visible"],
                     split=f["split"],loc=q["center_ego"],cross=b["right_only"],other=sum(f["other_ids"].values()),
                     front_blocked=f["external_blocked"],front_cut=f["local_depth_cut"],elevated=q["elevated"]))
    for name,group in [("all",rows),("changed",[x for x in rows if x["px"]])]:
        assert all(sum(x[k] for x in group)==n for k,n in v[name].items())
    record={x["raw"]:x for x in r["rows"]}
    assert set(record)=={i for i,x in enumerate(rows) if x["px"]}
    fixed=read(FULL/"data_fixed.json")
    assert [(x["raw"],x["added"]) for x in fixed["rows"]]==[(x["raw"],x["added"]) for x in r["rows"]]
    for i,x in record.items():
        assert x["before"]==rows[i]["front_px"] and x["after"]-x["before"]==x["added"]==rows[i]["px"]
        for sub in ("mask/mask_0/Annotations","dynamic_masks/dynamic_mask_0"):
            rel=Path(sub)/f"0065{i:03}.png"
            assert digest(D/"inputs"/rel)==x[sub]["source"]
            assert digest(FULL/"fixed"/rel)==digest(FULL/"runtime/inputs"/rel)==x[sub]["result"]
    sparse=[]
    for name,result in t["arm_results"].items():
        assert re.fullmatch("[A-Za-z0-9_]+",name)
        h=result["frames"]["079"]["primary"]
        assert h["beams"]==313
        sparse.append(dict(tag=name,n=h["beams"],both=h["both_hit"],deleted=h["after_delete_both_hit"],
                           coverage=h["after_delete_both_covered"],front=h["front"]["mean"],right=h["right"]["mean"]))
    hashes={k+".json":digest(HERE/(k+".json")) for k in src}
    info=dict(rows=rows,all=v["all"],changed=v["changed"],track=c["track"],sparse=sparse,
       supervised=[dict(raw=x["raw"],draws=x["front"]["actual_optimizer_draws"],
               static=x["front"]["front_crossgrid"]["inner_as_static_rgb_px"],
               depth=x["front"]["front_crossgrid"]["inner_as_static_depth_px"]) for x in s["frames"]],
       hashes=hashes)
    return info
def dense(info):
    info["regions"]=[]
    for path in sorted(HERE.glob("dense_*.json")):
        h=read(path);tag=h["tag"]
        assert re.fullmatch("[A-Za-z0-9_]+",tag) and path.name==f"dense_{tag}.json"
        assert h["status"]=="PASS" and h["actor"]==4 and h["views"]==597 and h["updates"]==0
        assert h["rectified_out_of_frame"]==[114,115]
        assert all(h["pins"][f]==digest(HERE/f) for f in ("dense.py","repair.json","verified_repair.json"))
        manifest=JOB/tag/"manifest.json"
        if manifest.exists():assert digest(manifest)==h["manifest_sha256"]
        groups={}
        for view,group in h["regions"].items():
            for key,z in group.items():
                assert z["n"]>0 and z["views"]>0 and z["max_closure"]<2e-4
                assert abs(sum(z[k] for k in ("owner","static","other","environment"))-1)<2e-4
                groups[view+"."+key]={k:z[k] for k in ("n","views","owner","static","other","environment","delete_change","delete_clear")}
        assert "raw079.repair" in groups and "front.repair" in groups and "right.body_proxy" in groups
        assert groups["front.repair"]["views"]==27
        info["regions"].append(dict(tag=tag,groups=groups,manifest=h["manifest_sha256"]))
        info["hashes"][path.name]=digest(path)
def runs(mask):
    out=[]
    for i,row in enumerate(mask):
        d=np.flatnonzero(np.diff(np.r_[0,row.astype("i"),0]))
        for l,r in d.reshape(-1,2):out.extend([i,int(l),int(r-l)])
    assert sum(out[2::3])==int(mask.sum())
    return out
def indices(xy):
    assert np.all((xy>=0)&(xy<[480,320]))
    a=(xy[:,0]+480*xy[:,1]).tolist()
    assert len(a)==len(set(a))
    return a
def jpeg(i,row):
    # Upper cell = native front pixels. Lower cells = rectified right, raw right.
    front=cv2.imread(str(JPG/f"{i:03}_0.jpg"))
    right=cv2.imread(str(JPG/f"{i:03}_2.jpg"))
    assert np.array_equal(front,cv2.imread(str(D/f"inputs/image/image_0/0065{i:03}.png")))
    assert front.shape==right.shape==(1280,1920,3)
    k=np.array(row["K"])
    dist=np.array(read(cont.D/"calibration.json")[RT]["source_distortion"])
    mx,my=cv2.initUndistortRectifyMap(np.diag([4.,4.,1.])@k,dist,None,np.diag([2.,2.,1.])@k,(960,640),cv2.CV_32FC1)
    rect=cv2.remap(right,mx,my,cv2.INTER_LINEAR)
    assert np.array_equal(rect[::2,::2],cv2.imread(row["image"]))
    assert digest(Path(row["image"]))==row["input_sha256"]["image"]
    plate=np.vstack((front,np.hstack((rect,cv2.resize(right,(960,640),interpolation=cv2.INTER_AREA)))))
    ok,data=cv2.imencode(".jpg",plate,[cv2.IMWRITE_JPEG_QUALITY,91,cv2.IMWRITE_JPEG_OPTIMIZE,1])
    assert ok and cv2.imdecode(data,1).shape==(1920,1920,3)
    return data.tobytes()
def pictures(info):
    seen={}
    project=cont.project
    def wrapped(v,*args,**kw):
        a=project(v,*args,**kw)
        if v["camera"] in (FR,RT):seen[v["raw"],v["camera"]]=a[1:3]
        return a
    cont.project=wrapped
    try:sub=cont.scan(SAMPLES)
    finally:cont.project=project
    views={(v["raw"],v["camera"]):v for v in read(Path(read(D/"config_C.json")["front3_views"]))}
    images={}
    info["pics"]={}
    for j,i in enumerate(SAMPLES):
        y=info["rows"][i]
        f=cont.view_masks(views[i,FR],i,1,hashlib.sha256())[0]==4
        r=cont.view_masks(views[i,RT],i,3,hashlib.sha256())[0]==4
        assert int(f.sum())==y["front_px"] and int(r.sum())==y["right_px"]
        p=FULL/f"fixed/mask/mask_0/Annotations/0065{i:03}.png"
        post=cv2.imread(str(p),0)[::4,::4]==4 if p.exists() else f
        add=post&~f
        assert not (f&~post).any() and int(add.sum())==y["px"]
        fi,fp=seen[i,FR];ri,rp=seen[i,RT]
        common,ix,iy=np.intersect1d(fi,ri,return_indices=True)
        assert len(common)==y["common"] and len(fp)==y["visible"] and len(rp)==y["right_n"]
        old=f[fp[:,1],fp[:,0]]
        new=post[fp[:,1],fp[:,0]]
        rt=r[rp[:,1],rp[:,0]]
        assert int(old.sum())==y["old"] and int(new.sum())==y["new"] and int(rt.sum())==y["right_hit"]
        assert int((old[ix]&rt[iy]).sum())==y["old_both"] and int((new[ix]&rt[iy]).sum())==y["new_both"]
        assert sub["views"][FR][j]["raw"]==i
        path=f"raw{i:03}.jpg"
        images[path]=jpeg(i,views[i,RT])
        info["pics"][i]=dict(path=path,sha256=sha(images[path]),old=runs(f),add=runs(add),right=runs(r),
                           fp=indices(fp),rp=indices(rp),fc=indices(fp[ix]),rc=indices(rp[iy]))
    return images
def put(path,blob):
    assert path.parent==OUT and path.resolve()==path and not path.is_symlink()
    if path.exists():
        if path.read_bytes()==blob:return
        assert path.name=="index.html" and b'<meta name="generator" content="scene065-mask-report">' in path.read_bytes()
    temp=path.with_name(path.name+f".{os.getpid()}.wip")
    with temp.open("xb") as f:f.write(blob)
    assert digest(temp)==sha(blob)
    temp.replace(path)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    assert OUT.resolve()==OUT and all(shutil.disk_usage(d).free>10_050_000_000 for d in (JOB,Path("/")))
    info=checks()
    dense(info)
    images=pictures(info)
    template=(HERE/"mask_page.html").read_text()
    assert template.count("{{DATA}}")==1
    html=template.replace("{{DATA}}",text(info).replace("<","\\u003c"))
    code=html.rsplit("<script>",1)[1].split("</script>")[0]
    subprocess.run(["node","--check"],input=code,text=True,check=True)
    if args.write:
        OUT.mkdir(exist_ok=True)
        for path,b in images.items():put(OUT/path,b)
        put(OUT/"index.html",html.encode())
    print(text(dict(folder=str(OUT),write=args.write,samples=SAMPLES,dense=[r["tag"] for r in info["regions"]],
                    html_sha256=sha(html.encode()),html_bytes=len(html.encode()),jpeg_bytes=sum(map(len,images.values())))))
if __name__=="__main__":main()

