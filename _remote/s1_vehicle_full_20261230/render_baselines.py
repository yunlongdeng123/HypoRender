#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Render historical 480-training-view controls for review on the 597 physical cameras.
Use the drivingeditor Python interpreter (-IB). --check only reads evidence and never initializes CUDA.
    python -IB render_baselines.py --check
    python -IB render_baselines.py Q10 --check
    EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id) CUDA_VISIBLE_DEVICES=0 python -IB render_baselines.py Q10 --gpu
Score a completed export in a separate CPU process:
    python -IB full_eval.py /root/autodl-tmp/_wsjob/s1_vehicle_full_20261230/Q10 --write
Q10 is tied to its independent audit and the original nonzero controller exit.
No fallback state, fitting, optimization, response correction or new-training input is used.
"""
import argparse,sys,os,tempfile,hashlib,json,time,shutil
from pathlib import Path
from types import SimpleNamespace
if not __debug__:raise RuntimeError("Assertions required")
if "--gpu" not in sys.argv:os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
if os.nice(0)<19:os.nice(19-os.nice(0))
avail=sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0,{avail[max(0,len(avail)-3)]})
sys.dont_write_bytecode=True
SRC=Path(__file__).resolve()
HERE=SRC.parent
def smallsha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
RH="7ca6f6f13c7de892b65c32f84b742f5efea9a6ab40d52a64638c3306aaa54ecf"
FE="f5a9cf2fc0ac5051edfa0747f3befe72fa954fe1efc2e3de67ea949ff02d66bf"
assert smallsha(HERE/"render_hist597.py")==RH
sys.path.insert(0,str(HERE))
import render_hist597 as h
h.cv2.setNumThreads(1)
read,sha=h.read,h.sha
# trial label, historical job, 10K complete state, 117-view manifest, closing evidence.
PINS={
 "L10":("B0","s1_vehicle_lr_20261228",
    "7e80f5a3cd871f4cf956935dd12a9ff15823a92913a45d2d53798558f70bbd98",
    "22cd8d6f7244fd9a626e53669a40bd6b94acb561396abc02030e290575991e3a",
    "cd14850e395b20956a5d2787a8aab187b491a2e1a247973b00a3545fd21dbbe1"),
 "K10":("B1","s1_vehicle_knn_20261229",
    "f2556541e1e3b3dd38e6bb6fdee4610256dec02357e2984481616df4ac6c4822",
    "93ba6395e9918143331fe2ffe5d92671e047642e946206655fd1cb2cbc974039",
    "18ddde3416489bbc6766d81d3871d466198939b59c0921d21079f71d82a452b5"),
 "P10":("B2","s1_vehicle_staged_20261229",
    "6dc0db5d996c38e6df481b3b6ef11e72163ea91f064c2fd0bdcad89e91ba95ec",
    "570cf5e721e6a9a2b1d71d1260507c1caa43b99b8fe0be5b74a94cae00807568",
    "a2f09a7b808fe2cec16ef22a5abc4a8956aaf685135f217ed667be983a8f8a57"),
 "Q10":("B1+B2","s1_vehicle_joint_20261229",
    "602e4e9ba8c7aa3a858941fb3ad3d11bf6fc1362ceb95c2c00d2e16565bf275d",
    "2ddc5389be7651d85a280fddd60aed250318ceb324849181e321bb7a53bb7ff2",
    "fc3dda6d1e5c297b68cbc9a8102adaa7086d41279646242a3aaaab30bfd28515")}
DRAWS="bd4b098c3fbae110e3e7cd71249fb7dd1a8660f7dffecaf61134747d14c952f1"
TRAIN="98972472e701165c38245b71ac4f046f2963423b1d77c48e299bf24410d3efc9"
def paths(tag):
    label,job,*_=PINS[tag]
    j=h.W/job
    f=j/"scale_z/10000"
    old=j/(tag[0]+"05")/"job"
    return SimpleNamespace(label=label,job=j,folder=f,run=f/"run",score=j/"score"/tag,out=h.WORK/tag,
        ck=f/"run/complete_010000.pt",p5=old/"formal_SH/complete_005000.pt",p2=old/"formal_R/complete_002000.pt")
def state(path,method,step,check_bytes):
    cert=path.with_suffix(".pt.json")
    assert cert.resolve()==cert
    o=read(cert)
    assert (o["status"],o["method"],o["step"])==("COMPLETE_STATE_SAVED",method,step)
    if check_bytes:
        assert path.resolve()==path and path.stat().st_size==o["bytes"] and sha(path)==o["sha256"],path
    return o
def recovery(p,m,h10,manifest,receipt):
    assert not (p.folder/"receipt.json").exists()
    path=p.job/"recovery_q10/evaluation_q10.json"
    assert sha(path)==receipt==sha(h.R/p.job.name/"recovery_q10/evaluation_q10.json")
    q=read(path)
    assert q["status"]=="PASS_INDEPENDENT_Q10_EVALUATION" and not q["original_controller_receipt"]
    assert (q["original_exit"],q["new_optimizer_updates"],q["matched_draws"],q["step"],q["views"])==(1,0,10000,10000,117)
    assert q["checkpoint"]==h10 and q["manifest"]==manifest and q["original_hardware_check"]=="FAILED_GPU_OCCUPIED"
    audit=path.parent/"independent_q10.json"
    assert sha(audit)==q["audit_sha256"]=="d9ae71f638077f2dd4828f15b8c59a07289dd99f09042fe1b65a42cc4c80ecec"
    a=read(audit)
    assert a["status"]=="PASS_INDEPENDENT_CPU_AUDIT" and a["roundtrip"]["exact"]
    assert a["formal_checkpoint"]==h10 and a["manifest_sha256"]==manifest and a["draws_5001_10000"]==DRAWS
    assert a["parent_5000"]==m["parent"] and a["gate_sha256"]==m["gate"]
    for k,v in a["original_files"].items():assert sha(p.job/k)==v,k
    assert (p.job/"recover1.screen.exit").read_text().strip()=="0"
    return dict(type="independent_evaluation",path=str(path),sha256=receipt,audit=q["audit_sha256"],
                controller_exit=1,original_controller_receipt=False,hardware_check=q["original_hardware_check"])
def evidence(cap,tag,deep=False):
    label,job,h10,manifest,receipt=PINS[tag]
    p=paths(tag)
    assert p.ck.resolve()==p.ck and p.score.resolve()==p.score and p.out.resolve()==p.out
    cert=state(p.ck,"SH",10000,False)
    start=state(p.p2,"R",2000,deep)
    parent=state(p.p5,"SH",5000,deep)
    assert cert["sha256"]==h10 and p.ck.stat().st_size==cert["bytes"]
    assert start["origin"]==dict(mode="from_original_initialization",seed=0,base_train_step=0,pretrained_C_parameters_used=False)
    assert parent["origin"]==cert["origin"]==dict(mode="shared_exact_from_scratch_0_to_2K",
        source=str(p.p2),sha256=start["sha256"],shared_updates=2000,pretrained_C_parameters_used=False)
    m=read(p.folder/"stage.json")
    assert (m["status"],m["mode"],m["kind"])==("Z_TRAIN_COMPLETE","low","formal")
    assert (m["first"],m["last"],m["updates"],m["draws"])==(5001,10000,5000,DRAWS)
    assert m["counters"]["optimizer_updates"]==10000 and not m["counters"]["smoke"]
    assert m["sha256"]==m["states"]["10000"]==h10 and m["checkpoint"]==str(p.ck) and m["parent"]==parent["sha256"]
    assert m["gate"]==sha(m["gate_path"]) and m["controller"]==sha(h.R/job/"extend/driver.py")
    gate=read(m["gate_path"])
    assert gate["parent"]==m["parent"] and gate["mode"]=="low" and gate["cuda_s"]>=600
    assert gate["replayed"]==11 and gate["max_loss_abs"]<1.e-6
    assert sha(p.run/"loaded_protocol.json")==TRAIN
    proto=read(p.run/"loaded_protocol.json")
    assert proto["train_raws"]==[i for i in range(199) if i%5!=4] and proto["validation_raws"]==list(range(4,199,5))
    assert (proto["train_views"],proto["validation_views"],proto["camera_names"])==(480,117,list(h.CAMS))
    for k,path in [("child_record","verified_z.json"),("log","steps.jsonl"),("proof","finished.json")]:
        assert m[k]==sha(p.run/path)
    assert all(m[k]==v for k,v in read(p.run/"verified_z.json").items())
    done=read(p.run/"finished.json")
    assert done["status"]=="TRAIN_CHECKPOINT_COMPLETE" and done["phase"]=="formal" and done["method"]=="SH"
    assert done["step"]==10000 and done["checkpoint"]==str(p.ck) and done["origin"]==cert["origin"] and done["counters"]==m["counters"]
    fp=p.score/"manifest.json"
    assert sha(fp)==manifest
    hist=cap.z.verify(p.score,"10000",full=deep)
    assert hist["formal"] and hist["checkpoint_path"]==str(p.ck) and hist["checkpoint"]==h10 and hist["step"]==10000
    assert hist["cameras"]==list(h.CAMS) and hist["views"]==117 and hist["runtime"]==str(cap.z.R)
    if tag=="Q10":
        provenance=recovery(p,m,h10,manifest,receipt)
    else:
        rp=p.folder/"receipt.json"
        assert sha(rp)==receipt
        rec=read(rp)
        assert all(rec[k]==v for k,v in m.items()) and rec["evaluation"]==manifest and rec["finished"]
        provenance=dict(type="controller_receipt",sha256=receipt,path=str(rp),controller_exit=0,original_controller_receipt=True)
    assert int((p.job/"extend.exit").read_text())==provenance["controller_exit"]
    return dict(step=10000,tag=tag,checkpoint=h10,checkpoint_path=str(p.ck),historical_manifest=str(fp),
        source_manifest=manifest,training_views=480,training_split="historical_480",runtime=str(cap.z.R),
        views_path=str(h.VIEWS),views_sha=hist["views_sha"],physical=True,legacy_front=False,optimizer_updates=0,
        source=hist["source"],binding=hist["binding"],plan=hist["plan"],review_only=True,
        trial=label,controller_evidence=provenance,seed_2k=start["sha256"],parent_5k=m["parent"],
        baseline_route=sha(SRC),training_protocol=TRAIN,extension_draws=DRAWS)
def check(cap,torch,tags):
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    import full_eval as fe
    assert fe.SRC==HERE/"full_eval.py" and fe.ALL==h.ALL and fe.HELD==h.HELD
    scene=fe.scene()
    for tag in tags:
        p=paths(tag)
        meta=evidence(cap,tag,True)
        hist=h.reference(meta)
        root,keys,files,proof=fe.source(p.score,scene)
        assert root==p.score and keys==h.HELD and proof["checkpoint"]==meta["checkpoint"] and proof["training_views"]==480
        rows,T=h.geometry(read(h.VIEWS),meta)
        assert T.shape==(4,4)
        grid=h.np.zeros((640,960,2),"f")
        for index,key in enumerate(h.ALL):
            row=rows[key]
            v=h.row_base(row,index)
            K=row["K"]
            lo=SimpleNamespace(image_width=480,image_height=320,legacy_front=False,raw=key[0],camera_name=key[1],
                fx=K[0][0],fy=K[1][1],cx=K[0][2],cy=K[1][2],timestamp=row["model_timestamp"],full_proj_transform=None)
            hi=cap.n.hi_camera(lo,grid,row)
            assert [hi.fx,hi.fy,hi.cx,hi.cy]==[v["K"][0][0],v["K"][1][1],v["K"][0][2],v["K"][1][2]]
            assert hi.timestamp==v["model_timestamp"] and not hi.legacy_front and (hi.image_width,hi.image_height)==(960,640)
        total=0
        for k in keys:
            f=h.name(k);path=root/f;pin=files[f]["native"]
            rgb=h.image(path,pin)
            assert h.replay(rgb,k,hist)["max"]==0
            if k==keys[0]:
                assert h.np.array_equal(cap.n.to8(rgb.astype("f")/255),rgb)
                assert h.digest(h.png(rgb))==pin
            total+=path.stat().st_size
        if (p.out/"manifest.json").is_file():
            h.verify(p.out,meta)
            assert fe.source(p.out,scene)[1]==h.ALL
        print("CPU_BASELINE_PASS",json.dumps(dict(tag=tag,control=p.label,origin=meta["controller_evidence"]["type"],
             controller_exit=meta["controller_evidence"]["controller_exit"],state_10k=meta["checkpoint"],training=480,
             old_native_117=total,projected_597_bytes=round(total*597/117),physical_cam_count=len(h.ALL),
             historical_seconds=hist[1]["elapsed"],verified_checkpoints=[2000,5000,10000],cuda=False,writes=0)),flush=True)
    assert not torch.cuda.is_initialized()
def gpu(cap,tail,torch,tag):
    p=paths(tag)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and os.environ.get("EXPECTED_BOOT")==cap.f.boot()
    assert not torch.cuda.is_initialized() and "H35_LOCK" not in os.environ and "Z_SCALE_LOCK" not in os.environ
    meta=evidence(cap,tag)
    if (p.out/"manifest.json").exists():
        assert cap.f.verify(p.ck,10000)["sha256"]==meta["checkpoint"]
        h.verify(p.out,meta)
        print("ALREADY_PASS",tag,sha(p.out/"manifest.json"),flush=True)
        return
    with cap.e.slot():
        h.space(1_700_000_000)
        assert cap.f.verify(p.ck,10000)["sha256"]==meta["checkpoint"]
        assert evidence(cap,tag)==meta and not torch.cuda.is_initialized()
        print("IDLE",tail.idle(),flush=True)
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        start=time.monotonic()
        with tempfile.TemporaryDirectory(prefix=".control-"+tag+"-",dir=h.WORK) as tmp:
            scratch=Path(tmp)
            b,actors,phase=cap.restore(p.ck,10000,scratch)
            with torch.no_grad(),phase(True,"coordinate_physical_export"):
                rec=h.render_all(b,actors,cap,read(h.VIEWS),tag,p.out,meta)
            assert not list(scratch.rglob("*.pt"))
        assert evidence(cap,tag)==meta
        cap.z.inspect_runtime()
        h.space()
        print("DONE",tag,rec["replay"],sha(p.out/"manifest.json"),"wall_s",time.monotonic()-start,flush=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",nargs="?",choices=tuple(PINS))
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--gpu",action="store_true")
    a=parser.parse_args()
    if a.gpu and not a.tag:parser.error("--gpu requires a single explicit historical tag")
    assert h.HERE==HERE and h.SRC==HERE/"render_hist597.py" and sha(h.SRC)==RH and sha(HERE/"full_eval.py")==FE
    h.space()
    print("FREE",[(str(q),shutil.disk_usage(q).free) for q in (Path("/"),h.WORK)],flush=True)
    cap,tail,torch=h.bind()
    if a.check:check(cap,torch,[a.tag] if a.tag else list(PINS))
    else:gpu(cap,tail,torch,a.tag)
if __name__=="__main__":main()

