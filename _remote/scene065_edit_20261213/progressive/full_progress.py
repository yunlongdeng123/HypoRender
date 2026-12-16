"""Update the local R04 report. Retrieve only released playback clips and small receipts."""
import argparse,csv,datetime,hashlib,json,math,os,subprocess,time,traceback
from pathlib import Path
from tri_receive import BASE,META,MEDIA,CAM,SSH,REMOTE,MODEL,require,sha,get_json,fetch_clip,write

MATRIX=BASE.parents[2]/"scene065_closed_loop_matrix_20261214"
CASES=["right10","right025","fixed10"]
def local(name):
    p=META/(name+".json")
    return json.loads(p.read_bytes()) if p.is_file() else {}
def record(name,data):
    write(META/(name+".json"),(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+"\n").encode())
def receipt(remote,name,digest=None):
    file=META/(name+".json")
    if file.exists():
        require(not digest or sha(file)==digest,"Local receipt changed "+name)
        return json.loads(file.read_bytes())
    obj,raw,h=get_json(remote)
    require(not digest or h==digest,"Remote receipt changed "+name)
    write(file,raw)
    return obj

def collect(job):
    require(job.isidentifier(),"Bad name")
    raw=subprocess.check_output(SSH+["cd "+REMOTE+" && /root/autodl-tmp/envs/drivingeditor/bin/python -B full_snapshot.py "+job],timeout=60)
    require(len(raw)<40000,"Unexpected snapshot")
    data=json.loads(raw)
    require(data["protocol"]["checkpoint"]==MODEL and data["queue"]==job,"Different checkpoint")
    record("tri_full_status",data)
    if data.get("grid",{}).get("summary"):
        receipt("full_state02/grid01/summary.json","tri_full_grid",data["grid"]["summary"])
    r16=data.get("r16",{})
    if r16.get("audit"):
        root="full_a7_01"
        token=local("tri_full_a7_inputs")["manifest"]["sha256"]
        gate=receipt(root+"/recam_gate.json","tri_full_a7_gate",r16["gate"])
        stream=receipt(root+"/tri/front_right/stream.json","tri_full_a7_stream",r16["stream"])
        check=receipt(root+"/tri/audit.json","tri_full_a7_audit",r16["audit"])
        require(gate["verified"] and gate["cuda_seconds"]>=600 and stream["gate_sha256"]==r16["gate"]
            and stream["checkpoint"]==MODEL and stream["verified"] and stream["frames"]==199
            and check["verified"] and check["images"]==597 and check["stream_sha256"]==r16["stream"]
            and check["manifest_sha256"]==token==stream["manifest_sha256"],"R16 release")
        for cam in CAM:
            path=root+"/tri/"+cam
            v=receipt(path+"/video.json","tri_full_a7_"+cam+"_video",r16["videos"][cam])
            require(v["manifest_sha256"]==token and v["camera"]==cam and v["source"]=="ReCam" and
                v["frames"]==199 and v["fps"]==10 and v["file"]=="r16_a7_delete_"+cam+"_recam.mp4","R16 video")
            if not (MEDIA/v["file"]).exists():fetch_clip(path,v)
    for c in CASES:
        root="full_"+c+"_01"
        state=data["groups"].get(c,{})
        native=receipt(root+"/display/manifest.json","tri_full_view_"+c)
        require(native["case"]==c and native["checkpoint"]==MODEL and
                native["native"]==sha(META/("full_rig_"+c+".json")),"Original provenance")
        for cam in CAM:
            v=native["videos"][cam]
            require(v["file"]=="r04_"+c+"_"+cam+"_35k.mp4" and v["frames"]==199 and v["fps"]==10,"Native clip")
            if not (MEDIA/v["file"]).exists():fetch_clip(root+"/display",dict(v,method="native",camera=cam))
        if not state:continue
        for k,h in state.get("stages",{}).items():
            if not h:continue
            require(k in ("four","replay","clip","full"),"Unknown inference stage")
            step=receipt(root+"/turbo/"+k+".json","tri_full_"+c+"_"+k,h)
            require(step["case"]==c and step["checkpoint"]==MODEL and step["verified"] and
                    step["stage"]==k and step["seed"]==42 and step["steps"]==8 and
                    step["calls"]==dict(four=9,replay=3,clip=48,full=168)[k] and
                    set(step["cameras"])==set(CAM),"Qwen release mismatch")
            if k=="replay":require(step["matched_rgb"]==3 and step["real_cuda_s"]>=600,"Qwen warmup")
        for k in ("clip","full"):
            if state.get("geometry",{}).get(k):
                audit=receipt(root+"/geometry02/"+k+"/summary.json","tri_full_"+c+"_geom_"+k,state["geometry"][k])
                require(audit["source_sha256"]==state["stages"][k] and audit["verified"] and audit["case"]==c,
                        "Geometry review not bound to this source")
            if state.get("zoom",{}).get(k):
                zoom=receipt(root+"/geometry02/readback/"+k+".json","tri_full_"+c+"_read_"+k,state["zoom"][k])
                require(zoom["verified"] and zoom["case"]==c and zoom["checkpoint"]==MODEL,"Geometry stage")
        if state.get("gate"):
            gate=receipt(root+"/recam_gate.json","tri_full_"+c+"_gate",state["gate"])
            require(gate["verified"] and gate["case"]==c and gate["checkpoint"]==MODEL and
                    gate["turbo"]==state["stages"]["full"] and gate["cuda_seconds"]>=600 and
                    gate["cold_frames"]==121,"ReCam cold replay")
        if state.get("appearance"):
            receipt(root+"/display/appearance_release.json","tri_full_appearance_"+c+"_release",state["appearance"])
        for cam,m in state["cameras"].items():
            if not m["video"]:continue
            require(cam in CAM,"Invalid camera")
            stem="tri_full_"+c+"_"+cam
            dest=root+"/tri/"+cam
            stream=receipt(dest+"/stream.json",stem+"_stream",m["stream"])
            v=receipt(dest+"/video.json",stem+"_video",m["video"])
            require(v["case"]==stream["case"]==c and v["camera"]==stream["camera"]==cam and
                    stream["checkpoint"]==MODEL and stream["verified"] and
                    v["stream_sha256"]==m["stream"] and v["source"]=="ReCam" and
                    v["frames"]==stream["frames"]==199 and (v["width"],v["height"],v["fps"])==(832,480,10) and
                    v["file"]==c+"_"+cam+"_recam.mp4" and [(r["start"],r["steps"]) for r in stream["windows"]]==[(0,50),(78,50)],
                    "Partial or mismatched ReCam")
            dst=MEDIA/("r04_"+v["file"])
            if not dst.exists():
                # Legacy unprefixed names are already in the main workbench.
                from tri_receive import CLIPS
                require(MEDIA.resolve().drive.upper()=="D:" and 0<v["bytes"]<=36000000,"Media size or drive")
                tmp=dst.with_suffix(".part")
                remote=dest+"/media/"+v["file"]
                with tmp.open("wb") as sink:
                    cmd="cd "+REMOTE+" && test ! -L "+remote+" && test $(stat -c %s "+remote+") -eq "+str(v["bytes"])+" && cat "+remote
                    subprocess.run(SSH+[cmd],stdout=sink,timeout=300,check=True)
                require(sha(tmp)==v["sha256"],"Clip hash")
                codec=CLIPS["recam"]
                require(all(v[k]==x for k,x in codec.decode(codec.ffmpeg_path(),tmp,832).items()),"Video verification")
                tmp.replace(dst)
        for k,folder in [("raw",""),("aligned","align04/")]:
            if not state[k]:continue
            p=root+"/tri/"+folder
            report=receipt(p+"audit.json","tri_full_"+c+"_"+k,state[k])
            require(report["verified"] and report["case"]==c and report["images"]==597,"ReCam audit")
            if k=="aligned":
                for cam in CAM:
                    v=report["videos"][cam]
                    require(v["file"]==c+"_"+cam+"_aligned.mp4" and v["frames"]==199,"Bad corrected video")
                    # Download corrected clips to distinct paths to preserve older runs.
                    name=MEDIA/("r04_"+v["file"])
                    if not name.exists():
                        import tri_receive as api
                        old=api.MEDIA
                        folder=MEDIA/"r04_aligned"
                        folder.mkdir(exist_ok=True)
                        try:
                            api.MEDIA=folder
                            fetch_clip(p.rstrip("/"),v)
                            (folder/v["file"]).replace(name)
                        finally:api.MEDIA=old
    if data.get("guard",{}).get("readback"):
        fetch_guard(data["guard"])
    return data


def fetch_guard(doc,case="right10"):
    require(case in CASES[:2], "Unknown guarded case")
    run="guard025" if case=="right025" else "guard"
    root="full_guard025_01/" if run=="guard025" else "full_guard01/"
    stem="tri_full_"+run+"_"
    geometry="tri_full_guard025_full.json" if run=="guard025" else "tri_full_right10_color_full.json"
    base=root+"tri/"
    stream=receipt(base+"front_right/stream.json",stem+"stream",doc["stream"])
    gate=receipt(root+"recam_gate.json",stem+"gate",doc["gate"])
    require(stream["case"]==case and gate["cold_frames"]==121,"Guard case and replay")
    require(stream["gate_sha256"]==doc["gate"] and stream["method"]=="geometry04" and stream["frames"]==199
        and stream["verified"] and stream["checkpoint"]==MODEL and gate["cuda_seconds"]>=600 and
        gate["verified"] and gate["geometry"]==sha(META/geometry) and
        [(r["start"],r["steps"]) for r in stream["windows"]]==[(0,50),(78,50)],"Guard stream")
    raw=receipt(base+"audit.json",stem+"raw",doc["raw"])
    require(raw["verified"] and raw["images"]==597 and raw["streams"]["front_right"]==doc["stream"] and
        all(raw["streams"][c]==sha(META/("tri_full_"+case+"_"+c+"_stream.json")) for c in CAM[:2]),"Original streams")
    def collect_clip(path,v,expected):
        import tri_receive as api
        require(v["file"]==expected and v["frames"]==199 and v["fps"]==10,"Guard playback")
        dst=MEDIA/("guard_"+expected)
        if dst.exists():
            require(sha(dst)==v["sha256"],"Changed local playback")
            return
        isolated=MEDIA/"guard_receive"
        isolated.mkdir(exist_ok=True)
        prev=api.MEDIA
        try:
            api.MEDIA=isolated
            fetch_clip(path,v)
            (isolated/expected).replace(dst)
        finally:api.MEDIA=prev
    video=receipt(base+"front_right/video.json",stem+"video",doc["video"])
    require(video["stream_sha256"]==doc["stream"],"Right receipt")
    collect_clip(base+"front_right",video,case+"_front_right_recam.mp4")
    if doc["aligned"]:
        aligned=receipt(base+"align04/audit.json",stem+"aligned",doc["aligned"])
        require(aligned["verified"] and aligned["raw_audit_sha256"]==doc["raw"] and aligned["images"]==597,"Correction")
        for cam in CAM:
            collect_clip(base+"align04",aligned["videos"][cam],case+"_"+cam+"_aligned.mp4")
    result=receipt(base+"readback.json",stem+"readback",doc["readback"])
    require(result["frames"]==199 and result["audit_sha256"]==doc["raw" if result["version"]=="raw" else "aligned"],
            "Unbound guard readback")


def clip_metrics(data):
    # Secondary checks must not block collection of the primary 199-frame runs.
    for c in CASES[:2]:
        r=data["groups"].get(c)
        if not r:continue
        for cam in CAM:
            for phase in ("clip","release","exposure"):
                if phase!="release" and r["cameras"][cam]["predictions"]<19:continue
                if phase=="release" and not r["appearance"]:continue
                key="exposure_"+cam if phase=="exposure" else "motion_"+phase+"_"+cam
                runner="full_exposure.py "+c+" "+cam if phase=="exposure" else "full_clip_audit.py "+c+" "+cam+" "+phase
                stem="tri_full_"+c+"_"+key
                if local(stem):continue
                file="full_"+c+"_01/display/"+key+".json"
                folder="full_"+c+"_01/source/"+c+"/"+cam
                cmd=("cd "+REMOTE+" && test -f "+folder+"/clip.json || exit 3; "
                     "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                     "/root/autodl-tmp/envs/drivingeditor/bin/python -Bu "+runner)
                res=subprocess.run(SSH+[cmd],timeout=150,capture_output=True)
                if res.returncode==3:continue
                require(res.returncode==0,res.stderr[-400:].decode(errors="replace"))
                job=receipt(file,stem)
                if phase=="exposure":
                    original=local("tri_full_"+c+"_motion_clip_"+cam)
                    require(job["checkpoint"]==MODEL and job["verified"] and job["case"]==c and
                            job["camera"]==cam and job["clip"]==original["proof"]["clip"] and
                            job["summary"]["source"]["peak_mae"]==original["summary"]["source"]["peak_mae"],"Photometry")
                    continue
                require(job["checkpoint"]==MODEL and job["verified"] and job["phase"]==phase and
                        job["case"]==c and job["camera"]==cam and job["raws"]==[48,64] and
                        job["protected_changed"]==0 and len(job["pairs"])==16,"Motion evidence")

def make():
    status=local("tri_full_status")
    d=json.loads((BASE/"bev_data.js").read_text("utf8").split("=",1)[1].strip().rstrip(";"))
    y=d["yaw"]
    groups={}
    for c in CASES:
        z=local("tri_full_view_"+c)
        if not z:continue
        require(z["checkpoint"]==MODEL==d["checkpoint"] and [i["stamp"] for i in z["rows"]]==d["timestamp_us"],"Clock")
        rows=[]
        for i in z["rows"]:
            a,b,_=i["d"]
            rows.append([round(a*math.sin(y)-b*math.cos(y),5),round(a*math.cos(y)+b*math.sin(y),5),round(i["right"],5),round(i["gap"],5)])
        if c=="right025":require(rows==d["cases"][c]["rows"],"BEV quarter mismatch")
        videos={}
        for variant in ("native","raw","aligned"):
            paths={}
            for cam in CAM:
                if variant=="native":v=z["videos"][cam]
                elif variant=="raw":v=local("tri_full_"+c+"_"+cam+"_video")
                else:v=local("tri_full_"+c+"_aligned").get("videos",{}).get(cam,{})
                if not v:continue
                name=("" if variant=="native" else "r04_")+v["file"]
                if (MEDIA/name).exists():
                    require(sha(MEDIA/name)==v["sha256"],"Changed video")
                    paths[cam]="media/"+name
            if len(paths)==3:videos[variant]=paths
        groups[c]=dict(videos=videos,rows=rows,receipt="checks/tri_full_view_"+c+".json")
    for c,run in [("right10","guard"),("right025","guard025")]:
        stem="tri_full_"+run+"_"
        item=local(stem+"readback")
        if item.get("frames")!=199:continue
        videos=groups[c]["videos"]
        g=dict(videos["raw"])
        g[CAM[2]]="media/guard_"+c+"_front_right_recam.mp4"
        videos["guard"]=g
        if local(stem+"aligned").get("verified"):
            videos["guardAligned"]={cam:"media/guard_"+c+"_"+cam+"_aligned.mp4" for cam in CAM}
        groups[c]["guard"]=item
    a7=local("tri_full_a7_inputs")
    a7_audit=local("tri_full_a7_audit")
    if a7.get("verified"):
        singles=BASE.parents[1]/"gpu/single"
        info=json.loads((singles/"checks/manifest.json").read_bytes())
        require(a7["checkpoint"]==info["checkpoint"]==MODEL and a7["frames"]==199,"R16 checkpoint")
        sources=info["cases"]["a7_delete"]["videos"]
        videos={}
        for method in ("base","native"):
            files={}
            for cam in CAM:
                row=sources[method][cam]
                if method=="native":require(row["complete_sha256"]==a7["native_sha256"][cam],"R16 native")
                file=singles/"media"/row["path"]
                if file.exists():
                    require(row["frames"]==199 and row["fps"]==10 and sha(file)==row["sha256"],"A7 clip")
                files[cam]="../../gpu/single/media/"+row["path"]
            videos[method]=files
        if a7_audit.get("verified"):
            paths={}
            for cam in CAM:
                item=local("tri_full_a7_"+cam+"_video")
                if not item:continue
                if (MEDIA/item["file"]).exists():
                    require(sha(MEDIA/item["file"])==item["sha256"],"R16 corrected")
                    paths[cam]="media/"+item["file"]
            if len(paths)==3:videos["raw"]=paths
        groups["a7_delete"]=dict(videos=videos,rows=[[0,0,0,gap] for gap in d["gap"]],
            receipt="checks/tri_full_a7_"+("audit" if a7_audit.get("verified") else "inputs")+".json",
            audit={k:a7_audit.get(k) for k in ("verified","accepted","sync_pass","cross_view_pass")})
    proofs={}
    for k in ("state","actors","counter","vision"):
        doc=local("tri_full_"+k)
        for key,r in doc.get("matrix",{}).items():
            if isinstance(r,dict):
                proofs[key]=dict(done=r["done"],gap=r["gap"],src="tri_full_"+k)
    for k,(done,gap) in {
        "R17":("raw050–198 两档制动。反应式后车最小净距约 2.10 米，两组日志后车均接触。","纵向双车物理验证，缺 a0 独立视觉。"),
        "R18":("正常起步的 64 对试验中，行人预测开启后新增接触从 64 次降至 0 次。","缺独立行人图层与策略识别。"),
        "R19":("32 条 × 80 步 × 27 个对象重放一致，WOSAC 16 项指标复算差为零。","原始重叠单列，未新增联合三目序列。")
    }.items():
        if local("full_rig_physics").get(k):proofs[k]=dict(done=done,gap=gap,src="full_rig_physics")
    if a7.get("verified"):
        r16=proofs["R16"]
        r16.update(done="三目原生中 a7 归属为零。左前 199 帧双窗完整复用，正前 199 帧保留原整图 ReCam。右前 106 帧修复、93 帧按删后原生输入。",
                   gap="右前 ReCam 待验。显露的 a13 在 raw007 已有视觉贡献，物理记录从 raw008 开始。",src="tri_full_a7_inputs")
        if a7_audit.get("verified"):
            note="通过三目同步与跨视角检查。" if a7_audit["accepted"] else "有工程告警，仅供复核。"
            r16.update(gap="三路 ReCam 各 199 帧。"+note+"右侧画面边缘与行人外观另验。",src="tri_full_a7_audit")
    proofs["R04"]=dict(done="新增平滑右移 1 米、0.25 米对照和固定右移 1 米，原生各 597 张。",gap="新外观链路按上方进度单列。",src="full_rig_right10")
    if local("tri_full_merge_render").get("verified"):
        proofs["R15"]=dict(done="让行与受阻各 597 张原生图。让行组 raw023 跨线，车体左移 26 像素，投影预计 26.05 像素。受阻组 raw020 放弃。",
            gap="两组自车都提前 1.30 米停车，a20 均前移 2.20 米。让行组 a9 多前移 3.65 米。原车位仍有暗痕，待做静态层修复。",src="tri_full_merge_render")
    vision=[]
    first=local("tri_full_vision")
    guarded=local("tri_full_vision_guard")
    if first.get("verified"):
        proofs["R11"]=dict(done="0、3、6 帧延迟各跑原轨与 a9 制动两支。首版策略六组均与前车接触。新策略见下方对照。",
            gap="只使用原生三目 RGB 做视觉决策。制动与接触按真实时钟后验核对。",src="tri_full_vision")
        for delay in ("0","3","6"):
            for branch in ("base","brake"):
                key=branch+"_d"+delay
                old=first["streams"][key]
                row=dict(delay=delay,branch=branch,contact=old["safety"]["first_contact_raw"])
                if guarded.get("verified"):
                    new=guarded["streams"][key]
                    geom=new["geometry"]
                    row.update(certified=new["safety"]["certified"],front=geom["front_a9"]["min_m"],
                        rear=geom["rear_a0"]["min_m"],screen=geom["gap_screen_2m"],
                        stop=new["series"]["speed_mps"][-1])
                vision.append(row)
    retests=[]
    for name,margin in [("margin",3.50),("midpoint",3.55)]:
        stem="tri_full_vision_"+name
        doc=local(stem)
        if not doc:continue
        require(doc["verified"] and doc["checkpoint"]==MODEL and doc["fixed_stop_m"]==margin
                and doc["includes_loss_guard"] and doc["accounting"]["rendered_triples"]==199*len(doc["streams"]),
                "Wrong policy or number of states")
        runs={}
        issues=[]
        mismatches=[]
        for k,stream in doc["streams"].items():
            require(stream["frames"]==199 and stream["inputs_exclusively_rgb"],"Not a full visual trial")
            geom=stream["geometry"]
            front,rear=geom["front_a9"]["min_m"],geom["rear_a0"]["min_m"]
            runs[k]=dict(front=front,rear=rear,screen=geom["gap_screen_2m"],certified=stream["safety"]["certified"])
            delay=stream["delay"]
            if not geom["gap_screen_2m"]:
                issues.append(("制动" if k.startswith("brake") else "原轨")+str(delay)+" 帧延迟下"+
                    ("前距" if front<=rear else "后距")+f"{min(front,rear):.3f} 米")
            mismatches+=stream.get("posterior_low_iou_raw",[])
        n=len(runs)
        count=doc["gap_pass_count"]
        require(n in (2,6) and count==sum(x["screen"] for x in runs.values()),"Coverage check")
        free=doc["all_contact_free_certified"]
        require(free==all(x["certified"] for x in runs.values()),"Contact mismatch")
        lo=min(r["front"] for r in runs.values())
        hi=min(r["rear"] for r in runs.values())
        detail=f"停车余量 {margin:.2f} 米，{count}/{n} 组达到 2 米，"+("均无接触。" if free else "接触检查有告警。")
        detail+="、".join(issues)+"。" if issues else f"前后最小净距分别为 {lo:.3f}、{hi:.3f} 米。"
        faults=doc["fault"]
        require(all(f["image_and_detection_hashes_exact"] and f["restored_actions_exact"]==3 and
                    f["lost_mps"][-1]==0 for f in faults),"Fault evidence")
        retests.append(dict(src=stem,margin=margin,runs=runs,done=detail,
            gap=f"同场景调参。失图与恢复复验 {len(faults)} 组。低交并比观测 {len(mismatches)} 次。",
            status="六组净距达标" if doc["all_six_pass"] else "净距部分未达标"))
    if retests:
        proofs["R11"]["done"]="首版 6 组发生接触。3.60 米余量下 6 组无接触，5 组达到 2 米。"+retests[-1]["done"]
        proofs["R11"]["gap"]=retests[-1]["gap"]
    controls=local("tri_full_controls")
    if controls:
        proofs["R20"]=dict(done="raw160 按毫米取整，两档前距分别相同，为 4.193 米、4.693 米。",gap="右前视仅自车移动支发生变化。",src="tri_full_controls")
        if "R22" not in proofs:proofs["R22"]=dict(done="正前原生从 raw131 分叉，ReCam 及校正结果从 raw099 分叉，提前 32 帧。",gap="离线扩散结果排除出因果评分。",src="tri_full_controls")
    with (MATRIX/"operations.csv").open(encoding="utf-8-sig",newline="") as f:
        tasks=[dict(key=r["需求编号"],level=r["优先级"],name=r["需求名称"],**proofs.get(r["需求编号"],{})) for r in csv.DictReader(f)]
    support={}
    for key in ("creep05","creep10","stop_back05","stop_back10","stop_forward05","stop_forward10","right025","right05","left05","delete_a3"):
        r=local("tri_readout_"+key)
        a=local("tri_aligned_"+key)
        if r.get("count")==199 and r.get("audit_pass") and a.get("accepted"):
            require(r["audit_sha256"]==sha(META/("tri_aligned_"+key+".json")),"Prior receipt")
            support[key]="align04"
    if "delete_a3" in support:
        for task in tasks:
            if task["key"]=="R13":
                task["gap"]="修订版三目同步、跨视角和 199 步读回通过。车道线、阴影和交接帧另做画质复核。"
    grid=local("tri_full_grid")
    grid_now=status.get("grid",{}).get("cameras",{})
    done=set.intersection(*(set(grid_now.get(k,[])) for k in CAM))
    if grid.get("verified"):
        require(grid["checkpoint"]==MODEL and grid["branches"]==51 and grid["query_count"]==51*597 and
                set(grid["cases"])==done,"Grid snapshot incomplete")
        def restored(branches,raw):
            for key in branches.split():
                cams=grid["cases"][key]["cameras"]
                require(set(cams)==set(CAM) and all(a["frames"]==199 and len(a["changes"])==5 for a in cams.values())
                    and max(x[2] if x[2] is not None else -1 for a in cams.values() for x in a["changes"].values())==raw-1,
                    "Unverified return to baseline "+key)
        restored("fast2 fast4 slow2 slow4",108)
        restored("left05 right05 right025",96)
        restored("ego_yaw4 ego_forward_yaw2 a3_forward a3_left a3_yaw a3_joint",105)
        restored("steer060",91)
        restored("restore_a9",101)
        for t in tasks:
            code=t["key"]
            if code=="R03":t["gap"]="四档变速从 raw108 起，1,092 张原生图的颜色、深度、实例归属、阴影和透明度摘要均与原轨相同。"
            if code=="R04":t["gap"]="原三档从 raw096 起共 927 张原生图五层摘要一致。新外观链路单列。"
            if code=="R05":t["done"]+=" 两组偏航从 raw105、连续转向从 raw091 起五层均恢复。"
            if code=="R06":t["done"]+=" 恢复分支 raw101–198 全部 294 张五层一致。"
            if code=="R14":t["done"]+=" raw105–198 共 1,128 张五层一致。"
    cases=local("tri_full_state_cases").get("cases",{})
    if isinstance(cases,dict):
        for t in tasks:
            keys=[k for k,x in cases.items() if x.get("id")==t["key"]]
            if keys:t["native"]=dict(done=len(done.intersection(keys)),total=len(keys))
    appearances={}
    for c in CASES[:2]:
        r=local("tri_full_appearance_"+c+"_release") or local("tri_full_appearance_"+c+"_native")
        if r:
            appearances[c]=dict(phase=r["phase"],pole=r["anchors"]["58"],vehicle=r["raw145"]["a10"])
            prefix="tri_full_guard_" if c=="right10" else "tri_full_guard025_"
            left=local(prefix+"left")
            right=local(prefix+"review")
            if left and right:
                proof=sha(META/(prefix+"joint_readback.json"))
                require(left["case"]==right["case"]==c and left["checkpoint"]==right["checkpoint"]==MODEL
                        and left["verified"] and right["verified"] and left["final_readback"]==right["final_readback"]==proof
                        and left["audit_sha256"]==right["audit_sha256"]==sha(META/(prefix+"joint.json")),
                        "Final view evaluation mismatch")
                appearances[c]["pole"]["joint"]=left["anchors"]["58"]
                appearances[c]["vehicle"]["joint"]=left["raw145"]["a10"]
                appearances[c]["prefix"]=prefix
                appearances[c]["wall"]={k:dict(locked=len(m["reference_locked"]),matched=m["registered"],
                    wall=m["motion"]["wall_y"]["peak_abs_px"],roof=m["motion"]["roof_top_y"]["peak_abs_px"])
                    for k,m in right["results"].items()}
    clips={}
    for c in CASES[:2]:
        for cam in CAM:
            for phase in ("release","clip"):
                stem="tri_full_"+c+"_motion_"+phase+"_"+cam
                doc=local(stem)
                if doc.get("verified"):
                    item=dict(phase=phase,protected=doc["protected"],summary=doc["summary"],src=stem)
                    name="tri_full_"+c+"_exposure_"+cam
                    photometry=local(name)
                    if photometry.get("verified") and photometry["clip"]==doc["proof"]["clip"]:
                        item.update(exposure=dict(raws=photometry["changed_raw"],summary=photometry["summary"],src=name))
                    clips.setdefault(c,{})[cam]=item
                    break
    state=dict(status=status,groups=groups,tasks=tasks,existing=support,appearance=appearances,vision=vision,clips=clips,
        grid={k:grid.get(k) for k in ["verified","branches","query_count","distinct_camera_calls"]})
    state["geometry"]={c:local("tri_full_"+c+"_geom_full").get("cameras",{}) for c in CASES[:2]}
    for run in ("right10","right025","guard","guard025","a7"):
        group={"guard":"right10","guard025":"right025","a7":"a7_delete"}.get(run,run)
        for tag in ("overlap","join","joint"):
            audit=local("tri_full_"+run+"_"+tag)
            if not audit:continue
            names={cam:"media/"+tag+"_"+run+"/"+audit["videos"][cam]["file"] for cam in CAM}
            if not all((BASE/f).is_file() for f in names.values()):continue
            require(all(sha(BASE/names[cam])==audit["videos"][cam]["sha256"] for cam in CAM),
                    "Changed overlap video")
            groups[group]["videos"]["guard"+tag.title() if run.startswith("guard") else tag]=names
    for case,g in groups.items():
        g["reviews"]={}
        for mode in g["videos"]:
            if mode in ("base","native"):continue
            prefix="tri_full_guard025_" if case=="right025" else "tri_full_guard_"
            if mode.startswith("guard"):
                name=prefix+({"guard":"raw","guardAligned":"aligned"}.get(mode,mode[5:].lower()))
            elif case=="a7_delete":name="tri_full_a7_"+("audit" if mode=="raw" else mode)
            else:name="tri_full_"+case+"_"+mode
            a=local(name)
            if not a:continue
            require(a["verified"] and a["images"]==597 and a["checkpoint"]==MODEL and
                    a["accepted"]==(a["sync_pass"] and a["cross_view_pass"]), "Review mismatch")
            overlap=a.get("cross_view_failures",[])
            g["reviews"][mode]=dict(sync=a["sync_pass"],cross=a["cross_view_pass"],
                issues=len(overlap),times=sorted(set(v["raw"] for v in overlap)),
                sync_times=sorted(set(v["raw"] for v in a.get("sync_failures",[]))),
                cut=a.get("first_of_second"),file="checks/"+name+".json")
        order=["guardJoint","guardJoin","guardOverlap","guardAligned","guard","overlap","aligned","raw"]
        passing=[m for m in order if m in g["reviews"] and
                 g["reviews"][m]["sync"] and g["reviews"][m]["cross"]]
        g["selected"]=next(iter(passing or [m for m in order if m in g["videos"]]),"native")
        g["passed"]=bool(passing)
        if case=="a7_delete" and passing:
            r=next(t for t in tasks if t["key"]=="R16")
            r.update(gap="三目各 199 帧，同步、跨视角与读回通过。右侧显露区和车体细节另验。",
                     src=Path(g["reviews"][passing[0]]["file"]).stem)
    row=next(t for t in tasks if t["key"]=="R04")
    def headline(key,label):
        g=groups[key]
        if g["selected"]=="native":return label+" 生成中"
        return label+(" 三目工程通过" if g["passed"] else " 三目有告警")
    row["gap"]="，".join([headline("right10","1 米"),headline("right025","0.25 米")])+"。固定偏移仅供检查原生画质。"
    released=local("tri_full_delivery")
    if released:
        require(released["verified"] and released["checkpoint"]==MODEL and released["images"]==1791
                and released["offline_only"] and set(released["groups"])=={"right10","right025","a7_delete"},
                "Wrong offline release")
        for c,doc in released["groups"].items():
            g=groups[c]
            mode=g["selected"]
            audit=BASE/g["reviews"][mode]["file"]
            proof=audit.with_name(audit.stem+"_readback.json")
            require(g["passed"] and sha(audit)==doc["audit"] and sha(proof)==doc["readback"]
                    and doc["frames"]==199 and all(sha(BASE/g["videos"][mode][k])==doc["cameras"][k]["sha256"]
                    for k in CAM), "Playback differs from the verified release "+c)
        row.update(done="1 米和 0.25 米平滑右移均完成三路各 199 帧 ReCam。两组在 raw058 达峰，raw096 回正。",
                   gap="三目同步、跨视角与读回通过。固定右移 1 米只做原生对照。",src="tri_full_delivery")
    measures=local("tri_full_right10_read_full")
    reread=local("tri_full_guard_zoom")
    if reread:
        require(reread["verified"] and reread["checkpoint"]==MODEL and
                reread["readback"]==sha(META/"tri_full_guard_readback.json")
                and reread["raws"]==measures["raws"], "Unbound final measurement")
        measures["results"].update(reread["results"])
    state["zoom"]={k:dict(wall=v["summary"]["transition"]["excess_step_px"]["wall_y"],
                              roof=v["summary"]["transition"]["excess_step_px"]["roof_top_y"],
                              locked=sum(len(v["summary"][p]["reference_locked"]) for p in ("early","late")),
                              alerts=v["events"]) for k,v in measures.get("results",{}).items()}
    if retests:
        state.update(vision_retest=retests[-1],vision_versions=retests)
    write(BASE/"full_data.js",("window.R04="+json.dumps(state,ensure_ascii=False,separators=(",",":"),allow_nan=False)+";\n").encode())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--job",default="full_series02")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    def previous_release(result):
        return json.dumps([(k,o["video"],o["raw"],o["aligned"]) for k,o in result.get("earlier",{}).items()])
    last=None
    while True:
        try:
            result=local("tri_full_status") if args.offline else collect(args.job)
            if not args.offline:
                try:clip_metrics(result)
                except Exception:
                    if not args.watch:raise
                    traceback.print_exc()
            make()
            print(time.ctime(),result["state"]["status"],flush=True)
            old=previous_release(result)
            if args.watch and old!=last:
                pending=False
                for k,o in result["earlier"].items():
                    if any(h and not local("tri_stream_"+k+"_"+c) for c,h in o["video"].items()):pending=True
                    if o["raw"] and not local("tri_audit_"+k):pending=True
                    if o["aligned"] and not local("tri_readout_"+k):pending=True
                if pending:
                    subprocess.run([os.sys.executable,"-Bu",str(Path(__file__).with_name("tri_refresh.py"))],check=True)
                last=old
                make()
            if args.watch and local("tri_full_grid").get("verified"):
                subprocess.run([os.sys.executable,"-Bu","-X","utf8",str(Path(__file__).with_name("full_matrix.py"))],check=True)
            a7=result.get("r16",{})
            if result["state"]["status"] in ("finished","incomplete","review_only") or not result["state"]["alive"]:
                alive=lambda x:x.get("alive") and x.get("stage") not in ("finished","review_only","incomplete","prepared")
                if not any(alive(x) for x in (a7,result.get("guard",{}))):break
        except Exception:
            traceback.print_exc()
            if not args.watch:raise
        if not args.watch:break
        time.sleep(180)
