"""Build the incremental offline GPU workbench from verified review manifests.

Place one review JSON per run in gpu/checks and the referenced flat files in
gpu/media. Use --check to require a byte-identical build, --browser for Chrome.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
from PIL import Image
from schedule import CAM, CHECKS, GROUPS, MODEL, load, require

PAGE = CHECKS.parent / "gpu"
N = 199
KEYS = {c: list(raws) for cases, raws in GROUPS.values() for c in cases}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_video(path, v):
    dims = (832, 480) if v["method"] == "recam" else (480, 320)
    require(v["fps"] == 10 and v["frames"] == N and path.stat().st_size == v["bytes"]
            and (v["width"], v["height"]) == dims, f"Wrong video manifest {path}")
    info = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_read_frames,start_time,avg_frame_rate,r_frame_rate,duration",
        "-of", "json", str(path)])
    stream, = json.loads(info)["streams"]
    require((stream["width"],stream["height"]) == dims and int(stream["nb_read_frames"]) == N
            and Fraction(stream["avg_frame_rate"]) == Fraction(stream["r_frame_rate"]) == 10
            and float(stream["start_time"]) == 0. and abs(float(stream["duration"]) - N/10) < .001,
            f"Wrong timeline {path}")


def add_readout(checks, entry, audit, evidence, corrected=False):
    """An image audit is separate from a verified read of all 199 observations."""
    prefix = "tri_readout_" if corrected else "tri_observation_"
    path = checks / (prefix + audit["case"] + ".json")
    if not path.exists():
        return
    require(path.is_file() and not path.is_symlink(), "Unsafe observation receipt")
    target = entry["aligned"] if corrected else entry
    raw = path.read_bytes()
    obs = json.loads(raw)
    passed = audit["sync_pass"] and audit["cross_view_pass"]
    require(obs["case"] == audit["case"] and obs["count"] == N and obs["offline_only"] is True
            and obs["audit_sha256"] == evidence[target["audit"]["file"]]
            and obs["audit_pass"] is audit["accepted"] is passed
            and re.fullmatch("[0-9a-f]{64}", obs["frames_sha256"]), "Stale observation receipt " + path.name)
    evidence[path.name] = hashlib.sha256(raw).hexdigest()
    entry["proofs"].append(path.name)
    if passed:
        target["readout"] = dict(file=path.name, count=N)


def add_a3_inputs(checks, entry, evidence):
    """Track the final camera-specific input routes separately from old Qwen sample images."""
    path = checks / "tri_a3_summary.json"
    paired = checks / "tri_a3_paired.json"
    if not path.exists() or not paired.exists():
        return
    summary, doc = (json.loads(p.read_bytes()) for p in (path, paired))
    require(all(d["case"] == "delete_a3" and d["checkpoint"] == MODEL and d["verified"] is True
                and d["paired_frames"] == N for d in (summary, doc))
            and summary["paired_sha256"] == digest(paired)
            and [r["raw"] for r in doc["pairs"]] == list(range(N))
            and all(r["a3_active"] is False for r in doc["pairs"]), "Unbound a3 pair")
    entry["qwenFrames"] = {}
    for cam in ("front", "front_right"):
        routes = [r[cam]["route"] for r in doc["pairs"]]
        count = summary["streams"][cam]["predictions"]
        if entry.get("inputMethods", {}).get(cam) == "qwen":
            pin = json.loads((checks/f"tri_stream_delete_a3_{cam}.json").read_bytes())
            require(pin["source_sha256"] == summary["streams"][cam]["complete_sha256"],
                    "ReCam input does not match a3 pairs " + cam)
        require(routes.count("static_c_visible_road") == count and
                routes.count("native_no_dominant_a3") == N-count, "Unknown a3 input route")
        entry["qwenFrames"][cam] = [r == "static_c_visible_road" for r in routes]
    for p in (path, paired):
        evidence[p.name] = digest(p)
        entry["proofs"].append(p.name)


def add_aligned(checks, entry, audit, raw_sha, evidence, file):
    """Publish only a separately accepted correction of this exact triplet."""
    case = audit["case"]
    path = checks/f"tri_aligned_{case}.json"
    if not path.exists():
        return
    require(path.is_file() and not path.is_symlink(), "Unsafe correction record "+case)
    content = path.read_bytes()
    aligned = json.loads(content)
    import tri_cut
    require(tri_cut.valid(audit,aligned) and aligned["raw_audit_sha256"] == raw_sha
            and all(aligned[k] == audit[k] for k in ("case","checkpoint","cameras","frames","streams"))
            and all(aligned.get(k) == audit.get(k)
                    for k in ("run","schema","scene_binding","states_sha256","offline_only","causal"))
            and all(aligned[k] is True for k in ("verified","sync_pass","cross_view_pass","accepted"))
            and set(aligned["videos"]) == set(CAM), "Unbound or unaccepted correction "+case)
    outputs = {}
    for cam in CAM:
        v = aligned["videos"][cam]
        require(v["camera"] == cam and v["case"] == case and v["method"] == "aligned"
                and v["source"] == "ReCam" and v["file"] == f"{case}_{cam}_aligned.mp4"
                and (v["frames"],v["fps"],v["width"],v["height"]) == (N,10,832,480)
                and all(re.fullmatch("[0-9a-f]{64}",v[k])
                        for k in ("sha256","decoded_yuv_sha256","decoded_rgb_sha256")),
                "Wrong corrected video "+case+"/"+cam)
        outputs[cam] = file(v["file"],v["sha256"],dict(v,method="recam"))
    require(len({v["sha256"] for v in aligned["videos"].values()}) == len(CAM),
            "Duplicate corrected cameras "+case)
    evidence[path.name] = hashlib.sha256(content).hexdigest()
    entry["proofs"].append(path.name)
    entry["aligned"] = dict(outputs=outputs, cut=aligned.get("first_of_second",99),audit=dict(file=path.name,
                            sync_pass=aligned["sync_pass"], cross_view_pass=aligned["cross_view_pass"]))
    add_readout(checks, entry, aligned, evidence, corrected=True)


def add_tricam(checks, cases, evidence, file):
    """An accepted edit needs three real 199-frame outputs and matching audit evidence."""
    manifest = checks/"tri_delivery.json"
    if not manifest.exists():
        return
    release = json.loads(manifest.read_bytes())
    require(release["checkpoint"] == MODEL and isinstance(release["cases"], dict), "Wrong tri-camera release")
    evidence[manifest.name] = digest(manifest)
    for case, doc in release["cases"].items():
        require(case in KEYS and case in cases and "video" in cases[case], "Missing original edit "+case)
        entry = cases[case]
        streams = doc["streams"]
        require(isinstance(streams, dict) and set(streams) <= set(CAM), "Unknown ReCam camera")
        entry["proofs"].append(manifest.name)
        outputs, methods, reused = {}, {}, {}
        if entry.get("recam"):
            # Keep earlier verified front-only reviews during incremental publication.
            outputs["front"] = entry["recam"]
            methods["front"] = "native"
        for cam, v in streams.items():
            require(v["receipt"]==f"tri_stream_{case}_{cam}.json", "Mismatched source receipt")
            proof = checks/v["receipt"]
            require(proof.is_file() and not proof.is_symlink() and digest(proof)==v["stream_sha256"],
                    "Changed stream "+case+"/"+cam)
            pin = json.loads(proof.read_bytes())
            kind = "qwen" if case=="delete_a3" and cam!="front_left" else "native"
            require(v["method"]==pin["method"]==kind and v["source"]=="ReCam"
                    and pin["verified"] is True and pin["checkpoint"]==MODEL
                    and v["camera"]==pin["camera"]==cam and v["case"]==pin["case"]==case
                    and v["file"]==f"{case}_{cam}_recam.mp4" and pin["training"]==0
                    and pin["first_of_second"]==99 and pin["frames"]==N and pin["smoke_seconds"]>=600
                    and [(w["start"],w["mode"],w["steps"]) for w in pin["windows"]]
                        ==[(0,"formal",50),(78,"formal",50)]
                    and (v["frames"],v["fps"],v["width"],v["height"])==(N,10,832,480)
                    and all(v["local_decoded"][k]==v[k] and re.fullmatch("[0-9a-f]{64}",v[k])
                            for k in ("decoded_yuv_sha256","decoded_rgb_sha256")),
                    "Wrong ReCam stream metadata for "+case+"/"+cam)
            evidence[proof.name] = v["stream_sha256"]
            entry["proofs"].append(proof.name)
            # In the delivery manifest method denotes the input, not the output format.
            src = file(v["file"],v["sha256"],dict(v,method="recam"))
            outputs[cam] = src
            methods[cam] = v["method"]
            if "reuse" in pin:
                donor=pin["reuse"]
                require(v.get("reuse")==donor and donor["case"]=="creep05"
                        and donor["camera"]==cam and donor["frames"]==199
                        and donor["window_frames"]==242 and donor["new_formal_steps"]==0
                        and donor["stream_sha256"]==digest(checks/("tri_stream_creep05_"+cam+".json")),
                        "Wrong equivalent ReCam stream")
                reused[cam]=donor["case"]
        require(len(set(outputs.values())) == len(outputs)
                and len({v["sha256"] for v in streams.values()}) == len(streams),
                "Duplicated camera stream "+case)
        entry.update(outputs=outputs,inputMethods=methods,reused=reused)
        summary = doc.get("audit")
        if summary is None:
            continue
        require(set(streams)==set(CAM) and summary["file"]==f"tri_audit_{case}.json",
                "Incomplete audit "+case)
        path = checks/summary["file"]
        require(path.is_file() and not path.is_symlink() and digest(path)==summary["sha256"],
                "Changed audit "+case)
        audit = json.loads(path.read_bytes())
        sha_map = {cam:v["stream_sha256"] for cam,v in streams.items()}
        require(audit["case"]==case and audit["checkpoint"]==MODEL and audit["verified"] is True
                and audit["frames"]==N and list(audit["cameras"])==list(CAM)
                and all(re.fullmatch("[a-f0-9]{64}",h) for h in sha_map.values())
                and len(set(sha_map.values()))==3 and audit["streams"]==sha_map
                and all(type(audit[k]) is bool and audit[k] is summary[k]
                        for k in ("sync_pass","cross_view_pass")), "Stale or unbound audit "+case)
        entry["audit"] = {k:summary[k] for k in ("file","sync_pass","cross_view_pass")}
        evidence[path.name] = summary["sha256"]
        entry["proofs"].append(path.name)
        add_readout(checks, entry, audit, evidence)
        add_aligned(checks, entry, audit, summary["sha256"], evidence, file)


def build(page=PAGE, check=False):
    media, checks = page/"media", page/"checks"
    require(checks.is_dir() and media.is_dir(), "No review data")
    cases, assets, evidence = {}, {}, {}
    log_video, log_still = {}, {}
    plans = load()

    def file(name, expected, video=None):
        ext = ".mp4" if video else ".png"
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name.endswith(ext), f"Unsafe media name {name}")
        if video:
            require((media/name).stat().st_size==video["bytes"], "Unexpected video size "+name)
        if name not in assets:
            p = media / name
            require(p.is_file() and not p.is_symlink() and digest(p) == expected, f"Missing or changed {name}")
            if video:
                verify_video(p, video)
            else:
                with Image.open(p) as im:
                    require(im.mode == "RGB" and im.size == (480,320) and im.format == "PNG", name)
                    im.load()
            assets[name] = expected
        require(expected == assets[name], f"Conflicting media {name}")
        return "media/"+name

    def insert(obj, key, val):
        require(key not in obj or obj[key] == val, f"Conflicting review data {key}")
        obj[key] = val

    for path in sorted(checks.glob("*.json")):
        doc = json.loads(path.read_bytes())
        if path.name.startswith("tri_") or not isinstance(doc,dict) or not ("case" in doc and "rows" in doc):
            continue
        case = doc["case"]
        require(case in KEYS and doc["checkpoint"] == MODEL and doc["verified"] is True, path.name)
        require(re.fullmatch(r"[A-Za-z0-9_.-]+\.json", path.name), path.name)
        evidence[path.name] = digest(path)
        item = cases.setdefault(case, {"proofs":[]})
        item["proofs"].append(path.name)
        if path.name.startswith("qwen_") or "camera" in doc and any("route" in r for r in doc["rows"]):
            cam = doc["camera"]
            require(case == "delete_a3" and cam in ("front","front_right"), "Qwen camera")
            require(doc.get("seed",42)==42 and doc.get("num_inference_steps",40)==40, "Qwen recipe")
            predicted=set()
            for r in doc["rows"]:
                if r["route"] == "native_no_dominant_a3":
                    continue
                require(r["route"] == "static_c" and r["raw"] in KEYS[case], "Qwen route")
                key=f"raw{r['raw']:03d}"
                require(key not in predicted,"Duplicate Qwen frame")
                predicted.add(key)
                insert(item.setdefault("qwen",{}).setdefault(cam,{}), r["raw"], file(r["file"],r["sha256"]))
            if "predictions" in doc:
                require(set(doc["predictions"])==predicted
                        and all(p.get("steps",40)==40 for p in doc["predictions"].values()),
                        "Qwen rows differ from diffusion calls")
            require(doc.get("calls",len(predicted))==len(predicted),"Qwen prediction count")
            continue
        require(type(doc["probe"]) is bool and doc["fps"] == 10, "Wrong phase")
        probe = doc["probe"]
        kind = "probe" if probe else "video"
        raws = KEYS[case] if probe else list(range(N))
        require(doc["frames"] == len(raws) and len(doc["rows"]) == len(CAM)*len(raws), "Incomplete triplets")
        expected = {(c,i) for c in CAM for i in raws}
        rows = {c:{} for c in CAM}
        for r in doc["rows"]:
            cam,i = r["camera"],r["raw"]
            require((cam,i) in expected, f"Wrong or duplicate frame {cam}/{i}")
            expected.remove((cam,i))
            data = {k:r[k] for k in ("a9_pixels","a3_pixels","changed")}
            for k in ("log_a9_pixels","log_a3_pixels"):
                if k in r:
                    data[k] = r[k]
            if case == "delete_a3":
                require(data["a3_pixels"] == 0, "Removed owner")
            if probe:
                require(r["file"] == f"{case}_{cam}_{i:03d}.png"
                        and r["log_file"] == f"log_{cam}_{i:03d}.png", "Probe label")
                data["src"] = file(r["file"],r["sha256"])
                insert(log_still.setdefault(cam,{}), i, file(r["log_file"],r["log_sha256"]))
            rows[cam][i] = data
        require(not expected, "Missing raw frames")
        insert(item,kind,rows)
        if not probe:
            seen=set()
            for v in doc["videos"]:
                key,cam,method = v["case"],v["camera"],v["method"]
                require(key in ("log",case) and cam in CAM and (key,cam,method) not in seen, "Wrong video")
                seen.add((key,cam,method))
                require(method == "native" or (method == "recam" and key == case and cam == "front"),
                        "ReCam requires the edited front camera")
                require(v["file"] == f"{key}_{cam}_{method}.mp4", "Video label")
                src = file(v["file"], v["sha256"], v)
                if method == "recam":
                    w = doc["windows"]
                    require(w["first_of_second"]==99 and w["cuda_smoke_s"]>=600
                            and len(w["overlap_mae"])==43 and set(w["formal"])=={"0","78"},
                            "Missing complete front ReCam proof")
                    insert(item, "recam", src)
                else:
                    insert(log_video if key=="log" else item.setdefault("files",{}),cam,src)
            require(all((case,c,"native") in seen for c in CAM)
                    and bool(doc["recam"]) == ((case,"front","recam") in seen), "Video set")
    require(cases, "No verified reviews")
    add_tricam(checks, cases, evidence, file)
    if "delete_a3" in cases:
        add_a3_inputs(checks, cases["delete_a3"], evidence)
    for case,item in cases.items():
        require("probe" in item or "video" in item, f"No native {case}")
        if "video" in item:
            require(set(log_video)==set(CAM), "Export log videos with --baseline for the first full run")
        if "qwen" in item:
            require("probe" in item, "Qwen comparison needs the matching probe")
        values=plans[case]
        item["gaps"]=[round(r["gap_m"],4) for r in values]
        field=next((k for k in ("ego_right_m","a9_longitudinal_delta_m","ego_longitudinal_delta_m")
                    if k in values[0] and any(r[k] for r in values)),None)
        if case!="delete_a3":
            require(field is not None, case)
            item["offsets"]=[round(r[field],5) for r in values]
    data=dict(checkpoint=MODEL, groups={k:list(v[0]) for k,v in GROUPS.items()}, keys=KEYS, cases=cases,
              media_count=len(assets), proofs=evidence, log_video=log_video, log_still=log_still,
              log_gaps=[round(r["gap_m"],4) for r in plans["delete_a3"]])
    speed=checks/"tri_speed_receipt.json"
    if speed.is_file():
        profile=json.loads(speed.read_bytes())
        require(profile["native_checkpoint"]==MODEL and profile["shared_partial_windows"]==0,"Wrong timing data")
        active=profile.get("sampling")
        if active:
            require(active["case"] in cases and active["camera"] in CAM and active["start"] in (0,78)
                    and 0<=active["steps"]<=active["total"]==50,"Invalid sampling state")
        evidence[speed.name]=digest(speed)
        data["asOf"]=profile["created"][:16]
        data["sampling"]=active
    ref=checks/"tri_reference.json"
    if ref.exists():
        before=json.loads(ref.read_bytes())
        require(before["case"]=="keep" and before["checkpoint"]==MODEL and before["frames"]==N
                and before["fps"]==10 and before["raw"]==[0,198] and before["cut"]==99
                and before["source"]=="actual" and before["condition"]=="35K"
                and set(before["streams"])==set(CAM),"Wrong unedited basis")
        files={}
        for c in CAM:
            v=before["streams"][c]
            require(v["camera"]==c and v["file"]=="unedited_"+c+"_recam.mp4" and
                    v["stage"]==v["method"]=="recam" and v["pts_verified"]==N,"Wrong baseline camera")
            files[c]=file(v["file"],v["sha256"],v)
        require(len(set(v["sha256"] for v in before["streams"].values()))==3,"Duplicate baseline")
        evidence[ref.name]=digest(ref)
        data.update(baseline=dict(files=files,cut=before["cut"],source=before["source"],proof=ref.name),
                    media_count=len(assets))
    text="window.GPU="+json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":"))+";\n"
    target=page/"data.js"
    if not check:
        temp=target.with_suffix(".part")
        temp.write_bytes(text.encode())
        temp.replace(target)
    require(target.read_bytes()==text.encode(),"Published index is stale")
    print("Verified", sorted(cases), "media",len(assets),digest(target),flush=True)
    return data


def browser_check(folder, every_frame=False):
    """Exercise the offline page, checking every active group, variant and camera."""
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as engine:
        browser=engine.chromium.launch(channel="chrome",headless=True)
        for width in (1440,780,375):
            page=browser.new_page(viewport=dict(width=width,height=880))
            page.on("pageerror",lambda err: errors.append(str(err)))
            page.on("console",lambda msg: errors.append(msg.text) if msg.type=="error" else None)
            # Track the actual draw sources without accessing cross-file pixels.
            page.add_init_script("""{
              const orig=CanvasRenderingContext2D.prototype.drawImage;
              CanvasRenderingContext2D.prototype.drawImage=function(src,...args){
                orig.call(this,src,...args);
                this.canvas.drawn={src:src.currentSrc,time:src.currentTime,args,
                  from:src instanceof HTMLCanvasElement?src:null};
              };
              // Observe the actual BEV renderer, including the initial deep link.
              let renderBev;
              Object.defineProperty(window,'drawSceneBev',{configurable:true,
                get(){return renderBev;},
                set(fn){renderBev=function(canvas,key,raw,edited){
                  const result=fn.apply(this,arguments);
                  canvas.bevDraw={key,raw,edited};
                  return result;
                };}
              });
              // Detached videos are invisible to querySelectorAll. Track source
              // assignment as well as canvas paints to catch eager native loads.
              const sources=window.__mediaLoads=[];
              const record=url=>{
                if(url) sources.push({url:new URL(url,location.href).href,
                  view:document.querySelector('#gallery')?.dataset.view,
                  open:!!document.querySelector('#native-check')?.open});
              };
              const proto=HTMLMediaElement.prototype;
              const src=Object.getOwnPropertyDescriptor(proto,'src');
              Object.defineProperty(proto,'src',{...src,set(value){
                record(value);src.set.call(this,value);
              }});
              const attr=proto.setAttribute;
              proto.setAttribute=function(k,value){
                if(k.toLowerCase()==='src') record(value);
                return attr.call(this,k,value);
              };
              window.__nativeLoads=()=>{
                const originals=[window.GPU.log_video,...Object.values(window.GPU.cases).map(rec=>rec.files)];
                const files=new Set(originals.flatMap(v=>Object.values(v||{}).map(f=>new URL(f,location.href).href)));
                return sources.filter(r=>files.has(r.url));
              };
              window.__checkReCam=(chosen,cams,version,i)=>{
                const data=window.GPU, gallery=document.querySelector('#gallery');
                const names={bev:'BEV 轨迹',front_left:'左前视',front:'正前视',front_right:'右前视'};
                const item=data.cases[chosen];
                const paths=version==='aligned'?item.aligned?.outputs:item.outputs||{front:item.recam};
                const cols=['bev',...cams], cards=Array.from(gallery.children);
                return cards.length===cols.length*2 && cards.every((card,j)=>{
                  const edited=j<cols.length, c=cols[j%cols.length], canvas=card.querySelector('canvas');
                  if(!card.matches('button.shot') || card.dataset.case!==(edited?'recam':'baseline') ||
                     card.dataset.camera!==c || +card.dataset.raw!==i || !canvas ||
                     canvas.width!==832 || canvas.height!==480 ||
                     card.querySelector('strong')?.textContent!==(edited?'编辑后':'编辑前') ||
                     card.querySelector('.imageTitle span')?.textContent!==names[c] ||
                     card.offsetTop!==cards[edited?0:cols.length].offsetTop ||
                     (!edited && (card.offsetTop<=cards[0].offsetTop ||
                                   card.offsetLeft!==cards[j-cols.length].offsetLeft))) return false;
                  if(c==='bev'){
                    const call=canvas.bevDraw;
                    return call?.key===chosen && call.raw===i && call.edited===edited;
                  }
                  const path=edited?paths[c]:data.baseline.files[c], draw=canvas.drawn;
                  return Boolean(path && draw && draw.src===new URL(path,location.href).href &&
                    Math.floor(draw.time*10)===i && draw.args.join(',')==='0,0');
                });
              };
            }""")
            url=(folder/"index.html").resolve().as_uri()
            page.goto(url)
            page.wait_for_selector("#gallery[aria-busy=false]",timeout=15000)
            stats=page.evaluate("""async everyFrame=>{
              const one=s=>document.querySelector(s);
              const keys=(id,field)=>Array.from(one('#'+id).children,b=>b.dataset[field]);
              const gallery=one('#gallery');
              const data=window.GPU;
              const deletion=data.cases.delete_a3;
              const streams=(k,v)=>v==='aligned'?data.cases[k]?.aligned?.outputs || {}:
                data.cases[k]?.outputs || (data.cases[k]?.recam ? {front:data.cases[k].recam} : {});
              const cams=['front_left','front','front_right'];
              const selected=c=>c==='triple'?cams:c==='pair'?cams.slice(1):[c];
              const delivered=item=>item?.audit?.sync_pass===true && item.audit.cross_view_pass===true &&
                item.readout?.count===199 && cams.every(c=>item.outputs?.[c]);
              const preferredVersion=item=>delivered(item?.aligned)?'aligned':'raw';
              const available=k=>delivered(data.cases[k]) || delivered(data.cases[k]?.aligned);
              const paired=(data.keys.delete_a3 || []).filter(i=>
                ['front','front_right'].every(c=>deletion?.qwen?.[c]?.[i]));
              let shots=0, draws=0, movie=false, recamMovie=false, comparisons=0, nativeToggles=0, recamZooms=0;
              const native=one('#native-check'), originals=one('#native-gallery');
              const links=new Set(), pairVideo=new Set(), triFrames={}, alignedFrames={};
              function test(ok,label){ if(!ok) throw Error(label+" "+JSON.stringify(gallery.dataset)); }
              async function ready(){
                const t=performance.now();
                while(gallery.getAttribute('aria-busy')==='true'){
                  test(performance.now()-t<15000,'timeout');
                  await new Promise(r=>requestAnimationFrame(r));
                }
                test(one('#error').hidden,'decode');
                test(document.body.scrollWidth<=innerWidth,'overflow');
                for(const a of document.links){
                  if(a.hash) test(one(a.hash),'missing anchor');
                  else links.add(a.getAttribute('href'));
                }
                const v=gallery.dataset.view, full=['video','recam'].includes(v);
                const chosen=gallery.dataset.variant, version=gallery.dataset.version;
                const camera=one('#cameras [aria-pressed=true]').dataset.camera;
                const waiting=v==='recam' && !selected(camera).every(c=>streams(chosen,version)[c]);
                test(gallery.hidden===waiting && one('#pending').hidden===!waiting,'unavailable display');
                test(native.hidden===(v!=='recam'||waiting),'native disclosure');
                test(native.contains(one('#framing')) && native.contains(originals),'native controls');
                if(native.hidden || !native.open) test(!originals.childElementCount,'collapsed native gallery');
                if(v==='recam'){
                  const item=data.cases[chosen], fixed=version==='aligned';
                  const current=fixed ? item.aligned : item, a=current?.audit;
                  const status=one('#stream-status');
                  test(one('#versions').hidden===!item.aligned,'version switch');
                  if(item.aligned) test(one('#versions [aria-pressed=true]').dataset.version===version,'version');
                  const expected=delivered(current)?'pass':a && !(a.sync_pass && a.cross_view_pass)?'failed':'partial';
                  test(status.dataset.state===expected,'current verdict');
                  test(status.querySelector('.readout')?.getAttribute('href')===(delivered(current)?
                    'checks/'+current.readout.file:undefined),'current downstream receipt');
                  const cut=current?.cut ?? 99;
                  test([cut-1,cut].every(i=>keys('frames','raw').includes(String(i))),'cut navigation');
                  if(a) test(status.querySelector('a').getAttribute('href')==='checks/'+a.file,'current audit');
                  if(fixed && !(item.audit.sync_pass && item.audit.cross_view_pass))
                    test(status.querySelector('.warning').getAttribute('href')==='checks/'+item.audit.file,
                      'raw warning');
                  for(const b of one('#cameras').children)
                    test(b.disabled===!selected(b.dataset.camera).every(c=>streams(chosen,version)[c]),'camera availability');
                }
                if(waiting){
                  test(!gallery.childElementCount && one('#timeline').hidden,'no substitution');
                  return;
                }
                const i=+gallery.dataset.raw;
                const match=one('#framing [aria-pressed=true]')?.dataset.framing==='match';
                if(v==='recam'){
                  const shown=selected(camera);
                  test(window.__checkReCam(chosen,shown,version,i),'comparison order, title, BEV or video');
                  for(const id of ['#scrub','#zoom-scrub']){
                    const s=one(id);
                    test(+s.min===0 && +s.max===198 && +s.step===1 && +s.value===i,'comparison timeline');
                  }
                  if(native.open){
                    test(!one('#framing').hidden && originals.childElementCount===shown.length &&
                      Array.from(originals.children).every((e,j)=>e.matches('button.shot') &&
                        e.dataset.case===chosen && e.dataset.camera===shown[j] &&
                        e.offsetTop===originals.firstElementChild.offsetTop &&
                        e.querySelector('strong').textContent==='35K 原生'),'native row');
                  }
                  if(camera==='triple'){
                    const triplets=version==='aligned'?alignedFrames:triFrames;
                    (triplets[chosen] ??= new Set()).add(i);
                  }
                  shots+=gallery.childElementCount;
                  comparisons++;
                }
                if(gallery.dataset.group==='delete'){
                  const label=key=>one('#views [data-view="'+key+'"]').textContent;
                  if(deletion.video) test(label('video').includes('199 帧'),'native duration');
                  if(deletion.probe) test(label('probe').includes(String(data.keys.delete_a3.length)),'probe count');
                  if(paired.length && camera==='pair')
                    test(label('qwen').includes(paired.length+' 对关键帧'),'paired Qwen count');
                  if(v==='qwen' && camera!=='pair')
                    test(label('qwen').includes(Object.keys(deletion.qwen[camera]).length+' 张关键帧'),'Qwen count');
                }
                if(camera==='pair' && v!=='recam'){
                  const columns=v==='qwen'?['log','delete_a3',v]:['log','delete_a3'];
                  const expected=['front','front_right'].flatMap(c=>columns.map(k=>c+'/'+k));
                  const actual=Array.from(gallery.children,e=>e.dataset.camera+'/'+e.dataset.case);
                  test(gallery.dataset.group==='delete' && expected.join()===actual.join(),'pair layout');
                  test(gallery.firstChild.offsetTop===gallery.children[columns.length-1].offsetTop
                    && gallery.firstChild.offsetTop<gallery.lastChild.offsetTop,'camera rows');
                  if(full){
                    // The six probe buttons are shortcuts, not the video timeline.
                    test(i>=0 && i<=198 && !one('#play').hidden,'paired video raw');
                    for(const id of ['#scrub','#zoom-scrub']){
                      const s=one(id);
                      test(+s.min===0 && +s.max===198 && +s.step===1 && +s.value===i,'paired video slider');
                    }
                    if(v==='video') pairVideo.add(i);
                  }else{
                    const ids=data.keys.delete_a3.filter(t=>v!=='qwen'||
                      ['front','front_right'].every(c=>data.cases.delete_a3.qwen[c]?.[t]));
                    test(ids.includes(i) && ids.join()===keys('frames','raw').join()
                      && +one('#scrub').max===ids.length-1 && +one('#scrub').value===ids.indexOf(i),'pair times');
                  }
                }
                if(v==='qwen'){
                  const q=data.cases.delete_a3.qwen;
                  const shared=Object.keys(q.front || {}).some(t=>q.front_right?.[t]);
                  test(Boolean(one('#cameras [data-camera=pair]'))===shared,'Qwen intersection');
                  test(one('#note').textContent.includes('raw070')===(i===70 && camera!=='front_right'),'front note');
                  test(one('#note').textContent.includes('raw090')===(i===90 && camera!=='front'),'right note');
                }
                for(const card of (v==='recam'?originals:gallery).children){
                  const {camera:c,case:k,raw}=card.dataset;
                  const canvas=card.querySelector('canvas'), drawn=canvas.drawn;
                  test(+raw===i && drawn && (camera==='triple'||camera==='pair'||camera===c),'sync');
                  const crop=v==='recam' && match;
                  test(canvas.width===(crop?832:480) && canvas.height===(crop?480:320),'size');
                  test(drawn.args.join(',')===(crop?'0,-38,832,555':'0,0'),'crop extent');
                  if(full){
                    const src=k==='log'?data.log_video[c]:data.cases[k].files[c];
                    test(drawn.src.endsWith(src) && Math.floor(drawn.time*10)===i,'video index');
                  } else {
                    const src=k==='log'?data.log_still[c][i]:k==='qwen'?data.cases.delete_a3.qwen[c][i]:data.cases[k].probe[c][i].src;
                    test(drawn.src.endsWith(src),'image index');
                  }
                  shots++;
                }
                draws++;
              }
              async function hit(s){one(s).click();await ready();}
              async function scrub(id,val){
                const node=one('#'+id);
                node.value=val;node.dispatchEvent(new Event('input'));await ready();
              }
              async function disclose(open){
                test(!native.hidden && native.open!==open,'native toggle start');
                await new Promise((resolve,reject)=>{
                  const timer=setTimeout(()=>reject(Error('native toggle timed out')),5000);
                  native.addEventListener('toggle',()=>{
                    clearTimeout(timer);requestAnimationFrame(resolve);
                  },{once:true});
                  native.querySelector('summary').click();
                });
                await ready();
                test(native.open===open,'native toggle end');
                nativeToggles++;
              }
              const comparisonState=()=>JSON.stringify(Array.from(gallery.children,card=>{
                const canvas=card.querySelector('canvas');
                return [card.dataset.case,card.dataset.camera,card.dataset.raw,canvas.clientWidth,canvas.clientHeight,
                  canvas.bevDraw,canvas.drawn?.src,canvas.drawn?.time];
              }));
              function zoomCard(card){
                const canvas=card.querySelector('canvas'), box=one('#zoom-image');
                const title=card.querySelector('strong').textContent;
                const camera=card.querySelector('.imageTitle span').textContent;
                card.click();
                const check=()=>{
                  test(one('#zoom').open && box.drawn?.from===canvas &&
                    box.width===canvas.width && box.height===canvas.height,'zoom canvas');
                  const text=one('#zoom-title').textContent;
                  test(text.includes(title) && (card.closest('#native-gallery') || text.includes(camera)),
                    'zoom title '+title+' '+camera);
                  test(one('#zoom-stamp').textContent==='raw'+gallery.dataset.raw.padStart(3,'0'),'zoom stamp');
                };
                check();
                recamZooms++;
                return check;
              }
              await ready();
              test(!native.open && !originals.childElementCount,'35K collapsed initially');
              if(gallery.dataset.view==='recam') test(!window.__nativeLoads().length,'cold ReCam native request');
              one('#coverage summary').click();
              test(document.body.scrollWidth<=innerWidth,'coverage overflow');
              const edits=Object.values(data.groups).flat();
              let accepted=0;
              for(const k of edits){
                let passed=false;
                for(const v of ['raw','aligned']){
                  const row=one('#matrix [data-edit="'+k+'"][data-version="'+v+'"]');
                  const item=v==='raw'?data.cases[k]:data.cases[k]?.aligned;
                  if(v==='aligned' && !item){test(!row,'unexpected correction');continue;}
                  const audit=item?.audit, seen=streams(k,v);
                  for(const [j,c] of cams.entries())
                    test(row.cells[j+1].textContent===(seen[c]?'199':'—'),'camera coverage '+k);
                  for(const [j,f] of ['sync_pass','cross_view_pass'].entries()){
                    const expected=audit?(audit[f]?'通过':'未过'):Object.keys(seen).length===3?'待验':'—';
                    test(row.cells[4+j].textContent===expected,'audit status '+k);
                  }
                  const read=delivered(item);
                  test(row.cells[6].textContent===(read?'199':audit?.sync_pass&&audit?.cross_view_pass?'待验':'—'),
                    'downstream count '+k);
                  if(read){
                    test(row.cells[6].querySelector('a').getAttribute('href')==='checks/'+item.readout.file,
                      'downstream receipt '+k);
                    passed=true;
                  }
                }
                if(passed) accepted++;
              }
              test(one('#progress').textContent.includes(accepted+'/'+edits.length+' 组'),'accepted coverage');
              if(one('#matrix button')) await hit('#matrix button');
              else one('#coverage summary').click();
              for(const group of keys('groups','group')){
                const changed=gallery.dataset.group!==group;
                await hit('#groups [data-group="'+group+'"]');
                if(changed){
                  const preferred=data.groups[group]?.find(available);
                  if(preferred) test(gallery.dataset.view==='recam' && gallery.dataset.triple==='true' &&
                    gallery.dataset.variant===preferred && gallery.dataset.version===preferredVersion(data.cases[preferred]),
                    'group defaults to delivered triplet');
                  else test(gallery.dataset.view!=='recam','no default before readout');
                }
                if(group==='delete' && deletion.video){
                  await hit('#views [data-view=video]');
                  test(gallery.dataset.view==='video' && gallery.dataset.pair==='true','explicit native delete video');
                  if(paired.length){
                    const raw=paired[Math.floor(paired.length/2)];
                    await scrub('scrub',raw);
                    for(const next of ['qwen','video']){
                      await hit('#views [data-view="'+next+'"]');
                      test(gallery.dataset.pair==='true' && gallery.dataset.view===next
                        && +gallery.dataset.raw===raw,'paired video/Qwen switch');
                    }
                  }
                }
                for(const view of keys('views','view')){
                  await hit('#views [data-view="'+view+'"]');
                  if(view==='recam'){
                    for(const k of keys('variants','case')){
                      await hit('#variants [data-case="'+k+'"]');
                      test(gallery.dataset.variant===k,'variant');
                      const corrected=Boolean(data.cases[k].aligned);
                      test(gallery.dataset.version===preferredVersion(data.cases[k]),'preferred ReCam version');
                      if(!Object.keys(streams(k)).length) continue;
                      for(const cam of keys('cameras','camera')){
                        const button='#cameras [data-camera="'+cam+'"]';
                        if(one(button).disabled) continue;
                        await hit(button);
                        test(one('#cameras [aria-pressed=true]').dataset.camera===cam,'chosen camera');
                        const values=cam==='triple' && everyFrame ? Array.from({length:199},(_,i)=>i) :
                          [0,80,98,99,103,198];
                        for(const v of corrected?['raw','aligned']:['raw']){
                          if(corrected){
                            const position=gallery.dataset.raw;
                            await hit('#versions [data-version="'+v+'"]');
                            test(gallery.dataset.version===v && gallery.dataset.raw===position &&
                              one('#cameras [aria-pressed=true]').dataset.camera===cam,'version change');
                          }
                          for(const raw of values){
                            await scrub('scrub',raw);
                            test(+gallery.dataset.raw===raw,'ReCam frame');
                          }
                        }
                        test(!native.open,'35K stays collapsed');
                        if(cam==='triple' && !recamMovie){
                          await scrub('scrub',97);
                          one('#play').click();
                          const t=performance.now();
                          while(+gallery.dataset.raw<100){
                            test(performance.now()-t<12000,'comparison playback');
                            await new Promise(r=>setTimeout(r,40));
                          }
                          one('#play').click();
                          await ready();
                          recamMovie=true;
                        }
                        await scrub('scrub',160);
                        for(const row of ['recam','baseline']){
                          for(const column of ['bev',selected(cam)[0]]){
                            const card=one('#gallery [data-case='+row+'][data-camera='+column+']');
                            const check=zoomCard(card);
                            if(column==='bev') {
                              await scrub('zoom-scrub',99);
                              check();
                              test(+gallery.dataset.raw===99,'zoom timeline');
                              await scrub('zoom-scrub',160);
                              check();
                            }
                            one('#close').click();
                          }
                        }
                        const before=comparisonState();
                        await disclose(true);
                        test(comparisonState()===before,'comparison changed on native expansion');
                        test(one('#framing [data-framing=match]').getAttribute('aria-pressed')==='true','default crop');
                        const geometry=()=>Array.from(originals.children,n=>n.querySelector('canvas').clientWidth).join(',');
                        const widths=geometry();
                        for(const framing of ['full','match']){
                          await hit('#framing [data-framing='+framing+']');
                          test(geometry()===widths && comparisonState()===before,'stable toggle');
                          const check=zoomCard(originals.firstElementChild);
                          test(one('#zoom-image').width===(framing==='full'?480:832),'zoom crop');
                          await scrub('zoom-scrub',99);
                          check();
                          test(+gallery.dataset.raw===99,'zoom frame');
                          one('#close').click();
                          await scrub('scrub',160);
                        }
                        await disclose(false);
                        test(comparisonState()===before,'comparison changed on native collapse');
                        const loaded=window.__mediaLoads.length;
                        await scrub('scrub',103);
                        test(window.__mediaLoads.length===loaded,'collapsed seek loaded media');
                      }
                    }
                    continue;
                  }
                  for(const cam of keys('cameras','camera')){
                    await hit('#cameras [data-camera="'+cam+'"]');
                    if(cam==='pair' && view==='video'){
                      for(let raw=0;raw<199;raw++){
                        await scrub('scrub',raw);
                        test(+gallery.dataset.raw===raw,'paired video frame');
                      }
                      one('#gallery .shot:last-child').click();
                      await scrub('zoom-scrub',123);
                      test(one('#zoom-stamp').textContent==='raw123','paired video zoom');
                      one('#close').click();
                    }
                    if((cam==='pair' && view==='probe') || view==='qwen'){
                      for(const t of keys('frames','raw')) await hit('#frames [data-raw="'+t+'"]');
                      if(cam==='pair'){
                        one('#gallery .shot:last-child').click();
                        test(one('#zoom').open && one('#zoom-image').drawn,'pair zoom');
                        await scrub('zoom-scrub',0);
                        one('#close').click();
                      }
                    }
                  }
                  for(const s of keys('sizes','size')) await hit('#sizes [data-size="'+s+'"]');
                  for(const k of keys('variants','case')) await hit('#variants [data-case="'+k+'"]');
                  await scrub('scrub',0);
                  if(!movie && ['video','recam'].includes(view)){
                    one('#play').click();
                    const t=performance.now();
                    while(+gallery.dataset.raw<2){
                      test(performance.now()-t<12000,'playback');
                      await new Promise(r=>setTimeout(r,50));
                    }
                    one('#play').click(); await ready(); movie=true;
                  }
                  await scrub('scrub',one('#scrub').max);
                  one('.shot').click(); one('#after').click();
                  test(one('#zoom').open && one('#zoom-image').drawn,'zoom');
                  await scrub('zoom-scrub',0);
                  test(one('#zoom-stamp').textContent==='raw'+gallery.dataset.raw.padStart(3,'0'),'zoom index');
                  one('#close').click();
                }
              }
              one('#records summary').click();
              test(document.body.scrollWidth<=innerWidth,'links');
              test(!window.__nativeLoads().some(r=>r.view==='recam'&&!r.open),'eager native video load');
              test(pairVideo.size===(data.cases.delete_a3?.video?199:0),'paired video coverage');
              for(const k of edits){
                if(data.cases[k] && cams.every(c=>streams(k)[c]))
                  test(triFrames[k]?.size>=(everyFrame?199:6),'ReCam triplet coverage '+k);
                if(data.cases[k]?.aligned)
                  test(alignedFrames[k]?.size>=(everyFrame?199:6),'corrected triplet coverage '+k);
              }
              const triVideoFrames=Object.fromEntries(Object.entries(triFrames).map(([k,v])=>[k,v.size]));
              const alignedVideoFrames=Object.fromEntries(Object.entries(alignedFrames).map(([k,v])=>[k,v.size]));
              return {width:innerWidth,draws,shots,movie,recamMovie,comparisons,nativeToggles,recamZooms,
                pairVideoFrames:pairVideo.size,paired,accepted,triVideoFrames,
                deleteDefault:available('delete_a3')?'recam':'video',
                alignedVideoFrames,links:Array.from(links)};
            }""",every_frame)
            links=stats.pop("links")
            from urllib.parse import unquote, urlsplit
            missing=[]
            for link in links:
                parsed=urlsplit(link)
                if parsed.scheme or parsed.netloc or not (folder/unquote(parsed.path)).is_file():
                    missing.append(link)
            require(not missing,"Unresolved link "+str(missing))
            stats["links"]=len(links)
            routes=[]
            if stats["pairVideoFrames"]:
                routes.extend([("?group=delete",stats["deleteDefault"],80,199),
                               ("?group=delete&view=video&camera=pair&raw=66","video",66,199)])
            if stats["paired"]:
                raw=stats["paired"][-1]
                routes.append((f"?group=delete&view=qwen&camera=pair&raw={raw}","qwen",raw,len(stats["paired"])))
            for query,stage,raw,count in routes:
                page.goto(url+query)
                page.wait_for_selector("#gallery[aria-busy=false]",timeout=15000)
                require(page.evaluate("""([stage,raw,count])=>{
                  const one=s=>document.querySelector(s), gallery=one('#gallery');
                  const layout=stage==='recam'?'triple':'pair';
                  return one('#error').hidden && gallery.dataset.group==='delete' &&
                    gallery.dataset.view===stage && gallery.dataset[layout]==='true' && +gallery.dataset.raw===raw &&
                    +one('#scrub').max===count-1 && (stage==='recam'?
                      window.__checkReCam('delete_a3',['front_left','front','front_right'],gallery.dataset.version,raw)
                        && !one('#native-check').open && !window.__nativeLoads().length :
                      gallery.children.length===(stage==='video'?4:6) &&
                      [...gallery.children].every(card=>+card.dataset.raw===raw && card.querySelector('canvas').drawn)) &&
                    document.body.scrollWidth<=innerWidth;
                }""",[stage,raw,count]),"Direct route failed "+query)
            stats["deleteRoutes"]=len(routes)
            # Exercise deep links to a real stream, a full triplet, and an unavailable
            # camera. A requested ReCam target may never fall through to an original.
            samples=page.evaluate("""()=>{
              const picked=new Map(), cams=['front_left','front','front_right'];
              for(const [k,v] of Object.entries(window.GPU.cases)){
                if(!v.video) continue;
                const o=v.outputs || (v.recam?{front:v.recam}:{});
                if(o.front) picked.set('front',[k,'front',1,'']);
                else picked.set('missing',[k,'front',0,'']);
                if(k==='delete_a3' && o.front && o.front_right) picked.set('pair',[k,'pair',2,'']);
                if(cams.every(c=>o[c])) picked.set('triple',[k,'triple',3,'']);
                else picked.set('partial',[k,'triple',0,'']);
                if(v.aligned){
                  picked.set('preferred',[k,'triple',3,'']);
                  picked.set('aligned',[k,'triple',3,'aligned']);
                  picked.set('raw',[k,'triple',3,'raw']);
                }else picked.set('unavailable',[k,'triple',0,'aligned']);
              }
              return Array.from(picked.values());
            }""")
            for case,cam,count,version in samples:
                query=f"?case={case}&view=recam&camera={cam}&raw=103"
                if version:
                    query += "&version="+version
                page.goto(url+query)
                page.wait_for_selector("#gallery[aria-busy=false]",state="attached",timeout=15000)
                require(page.evaluate("""([k,c,n,version])=>{
                  const gallery=document.querySelector('#gallery');
                  const selected=document.querySelector('#cameras [aria-pressed=true]');
                  const item=window.GPU.cases[k];
                  const v=version || (item.aligned?.readout?.count===199?'aligned':'raw');
                  if(gallery.dataset.variant!==k || gallery.dataset.view!=='recam' ||
                    gallery.dataset.version!==v || selected.dataset.camera!==c ||
                    !document.querySelector('#error').hidden) return false;
                  const native=document.querySelector('#native-check');
                  if(native.open || document.querySelector('#native-gallery').childElementCount ||
                     window.__nativeLoads().length) return false;
                  if(!n) return gallery.hidden && native.hidden && !gallery.children.length &&
                    !document.querySelector('#pending').hidden;
                  const cams=c==='triple'?['front_left','front','front_right']:c==='pair'?['front','front_right']:[c];
                  return !gallery.hidden && !native.hidden && cams.length===n && +gallery.dataset.raw===103 &&
                    window.__checkReCam(k,cams,v,103) && document.body.scrollWidth<=innerWidth;
                }""",[case,cam,count,version]), "ReCam route failed "+query)
            stats["recamRoutes"]=len(samples)
            require(not errors,errors)
            page.close()
            print("Chrome",json.dumps(stats),flush=True)
        browser.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page",type=Path,default=PAGE)
    p.add_argument("--check",action="store_true")
    p.add_argument("--browser",action="store_true")
    p.add_argument("--all-tri-frames",action="store_true",help="Check every triplet at every width in Chrome")
    args=p.parse_args()
    build(args.page,args.check)
    if args.browser or args.all_tri_frames:
        browser_check(args.page,args.all_tri_frames)
