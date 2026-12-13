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


def build(page=PAGE, check=False):
    media, checks = page/"media", page/"checks"
    require(checks.is_dir() and media.is_dir(), "No review data")
    cases, assets, evidence = {}, {}, {}
    log_video, log_still = {}, {}
    plans = load()

    def file(name, expected, video=None):
        ext = ".mp4" if video else ".png"
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name.endswith(ext), f"Unsafe media name {name}")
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
        if not isinstance(doc,dict) or not ("case" in doc and "rows" in doc):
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
                    insert(item, "recam", src)
                else:
                    insert(log_video if key=="log" else item.setdefault("files",{}),cam,src)
            require(all((case,c,"native") in seen for c in CAM)
                    and bool(doc["recam"]) == ((case,"front","recam") in seen), "Video set")
    require(cases, "No verified reviews")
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
    text="window.GPU="+json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":"))+";\n"
    target=page/"data.js"
    if not check:
        temp=target.with_suffix(".part")
        temp.write_bytes(text.encode())
        temp.replace(target)
    require(target.read_bytes()==text.encode(),"Published index is stale")
    print("Verified", sorted(cases), "media",len(assets),digest(target),flush=True)
    return data


def browser_check(folder):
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
                this.canvas.drawn={src:src.currentSrc,time:src.currentTime,args};
              };
            }""")
            url=(folder/"index.html").resolve().as_uri()
            page.goto(url)
            page.wait_for_selector("#gallery[aria-busy=false]",timeout=15000)
            stats=page.evaluate("""async ()=>{
              const one=s=>document.querySelector(s);
              const keys=(id,field)=>Array.from(one('#'+id).children,b=>b.dataset[field]);
              const gallery=one('#gallery');
              const data=window.GPU;
              const deletion=data.cases.delete_a3;
              const paired=(data.keys.delete_a3 || []).filter(i=>
                ['front','front_right'].every(c=>deletion?.qwen?.[c]?.[i]));
              let shots=0, draws=0, movie=false;
              const links=new Set(), pairVideo=new Set();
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
                const i=+gallery.dataset.raw;
                const v=gallery.dataset.view, full=['video','recam'].includes(v);
                test(one('#framing').hidden===(v!=='recam'),'framing controls');
                const match=one('#framing [aria-pressed=true]')?.dataset.framing==='match';
                const camera=one('#cameras [aria-pressed=true]').dataset.camera;
                const chosen=one('#gallery .shot:nth-child(2)').dataset.case;
                if(gallery.dataset.group==='delete'){
                  const label=key=>one('#views [data-view="'+key+'"]').textContent;
                  if(deletion.video) test(label('video').includes('199 帧'),'native duration');
                  if(deletion.probe) test(label('probe').includes(String(data.keys.delete_a3.length)),'probe count');
                  if(paired.length && camera==='pair')
                    test(label('qwen').includes(paired.length+' 对关键帧'),'paired Qwen count');
                  if(v==='qwen' && camera!=='pair')
                    test(label('qwen').includes(Object.keys(deletion.qwen[camera]).length+' 张关键帧'),'Qwen count');
                }
                if(camera==='pair'){
                  const columns=v==='qwen'?['log','delete_a3','qwen']:['log','delete_a3'];
                  const expected=['front','front_right'].flatMap(c=>columns.map(k=>c+'/'+k));
                  const actual=Array.from(gallery.children,e=>e.dataset.camera+'/'+e.dataset.case);
                  test(gallery.dataset.group==='delete' && expected.join()===actual.join(),'pair layout');
                  test(gallery.firstChild.offsetTop===gallery.children[columns.length-1].offsetTop
                    && gallery.firstChild.offsetTop<gallery.lastChild.offsetTop,'camera rows');
                  if(v==='video'){
                    // The six probe buttons are shortcuts, not the video timeline.
                    test(i>=0 && i<=198 && !one('#play').hidden,'paired video raw');
                    for(const id of ['#scrub','#zoom-scrub']){
                      const s=one(id);
                      test(+s.min===0 && +s.max===198 && +s.step===1 && +s.value===i,'paired video slider');
                    }
                    pairVideo.add(i);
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
                for(const card of gallery.children){
                  const {camera:c,case:k,raw}=card.dataset;
                  const canvas=card.querySelector('canvas'), drawn=canvas.drawn;
                  test(+raw===i && drawn && (camera==='triple'||camera==='pair'||camera===c),'sync');
                  const crop=v==='recam' && k!=='recam' && match;
                  const wide=k==='recam'||crop;
                  test(canvas.width===(wide?832:480) && canvas.height===(wide?480:320),'size');
                  test(drawn.args.join(',')===(crop?'0,-38,832,555':'0,0'),'crop extent');
                  if(full){
                    const src=k==='log'?data.log_video[c]:k==='recam'?data.cases[chosen].recam:data.cases[k].files[c];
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
              for(const group of keys('groups','group')){
                await hit('#groups [data-group="'+group+'"]');
                if(group==='delete' && deletion.video){
                  test(gallery.dataset.view==='video' && gallery.dataset.pair==='true','default delete video');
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
                  if(view==='recam'){
                    await scrub('scrub',98); await hit('#next');
                    await scrub('scrub',160);
                    test(one('#framing [data-framing=match]').getAttribute('aria-pressed')==='true','default crop');
                    const geometry=()=>Array.from(gallery.children,n=>n.querySelector('canvas').clientWidth).join(',');
                    const widths=geometry();
                    for(const framing of ['full','match']){
                      await hit('#framing [data-framing='+framing+']');
                      test(geometry()===widths && +gallery.dataset.raw===160,'stable toggle');
                      one('.shot').click();
                      test(one('#zoom-image').width===(framing==='full'?480:832),'zoom crop');
                      one('#after').click(); one('#after').click();
                      test(one('#zoom-image').width===832 && one('#zoom-image').height===480,'zoom ReCam');
                      one('#close').click();
                    }
                  }
                  await scrub('scrub',one('#scrub').max);
                  one('.shot').click(); one('#after').click();
                  test(one('#zoom').open && one('#zoom-image').drawn,'zoom');
                  await scrub('zoom-scrub',0);
                  test(one('#zoom-stamp').textContent==='raw'+gallery.dataset.raw.padStart(3,'0'),'zoom index');
                  one('#close').click();
                }
              }
              one('summary').click();
              test(document.body.scrollWidth<=innerWidth,'links');
              test(pairVideo.size===(data.cases.delete_a3?.video?199:0),'paired video coverage');
              return {width:innerWidth,draws,shots,movie,pairVideoFrames:pairVideo.size,paired,
                links:Array.from(links)};
            }""")
            links=stats.pop("links")
            require(all((folder/link).is_file() for link in links),"Unresolved link "+str(links))
            stats["links"]=len(links)
            routes=[]
            if stats["pairVideoFrames"]:
                routes.extend([("?group=delete","video",80,199),
                               ("?group=delete&view=video&camera=pair&raw=66","video",66,199)])
            if stats["paired"]:
                raw=stats["paired"][-1]
                routes.append((f"?group=delete&view=qwen&camera=pair&raw={raw}","qwen",raw,len(stats["paired"])))
            for query,stage,raw,count in routes:
                page.goto(url+query)
                page.wait_for_selector("#gallery[aria-busy=false]",timeout=15000)
                require(page.evaluate("""([stage,raw,count])=>{
                  const one=s=>document.querySelector(s), gallery=one('#gallery');
                  return one('#error').hidden && gallery.dataset.group==='delete' &&
                    gallery.dataset.view===stage && gallery.dataset.pair==='true' && +gallery.dataset.raw===raw &&
                    +one('#scrub').max===count-1 && gallery.children.length===(stage==='video'?4:6) &&
                    [...gallery.children].every(card=>+card.dataset.raw===raw && card.querySelector('canvas').drawn) &&
                    document.body.scrollWidth<=innerWidth;
                }""",[stage,raw,count]),"Direct route failed "+query)
            stats["deleteRoutes"]=len(routes)
            require(not errors,errors)
            page.close()
            print("Chrome",json.dumps(stats),flush=True)
        browser.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page",type=Path,default=PAGE)
    p.add_argument("--check",action="store_true")
    p.add_argument("--browser",action="store_true")
    args=p.parse_args()
    build(args.page,args.check)
    if args.browser:
        browser_check(args.page)
