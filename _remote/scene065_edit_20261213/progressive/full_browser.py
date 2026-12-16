"""Exercise every published case and mode in local Chrome. --no-write skips the receipt."""
import argparse
import json
from playwright.sync_api import sync_playwright
from tri_receive import BASE, META, CAM, sha, write, require

CASES = ("right10","right025","fixed10","a7_delete")
LABELS = {"aligned":"ReCam · 校正","raw":"ReCam · 原版","native":"35K 原生",
          "guard":"构图修复 · ReCam","guardAligned":"构图修复 · 校正"}
WIDTHS = (1500,900,390)

# The videos are detached from the DOM. Observe the actual draw calls, so a stale
# canvas or incorrect raw can never pass by merely updating the slider or title.
OBSERVE = """() => {
 const calls=new WeakMap(), ctx=CanvasRenderingContext2D.prototype;
 const draw=ctx.drawImage, bev=window.drawSceneBev;
 ctx.drawImage=function(v,...rect){
   const ret=draw.call(this,v,...rect);
   if(v instanceof HTMLVideoElement)calls.set(this.canvas,{
     src:v.currentSrc, time:v.currentTime, duration:v.duration, ready:v.readyState,
     seeking:v.seeking, width:v.videoWidth, height:v.videoHeight, rect});
   return ret;
 };
 window.drawSceneBev=function(canvas,key,raw,edited){
   const ret=bev.call(this,canvas,key,raw,edited);
   calls.set(canvas,{key,raw,edited});
   return ret;
 };
 const $=id=>document.getElementById(id);
 window.frameProbe=(key,mode,raw,native=false,pixels=true)=>{
   function check(ok,msg){if(!ok)throw Error(key+"/"+mode+"/raw"+raw+" "+msg)}
   const g=R04.groups[key], stamp="raw"+String(raw).padStart(3,"0");
   check($("views").dataset.raw===String(raw) && !$("views").classList.contains("reveal")
       && $("offline").hidden && $("slider").value===String(raw) && $("raw").textContent===stamp,"timeline");
   check($("phase").textContent.includes((raw/10).toFixed(1)+" 秒"),"clock");
   if(key==="a7_delete")check($("phase").textContent.includes("a7"),"deletion");
   function gallery(id,m){
     const tiles=Array.from($(id).querySelectorAll("canvas")), hashes=[];
     check(tiles.length===8,id+" count");
     const cams=["front_left","front","front_right"];
     for(const [j,canvas] of tiles.entries()){
       const a=calls.get(canvas), edit=j<4, cam=cams[j%4-1];
       check(a && canvas.width===832 && canvas.height===480,id+" missing draw "+j);
       if(!cam)check(a.key===key && a.raw===raw && a.edited===edit,id+" BEV "+j);
       else{
         const src=edit?g.videos[m][cam]:m==="native"?
           (g.videos.base?.[cam]||"media/log_"+cam+"_native.mp4"):"media/unedited_"+cam+"_recam.mp4";
         check(a.src===new URL(src,document.baseURI).href,id+" source "+j+" "+a.src);
         check(a.ready>=2 && !a.seeking && Math.abs(a.time-(raw+.25)/10)<.004
             && Math.abs(a.duration-19.9)<.01,id+" time "+j+" "+a.time);
         const crop=a.width===480 && a.height===320;
         check((crop || a.width===832 && a.height===480)
           && a.rect.join(",")===(crop?"0,-38,832,555":"0,0,832,480"),id+" viewport "+j);
       }
       if(!pixels)continue;
       const data=canvas.getContext("2d").getImageData(0,0,832,480).data;
       let h=1,min=255,max=0;
       for(let k=0;k<data.length;k+=652){
         h=(Math.imul(h,31)+data[k])>>>0; min=Math.min(min,data[k]);max=Math.max(max,data[k]);
       }
       check(max-min>10,id+" blank "+j); hashes.push(h);
     }
     if(pixels)check(new Set(hashes.slice(1,4)).size===3 && new Set(hashes.slice(5)).size===3,id+" repeated views");
     return hashes;
   }
   const result=gallery("views",mode);
   if(native)gallery("nativeViews","native");
   return result;
 };
}"""


def wait_frame(page, raw=None):
    page.wait_for_function("""raw=>{
      const v=document.querySelector("#views");
      return !v.classList.contains("reveal") && document.querySelector("#offline").hidden
          && (raw===null || v.dataset.raw===String(raw))
    }""",arg=raw,timeout=18000)


def slide(page, raw):
    page.locator("#slider").evaluate("(x,i)=>{x.value=i;x.dispatchEvent(new Event('input'))}",raw)
    wait_frame(page,raw)


def mode_buttons(page, videos):
    choices=page.locator("#modes button").evaluate_all(
        "rows=>rows.map(b=>[b.dataset.key,b.textContent,b.disabled])")
    result={}
    for index,(key,label,disabled) in enumerate(choices):
        if not key:
            key=next((name for name,value in LABELS.items() if value==label),None)
        require(key and key!="base" and (key in videos)==(not disabled),"Mode availability "+label)
        if not disabled:
            require(key not in result,"Duplicate mode "+key)
            result[key]=index
    require(set(result)==set(videos)-{"base"},"Hidden mode "+str(list(videos)))
    return result


def exercise(page, key, mode, width, index, checks):
    # Clicking even the currently selected button forces a fresh set of canvases.
    prior=page.locator("#views canvas").first.element_handle()
    raw=int(page.locator("#slider").input_value())
    button=page.locator("#modes button").nth(index)
    if not button.is_visible():
        page.locator("#modes details summary").click()
    button.click()
    wait_frame(page,raw)
    require(not prior.evaluate("c=>c.isConnected"),"Mode did not replace the prior gallery")
    prior.dispose()
    require(page.locator("#modes button").nth(index).get_attribute("aria-pressed")=="true",
            "Wrong selected mode "+mode)
    require(page.evaluate("document.body.scrollWidth<=innerWidth+1"),"Page overflow "+str(width))

    def record(i,native=False):
        sums=page.evaluate("args=>window.frameProbe(...args)",[key,mode,i,native])
        checks.append([width,CASES.index(key),i,sums,mode,native])

    record(raw)
    target=93 if key=="a7_delete" else 39
    page.locator("#keys button").get_by_text(f"raw{target:03d}",exact=True).click()
    wait_frame(page,target)
    record(target)
    if width==WIDTHS[0]:
        cut=page.evaluate("([k,m])=>window.R04.groups[k].reviews?.[m]?.cut",[key,mode])
        points=(0,7,8,88,98,99,100,145) if key=="a7_delete" else (0,55,56,58,96,98,99,100,145)
        if isinstance(cut,int):
            points=sorted(set(points)|{cut-1,cut})
        for i in points:
            slide(page,i)
            record(i)
        if mode!="native":
            # Exercise the second synchronized 2 x 4 gallery with an actual toggle.
            page.locator("#native summary").click()
            page.wait_for_selector("#nativeViews canvas")
            wait_frame(page,145)
            slide(page,target)
            record(target,True)
            page.locator("#native summary").click()
            page.wait_for_function("()=>!document.querySelector('#nativeViews canvas')")
            wait_frame(page,target)
    slide(page,198)
    record(198)
    page.locator("#prev").click()
    wait_frame(page,197)
    record(197)
    page.locator("#play").click()
    wait_frame(page,198)
    require(page.locator("#play").inner_text()=="播放","Playback did not stop at 198")
    record(198)


def run(save=True):
    errs=[]
    checks=[]
    runs=[]
    assets=("full.html","full.js","bev.js","bev_data.js","full_data.js")
    hashes={f:sha(BASE/f) for f in assets}
    with sync_playwright() as pw:
        regular=pw.chromium.launch(channel="chrome",headless=True)
        smoke=regular.new_page(viewport={"width":1320,"height":1000})
        smoke.on("pageerror",lambda e:errs.append(str(e)))
        smoke.on("console",lambda e:errs.append(e.text) if e.type=="error" else None)
        for case in CASES:
            smoke.goto((BASE/"full.html").resolve().as_uri()+"?case="+case+"&raw=58")
            wait_frame(smoke,58)
            require(smoke.evaluate("k=>document.querySelector('#modes button[aria-pressed=true]').dataset.key===R04.groups[k].selected",case),"Wrong default")
            slide(smoke,145)
        regular.close()
        browser=pw.chromium.launch(channel="chrome",headless=True,args=["--allow-file-access-from-files"])
        p=browser.new_page(viewport={"width":1500,"height":1000})
        p.on("pageerror",lambda e:errs.append(str(e)))
        p.goto((BASE/"full.html").resolve().as_uri())
        wait_frame(p,58)
        p.evaluate(OBSERVE)
        videos=p.evaluate("()=>Object.fromEntries(Object.entries(R04.groups).map(([k,g])=>[k,g.videos]))")
        require(set(videos)==set(CASES) and p.locator("#choose button").count()==4,"Missing scene")
        for key,modes in videos.items():
            require("native" in modes and all(set(v)==set(CAM) for v in modes.values()),"Incomplete triplet "+key)
        require(p.locator("#cases tbody tr").count()==22,"Missing tests")
        for width in WIDTHS:
            p.set_viewport_size({"width":width,"height":1000})
            for idx,key in enumerate(CASES):
                p.locator("#choose button").nth(idx).click()
                wait_frame(p)
                for mode,index in mode_buttons(p,videos[key]).items():
                    print(width,key,mode,flush=True)
                    start=len(checks)
                    exercise(p,key,mode,width,index,checks)
                    runs.append(dict(width=width,case=key,mode=mode,states=len(checks)-start))
                p.locator("#filters button").nth((idx+1)%4).click()
                require(p.locator("#cases tbody tr").count()==[15,4,3,22][idx],"Filter")
        browser.close()
    require(not errs,str(errs))
    require(all(sha(BASE/f)==hashes[f] for f in assets if f!="full_data.js"),"Page updated during test")
    latest=json.loads((BASE/"full_data.js").read_text("utf8").split("=",1)[1].strip().rstrip(";"))
    require({k:g["videos"] for k,g in latest["groups"].items()}==videos,"Playback catalog changed during test")
    result=dict(verified=True,chrome=True,default_file_mode=list(CASES),errors=errs,checks=checks,runs=runs,files=hashes,
                columns=["width","case_index","raw","canvas_samples","mode","native_open"],cases=CASES)
    if save:
        write(META/"tri_full_browser.json",json.dumps(result,separators=(",",":")).encode())
    print(len(runs),"mode/width tests,",len(checks),"synchronized states, media clocks, filters and playback OK")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-write",action="store_true")
    run(save=not parser.parse_args().no_write)
