"""Offline checks for the SUMO traffic viewer and its JupyterLab embed.

Uses Chromium and CJK fonts provisioned by the sibling R12 job, read-only.
No event listeners or debugging sockets are exposed outside these child processes.
"""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"
REPORT = ROOT / "reports"
RUNTIME = ROOT.parent / "scene065_traffic_r12_20261215" / ".tools"
CHROME = RUNTIME / "chromium"
FONT = RUNTIME / "fonts/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
CHROME_SHA = "78af8b346e62fd075f14f898754c867a217302095cac0efb5560f9307aff3121"
FONT_SHA = "79c18ebe7b811951e8311bad7103ebeae8c337ed9988ea69e8a78a66cfe029b9"
NOTEBOOK = REPORT / "查看回放.ipynb"


def ensure(flag, msg):
    if not flag:
        raise AssertionError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def runtime_check():
    for path, expected in ((CHROME, CHROME_SHA), (FONT, FONT_SHA)):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        ensure(h.hexdigest() == expected, "Unexpected verification runtime: " + path.name)


def environment(tmp):
    config = tmp / "fonts.conf"
    config.write_text(
        f"""<?xml version="1.0"?>
<fontconfig>
  <dir>/usr/share/fonts/truetype/dejavu</dir>
  <dir>{FONT.parent}</dir>
  <cachedir>{tmp}/fontcache</cachedir>
</fontconfig>""",
        encoding="utf8",
    )
    return {
        **os.environ,
        "HOME": str(tmp),
        "XDG_CACHE_HOME": str(tmp),
        "XDG_CONFIG_HOME": str(tmp),
        "XDG_RUNTIME_DIR": str(tmp),
        "JUPYTER_RUNTIME_DIR": str(tmp),
        "IPYTHONDIR": str(tmp / "ipython"),
        "FONTCONFIG_FILE": str(config),
        "TMPDIR": str(tmp),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


class Browser:
    def __init__(self, tmp):
        self.tmp = tmp
        self.data = b""
        self.seq = 0
        self.errors = []
        self.external = []
        self.sid = ""
        self.contexts = {}
        self.log = (tmp / "cdp.log").open("w")
        rd, self.to_chrome = os.pipe()
        self.from_chrome, wr = os.pipe()

        def child_fds():
            os.dup2(rd, 3)
            os.dup2(wr, 4)
            os.set_inheritable(3, True)
            os.set_inheritable(4, True)

        try:
            self.proc = subprocess.Popen(
                [
                    str(CHROME),
                    "--remote-debugging-pipe",
                    "--headless",
                    "--disable-gpu",
                    "--disable-gpu-compositing",
                    "--disable-dev-shm-usage",
                    "--disable-software-rasterizer",
                    "--disable-extensions",
                    "--disable-sync",
                    "--disable-background-networking",
                    "--no-sandbox",
                    "--no-zygote",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--host-resolver-rules=MAP * ~NOTFOUND",
                    "--lang=zh-CN",
                    "--user-data-dir=" + str(tmp / "profile"),
                    "about:blank",
                ],
                close_fds=False,
                preexec_fn=child_fds,
                env=environment(tmp),
                stdout=self.log,
                stderr=self.log,
                stdin=subprocess.DEVNULL,
            )
        finally:
            os.close(rd)
            os.close(wr)

    def __enter__(self):
        self.version = self.command("Browser.getVersion")["product"]
        targets = self.command("Target.getTargets")["targetInfos"]
        tid = next((t["targetId"] for t in targets if t["type"] == "page"), None)
        tid = tid or self.command("Target.createTarget", url="about:blank")["targetId"]
        self.sid = self.command("Target.attachToTarget", targetId=tid, flatten=True)["sessionId"]
        for feature in ("Page.enable", "Runtime.enable", "Network.enable"):
            self.command(feature)
        return self

    def __exit__(self, *args):
        if self.proc.poll() is None:
            try:
                self.command("Browser.close", root=True)
            except (BrokenPipeError, OSError, RuntimeError):
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)
        os.close(self.to_chrome)
        os.close(self.from_chrome)
        self.log.close()
        if args[0]:
            print((self.tmp / "cdp.log").read_text()[-500:], file=sys.stderr)

    def command(self, method, root=False, **params):
        self.seq += 1
        cmd = {"method": method, "id": self.seq, "params": params}
        if self.sid and not root:
            cmd["sessionId"] = self.sid
        raw = json.dumps(cmd).encode() + b"\x00"
        while raw:
            raw = raw[os.write(self.to_chrome, raw) :]
        limit = time.monotonic() + 30
        while True:
            while b"\x00" not in self.data:
                ensure(
                    select.select([self.from_chrome], [], [], max(0, limit - time.monotonic()))[0],
                    "Timeout on " + method,
                )
                chunk = os.read(self.from_chrome, 131072)
                if not chunk:
                    raise RuntimeError((self.tmp / "cdp.log").read_text()[-1000:])
                self.data += chunk
            data, self.data = self.data.split(b"\0", 1)
            msg = json.loads(data)
            if msg.get("id") == self.seq:
                ensure("error" not in msg, str(msg.get("error")))
                return msg.get("result", {})
            event = msg.get("method")
            p = msg.get("params", {})
            if event == "Runtime.exceptionThrown":
                error = p["exceptionDetails"]
                self.errors.append(error.get("exception", {}).get("description", error["text"])[:300])
            elif event == "Runtime.consoleAPICalled" and p.get("type") == "error":
                self.errors.append(str(p["args"])[:300])
            elif event == "Network.requestWillBeSent":
                url = p["request"]["url"]
                if url.startswith(("http:", "https:", "ws:", "wss:")):
                    self.external.append(url[:80])
            elif event == "Runtime.executionContextsCleared":
                self.contexts.clear()
            elif event == "Runtime.executionContextDestroyed":
                self.contexts.pop(p.get("executionContextId"), None)
            elif event == "Runtime.executionContextCreated":
                ctx = p["context"]
                self.contexts[ctx["id"]] = ctx.get("auxData", {}).get("frameId")

    def js(self, code, ctx=None):
        extra = {} if ctx is None else {"contextId": ctx}
        out = self.command(
            "Runtime.evaluate", expression=code, returnByValue=True, awaitPromise=True, **extra
        )
        if "exceptionDetails" in out:
            err = out["exceptionDetails"]
            raise AssertionError(err.get("exception", {}).get("description", err["text"])[:500])
        return out["result"].get("value")

    def viewport(self, width, height):
        self.command(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )

    def wait(self, code, ctx=None):
        start = time.monotonic()
        while not self.js(code, ctx):
            ensure(time.monotonic() - start < 12, "Failed waiting for " + code + " " + str(self.errors))
            time.sleep(0.08)

    def press(self, x, y):
        for action in ("mousePressed", "mouseReleased"):
            self.command("Input.dispatchMouseEvent", type=action, x=x, y=y, button="left", clickCount=1)

    def click(self, selector):
        x, y = self.js(
            """(() => {
            const el=document.querySelector(%s)
            el.scrollIntoView({block:'center',behavior:'instant'})
            const r=el.getBoundingClientRect()
            return [r.x+r.width/2,r.y+r.height/2]
        })()"""
            % json.dumps(selector)
        )
        self.press(x, y)

    def screenshot(self, name):
        data = self.command("Page.captureScreenshot", format="png", captureBeyondViewport=False)["data"]
        (TOOLS / name).write_bytes(base64.b64decode(data))


class EmbedParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.docs = []

    def handle_starttag(self, tag, attrs):
        if tag == "iframe":
            attrs = dict(attrs)
            ensure(attrs.get("sandbox") == "allow-scripts", "sandbox permissions")
            self.docs.append(attrs["srcdoc"])


def notebook_html(tmp, cwd):
    """Execute cells in memory. Keep the delivered notebook free of stored HTML."""
    import nbformat
    from nbclient import NotebookClient

    n = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(n)
    ensure(not any(c.get("outputs") for c in n.cells), "Notebook must not retain prior outputs")
    env = environment(tmp)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    client = NotebookClient(n, timeout=45, kernel_name="python3")
    executed = client.execute(cwd=str(cwd), env=env)
    (html,) = [
        x.data["text/html"]
        for c in executed.cells
        for x in c.get("outputs", [])
        if "text/html" in x.get("data", {})
    ]
    parser = EmbedParser()
    parser.feed(html)
    ensure(
        parser.docs == [(cwd / "index.html").read_text(encoding="utf8")], "Notebook differs from HTML"
    )
    out = tmp / "frame.html"
    out.write_text("<!doctype html><meta charset=utf-8>" + html, encoding="utf8")
    return out


def test_embed(browser, path):
    browser.viewport(1200, 980)
    browser.command("Page.navigate", url=path.as_uri())
    browser.wait('document.querySelector("iframe") && document.readyState==="complete"')
    tree = browser.command("Page.getFrameTree")["frameTree"]
    (frame,) = tree["childFrames"]
    fid = frame["frame"]["id"]
    ctx = next(ctx for ctx, k in browser.contexts.items() if k == fid)
    browser.wait('window.viewer?.inspect && document.readyState==="complete"', ctx)
    check = browser.js(
        """(() => {
        const read=()=>viewer.inspect().index
        document.querySelector('#reset').click()
        const zero=read()
        document.querySelector('#next').click()
        const cs=Array.from(document.querySelectorAll('canvas'))
        return {start:zero,next:read(),canvases:cs.length,
                visible:cs.every(c=>c.width>0&&c.height>0),
                width:innerWidth,scrollWidth:document.documentElement.scrollWidth}
    })()""",
        ctx,
    )
    ensure(
        check["start"] == 0
        and check["next"] == 1
        and check["visible"]
        and check["canvases"] == 6
        and check["scrollWidth"] <= check["width"] + 1,
        check,
    )
    return check


def verify_source(run, html):
    src = (run / "viewer.json").read_bytes()
    data = json.loads(src)
    summary = json.loads((run / "summary.json").read_bytes())
    ensure(digest(src) == summary["viewer_sha256"], "Viewer source digest mismatch")
    page = html.read_text(encoding="utf8")
    ensure(f'<meta name="source-sha256" content="{digest(src)}">' in page, "HTML refers to a stale run")
    embedded = page.split('<script id="payload" type="application/json">', 1)[1].split("</script>", 1)[
        0
    ]
    ensure(json.loads(embedded) == data, "Source payload altered")
    all_cases = data["cases"]
    ids = [c["id"] for c in all_cases]
    ensure(len(ids) == len(set(ids)) and set(ids) == set(summary["cases"]), "Case inventory mismatch")
    ensure(len(ids) >= 2, "Need a paired comparison")
    ensure(data["presets"], "Missing A/B presets")
    for preset in data["presets"]:
        ensure(preset["left"] in ids and preset["right"] in ids, "Unknown preset case")
    for case in all_cases:
        name = case["id"]
        actors = set(case["actors"])
        ensure(3 <= len(actors) <= 5 and len(actors) == len(case["actors"]), "Roster size " + name)
        ensure({"ego", "a9"} <= actors <= {"a20", "a9", "a3", "ego", "a0"}, "Unknown actor " + name)
        frames = case["frames"]
        ensure(all(set(f["cars"]) == actors for f in frames), "Agent lost " + name)
        ensure(frames[0]["t"] == 0 and all(a["t"] < b["t"] for a, b in zip(frames, frames[1:])),
               "Non-monotonic clock " + name)
        for f in frames:
            for car in f["cars"].values():
                ensure(all(math.isfinite(car[k]) for k in ("x","y","v","a","vLat","yaw","length","width")),
                       "Invalid pose or motion " + name)
                ensure(car["length"] > 0 and car["width"] > 0, "Invalid body size " + name)
                ensure(car["gap"] is None or math.isfinite(car["gap"]), "Invalid gap " + name)
                ensure(not car["lead"] or car["lead"] in actors, "Missing leader " + name)
        trace = (run / (name + ".json")).read_bytes()
        ensure(digest(trace) == summary["cases"][name]["sha256"], "Trace digest mismatch " + name)
        full = json.loads(trace)
        ensure(all(full[k] == case[k] for k in case), "Case drift " + name)
    return dict(
        run=run.name,
        viewer_sha256=digest(src),
        page_sha256=digest(page.encode("utf8")),
        notebook_sha256=digest(NOTEBOOK.read_bytes()),
        cases=len(data["cases"]),
        states=sum(len(c["frames"]) for c in data["cases"]),
        events=sum(len(c["events"]) for c in data["cases"]),
        road_lines=len(data["lines"]),
        presets=len(data["presets"]),
        roster_sizes=sorted(set(len(c["actors"]) for c in all_cases)),
    )


# Interact only via the public controls. Compare the selected view with the
# embedded source verified byte-for-byte against the simulator's trace above.
VALIDATOR = r"""(() => {
 const el=id=>document.getElementById(id)
 const data=JSON.parse(el('payload').textContent)
 const byId=new Map(data.cases.map(c=>[c.id,c]))
 const close=(x,y)=>Math.abs(x-y)<1e-6
 const require=(test,text)=>{if(!test)throw new Error(text)}
 const pick=(key,value,kind='change')=>{
   const v=el(key)
   v.value=String(value)
   require(v.value===String(value),'missing option '+key+'='+value)
   v.dispatchEvent(new Event(kind,{bubbles:true}))
 }
 const sides=['A','B']
 const ids=()=>sides.map(s=>el('case'+s).value)
 const at=(rec,t)=>t>rec.frames.at(-1).t+1e-8?null:rec.frames.findLast(f=>f.t<=t+1e-8)
 const stats={cases:0,paired_cursors:0,metrics:0,events:0,actors:0,presets:0,phase_checks:0,signal_checks:0,scrubbed_frames:0,box_checks:0,body_picks:0,curve_samples:0,roster_rows:0,roster_picks:0,leader_checks:0,stopped_sides:0,map_checks:0,trace_samples:0,missing_actors:0,gap_segments:0,curve_empty:0}
 // Observe browser paint calls on the two maps. Only centred, filled, rotated
 // rectangles represent the car body (history, selection and labels are excluded).
 const proto=CanvasRenderingContext2D.prototype
 const paints={bevA:[],bevB:[]},pending=new WeakMap(),charts={}
 const chartKey={plotV:'v',plotA:'a',plotF:'gap',plotR:'vLat'}
 const ink=['#76c7ff','#ffb36e']
 const roadPaths={},roadLines={}
 for(const method of ['clearRect','beginPath','roundRect','fill','fillText','moveTo','lineTo','stroke','arc']){
   const native=proto[method]
   proto[method]=function(...args){
     const id=this.canvas.id
     if(paints[id]){
       if(method==='clearRect'){paints[id]=[];roadLines[id]=[]}
       if(method==='beginPath'){pending.delete(this);roadPaths[id]=[]}
       if(method==='roundRect'){
          const [x,y,l,w]=args
          if(x<0&&y<0&&close(x*2,-l)&&close(y*2,-w))pending.set(this,{l,w,m:this.getTransform()})
       }
       if(method==='fill'&&pending.has(this))paints[id].push(pending.get(this))
       if(method==='moveTo'||method==='lineTo')roadPaths[id].push(args)
       if(method==='stroke'&&roadPaths[id].length>1)roadLines[id].push(roadPaths[id])
     }
     if(chartKey[id]){
       if(method==='clearRect')charts[id]={x:[],y:[],lines:[[],[]],dots:[[],[]],line:[],dot:null}
       const plot=charts[id]
       if(method==='beginPath'){plot.line=[];plot.dot=null}
       if(method==='moveTo'||method==='lineTo')plot.line.push(args)
       if(method==='arc')plot.dot=args
       if(method==='stroke'&&ink.includes(this.strokeStyle))plot.lines[ink.indexOf(this.strokeStyle)].push(plot.line)
       if(method==='fill'&&plot.dot&&ink.includes(this.fillStyle))plot.dots[ink.indexOf(this.fillStyle)].push(plot.dot)
       if(method==='fillText'){
         const [text,x,y]=args
         if(this.textAlign==='right')plot.y.push([parseFloat(text),y])
         if(this.textAlign==='center'&&Number.isFinite(parseFloat(text)))plot.x.push([parseFloat(text),x])
       }
     }
     return native.apply(this,args)
   }
 }
 // Recover the coordinate transform from rendered tick labels independently
 // of the viewer. Every plotted segment must match the recorded points.
 const checkCurves=()=>{
   const axis=(ticks,value)=>{
     require(ticks.length>1,'missing axis ticks')
     const [lo,a]=ticks[0],[hi,b]=ticks.at(-1)
     return a+(value-lo)*(b-a)/(hi-lo)
   }
   const actor=el('pick').value
   for(const [id,key] of Object.entries(chartKey)){
     const plot=charts[id]
     ids().forEach((name,j)=>{
       const lines=plot.lines[j],samples=byId.get(name).frames
       const segments=[]
       let previous=null,segment
       for(const f of samples){
         const c=f.cars[actor]
         if(!Number.isFinite(c?.[key])){previous=null;continue}
         if(!previous||(key==='gap'&&previous.lead!==c.lead)){
           segment=[];segments.push(segment)
         }
         segment.push([f.t,c[key]])
         previous=c
       }
       const expected=segments.filter(segment=>segment.length>1)
       const message=id+' '+name+' '+actor
       if(!segments.length)stats.curve_empty++
       if(key==='gap')stats.gap_segments+=segments.length
       require(lines.length===expected.length,'curve count '+message+' '+lines.length+' vs '+expected.length)
       const point=([x,y],[t,v])=>close(x,axis(plot.x,t))&&close(y,axis(plot.y,v))
       for(const [n,seg] of expected.entries()){
         const line=lines[n]
         require(line.length===seg.length,'sample count '+message)
         for(const [i,p] of seg.entries()){
           require(point(line[i],p),'curve '+message+' '+p[0])
           stats.curve_samples++
         }
       }
       for(const seg of segments.filter(seg=>seg.length===1)){
         require(plot.dots[j].some(dot=>point(dot,seg[0])),'single point '+message)
         stats.curve_samples++
       }
     })
   }
 }
 const bodyPoint=(s,actor)=>{
   const map=el('bev'+s),rec=byId.get(el('case'+s).value)
   const {m}=paints[map.id][rec.actors.indexOf(actor)]
   map.scrollIntoView({block:'center',behavior:'instant'})
   const r=map.getBoundingClientRect()
   return [r.left+m.e,r.top+m.f]
 }
 const verifyBoxes=(s,c,f,camera)=>{
   const bodies=paints['bev'+s]
   require(bodies.length===(f?c.actors.length:0),'box count '+s+' '+c.id)
   for(const [i,b] of bodies.entries()){
     const name=c.actors[i],car=f.cars[name],k=b.l/car.length
     const {a,b:sin,c:neg,d,e:x,f:y}=b.m
     require(k>0&&close(b.w/k,car.width),'vehicle width '+name)
     require(close(a,Math.cos(car.yaw))&&close(d,a)&&close(sin,-Math.sin(car.yaw))&&close(sin,-neg),'heading '+name)
     const ox=x-k*car.x,oy=y+k*car.y
     if(camera.k===undefined)Object.assign(camera,{ox,oy,k})
     require(close(camera.k,k)&&Math.abs(ox-camera.ox)<.001&&Math.abs(oy-camera.oy)<.001,'misplaced car '+s+' '+name+' '+f.t)
     const map=el('bev'+s)
     const dx=(Math.abs(a)*b.l+Math.abs(neg)*b.w)/2,dy=(Math.abs(sin)*b.l+Math.abs(d)*b.w)/2
     require(x>=dx&&x<=map.width-dx&&y>=dy&&y<=map.height-dy,'car clipped '+s+' '+name)
     stats.box_checks++
   }
   if(f){
     const paths=roadLines['bev'+s]
     for(const line of data.lines.filter(l=>['route','source'].includes(l.kind))){
       const {k,ox,oy}=camera
       const found=paths.some(path=>path.length===line.points.length&&line.points.every(([x,y],i)=>
          Math.abs(path[i][0]-(ox+x*k))<.001&&Math.abs(path[i][1]-(oy-y*k))<.001))
       require(found,'map line misaligned '+s+' '+line.kind)
       stats.map_checks++
     }
     // A trail ends at the displayed pose and never exposes a future sample.
     if(el('trace').checked){
       const history=c.frames.filter(p=>p.t<=f.t)
       const {k,ox,oy}=camera
       for(const name of c.actors){
         if(Math.abs(f.cars[name].x-history[0].cars[name].x)<.02)continue
         const found=paths.some(path=>path.length===history.length&&history.every((p,i)=>{
           const {x,y}=p.cars[name]
           return Math.abs(path[i][0]-(ox+x*k))<.001&&Math.abs(path[i][1]-(oy-y*k))<.001
         }))
         require(found,'history mismatch '+s+' '+c.id+' '+name+' '+f.t)
         stats.trace_samples+=history.length
       }
     }
   }
 }
 const readMetric=(actual,expected,label)=>{
   if(!Number.isFinite(expected)){
     require(actual==='—',label+' unavailable, displayed '+actual)
   }else{
     require(Math.abs(Number(actual)-expected)<=.00500001,label+' displayed '+actual+' expected '+expected)
   }
   stats.metrics++
 }
 const checkRoster=(s,c,f)=>{
   if(!el('roster').open)return
   const rows=Array.from(el('roster'+s).querySelectorAll('tbody tr[data-actor]'))
   require(rows.length===(f?c.actors.length:0),'roster size '+c.id+' '+s)
   if(!f)return
   for(const name of c.actors){
     const row=rows.find(n=>n.dataset.actor===name)
     require(row,'roster missing '+c.id+' '+name)
     const obj=f.cars[name]
     for(const k of ['source','lane','lead','gap','v','a']){
       require(row.dataset[k]===String(obj[k]??''),'roster '+s+' '+name+' '+k+' '+row.dataset[k]+' vs '+obj[k])
     }
     require(row.dataset.selected===String(name===el('pick').value),'roster highlight '+name)
     const cols=Array.from(row.cells,cell=>cell.textContent)
     require(cols.length===7,'roster column count')
     for(const [i,v] of [name,obj.source,obj.lane,obj.lead??'—'].entries()){
       require(cols[i]===String(v),'roster cell '+s+' '+name+' '+i+' '+cols[i]+' vs '+v)
     }
     for(const [i,k] of ['gap','v','a'].entries())readMetric(cols[i+4],obj[k],s+' '+name+' '+k)
     stats.roster_rows++
   }
 }
 const check=(i=null)=>{
   const v=viewer.inspect(), pos=+el('seek').value
   const cc=ids().map(key=>byId.get(key))
   const grid=Array.from(new Set(cc.flatMap(c=>c.frames.map(f=>f.t)))).sort((a,b)=>a-b)
   require(v.index===pos&&grid.length===1+Number(el('seek').max),'seek position or maximum')
   require(i===null||pos===i,'wrong cursor '+pos+' vs '+i)
   require(close(v.t,grid[pos])&&Math.abs(parseFloat(el('time').textContent)-v.t)<.00051,'clock drift')
   require(v.car===el('pick').value,'actor selection')
   const camera={}
   for(let j=0;j<sides.length;j++){
     const s=sides[j], c=cc[j],f=at(c,v.t)
     require(JSON.stringify(f)===JSON.stringify(v[s]),'wrong state '+s+' '+c.id+' '+v.t)
     verifyBoxes(s,c,f,camera)
     checkRoster(s,c,f)
     const car=f?.cars[v.car],leader=!f?'已终止':!car?'未在场':car.lead??'无'
     const label=el('leader'+s).textContent.trim().split(/\s+/)
     require(label[0]===s&&label.slice(1).join(' ')===leader,'leader display '+s+' '+v.car+' '+v.t)
     stats.leader_checks++
     require(parseInt(el('count'+s).textContent)===c.actors.length,'vehicle count '+s)
     if(!f) {
       require(el('state'+s).textContent&&el('signal'+s).hidden,'terminated branch '+s)
       stats.stopped_sides++
     } else if(!f.cars.a3)require(el('signal'+s).hidden,'signal without a3')
     readMetric(el('vel'+s).textContent,f?.cars.ego.v,s+' ego v')
     readMetric(el('front'+s).textContent,f?.cars.a3?f.front:f?.cars.ego.gap,s+' front')
     readMetric(el('rear'+s).textContent,f?.cars.a3?f.rear:f?.cars.a0?.gap,s+' rear')
     if(f){
       if(f.cars.a3){
         require(el('signal'+s).dataset.on===String(!!f.signal),s+' direction indicator mismatch')
         stats.signal_checks++
       }
       if(!f.cars[v.car])stats.missing_actors++
       for(const [id,key] of [['phase','phase'],['egoMode','ego_mode']]){
         const m=el(id+s)
         require((m.dataset.value??m.textContent)===String(f[key]),s+' '+key+' '+m.textContent+' vs '+f[key])
         stats.phase_checks++
       }
     }
     for(const key of Object.values(chartKey)){
       const label=document.querySelector('[data-key="'+key+'"] .plot-label .'+s).textContent
       require(label.startsWith(s+' '),'plot legend '+label)
       const expected=f?.cars[v.car]?.[key]
       readMetric(label.slice(2),expected,s+':'+v.car+' '+key)
     }
   }
   stats.paired_cursors++
   return pos
 }
 const jump=i=>{pick('seek',i,'input');check(i)}
 const pixels=()=>{
   const out={}
   for(const id of ['bevA','bevB','plotV','plotA','plotF','plotR']){
     const c=el(id),n=c.getBoundingClientRect()
     require(n.width>90&&n.height>40&&n.left>=-1&&n.right<=innerWidth+1,'canvas layout '+id)
     const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data
     let hash=2166136261, colors=new Set()
     for(let p=0;p<pixels.length;p+=16){
       const k=(pixels[p]<<16)+(pixels[p+1]<<8)+pixels[p+2]
       colors.add(k)
       hash=Math.imul(hash^k,16777619)
     }
     require(colors.size>8,'blank plot '+id)
     out[id]=hash>>>0
   }
   return out
 }
 const runCase=(k,allEvents)=>{
   const c=data.cases[k],side=sides[k%2]
   pick('case'+side,c.id)
   const choices=[...new Set(ids().flatMap(id=>byId.get(id).actors))].sort().join(',')
   require([...el('pick').options].map(o=>o.value).sort().join(',')===choices,'actor picker '+c.id)
   const max=+el('seek').max
   const times=[...new Set(ids().flatMap(id=>byId.get(id).frames.map(f=>f.t)))].sort((a,b)=>a-b)
   const points=allEvents?c.frames:c.frames.filter((f,i)=>i%10===0||i===c.frames.length-1)
   for(const f of points){jump(times.indexOf(f.t));stats.scrubbed_frames++}
   jump(Math.floor(.55*max))
   for(const a of c.actors){pick('pick',a);check();checkCurves();stats.actors++}
   jump(0)
   const target=el('roster'+side).querySelector('tbody tr[data-selected="false"]')
   require(target,'missing roster target')
   target.click()
   check(0)
   require(el('pick').value===target.dataset.actor,'row selection failed')
   stats.roster_picks++
   const buttons=Array.from(el('events'+side).querySelectorAll('button'))
   const expected=[...c.events].sort((a,b)=>a.t-b.t)
   require(buttons.length===expected.length,'event count '+c.id)
   for(const [idx,e] of expected.entries()){
     const btn=buttons[idx]
     require(close(+btn.dataset.time,e.t)&&btn.querySelector('b').textContent===e.kind&&
       btn.querySelector('span').textContent===(e.actor||''),'missing event '+JSON.stringify(e))
     require((btn.querySelector('small')?.textContent||'')===(e.detail||''),'event detail '+JSON.stringify(e))
     require(Math.abs(parseFloat(btn.querySelector('time').textContent)-e.t)<=.00051,'event time label '+e.kind)
     if(allEvents||e===expected[0]||e===expected.at(-1)){
        btn.click()
        check(+btn.dataset.step)
        require(Math.abs(viewer.inspect().t-e.t)<.001,'event time '+e.kind)
        stats.events++
     }
   }
   stats.cases++
   return stats
 }
 for(const side of sides){
   require([...el('case'+side).options].length===data.cases.length,'selector '+side)
 }
 const presets=()=>{
   const byEnd=data.cases.slice().sort((a,b)=>a.frames.at(-1).t-b.frames.at(-1).t)
   if(byEnd[0].frames.at(-1).t<byEnd.at(-1).frames.at(-1).t){
     pick('caseA',byEnd[0].id);pick('caseB',byEnd.at(-1).id)
     jump(+el('seek').max)
     require(!viewer.inspect().A&&!!viewer.inspect().B,'shorter playback must stop')
   }
   const buttons=[...document.querySelectorAll('#presets button')]
   require(buttons.length===data.presets.length,'preset count')
   for(const [i,b] of buttons.entries()){
     b.click();check();stats.presets++
     const p=data.presets[i]
     require(b.textContent===p.label&&ids().join(',')===[p.left,p.right].join(','),'preset identity '+p.label)
     require(el('pick').value===p.actor&&Math.abs(viewer.inspect().t-p.t)<.051,'preset focus '+p.label)
     require(b.getAttribute('aria-pressed')==='true','preset not active')
   }
   require(stats.presets>0,'no presets')
   return stats
 }
 window.audit={stats,check,pixels,jump,ids,runCase,presets,pick,bodyPoint,actors:s=>byId.get(el('case'+s).value).actors}
 pick('seek',el('seek').value,'input')
 return check()
})()"""


def test_layout(browser, width, height, html, count):
    browser.viewport(width, height)
    page = browser.command("Page.navigate", url=html.as_uri())
    ensure("errorText" not in page, page.get("errorText"))
    browser.wait('typeof viewer!=="undefined"&&viewer.inspect&&document.readyState==="complete"')
    js = browser.js
    js(
        "document.fonts.ready.then(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true)))))"
    )
    layout = js(
        """({width:innerWidth,height:innerHeight,contentWidth:document.documentElement.scrollWidth,
                  contentHeight:document.documentElement.scrollHeight})"""
    )
    ensure(layout["contentWidth"] <= layout["width"] + 1, "Overflow " + str(layout))
    js(VALIDATOR)
    browser.screenshot("viewer-" + str(width) + ".png")
    ensure(js("!document.getElementById('roster').open"), "Roster panel should start collapsed")
    browser.click("#roster summary")
    browser.wait("document.querySelector('#rosterA tbody tr') && document.getElementById('roster').open")
    js("audit.check()")
    ensure(js("document.documentElement.scrollWidth<=innerWidth+1"), "Roster layout overflow")
    first = js("audit.ids()")
    ensure(len(set(first)) == 2, "Expected two different default cases")
    ensure(js("document.querySelector('#follow').checked"), "Follow is off at startup")
    js('audit.pick("pick", "ego");audit.check()')
    initial = js("audit.pixels()")
    for toggle in ("trace", "gaps"):
        browser.click("#" + toggle)
        changed = js("audit.pixels()")
        ensure(all(initial[k] != changed[k] for k in ("bevA", "bevB")), "Overlay failed " + toggle)
        browser.click("#" + toggle)
        js("audit.check()")
    for side in ("A", "B"):
        for actor in js("audit.actors('%s')" % side):
            browser.press(*js("audit.bodyPoint('%s','%s')" % (side, actor)))
            ensure(js("viewer.inspect().car") == actor, "Click on " + side + " " + actor)
            js("audit.check();audit.stats.body_picks++")
    browser.click("#follow")
    ensure(not js("document.querySelector('#follow').checked"), "Follow toggle failed")
    wider = js("audit.pixels()")
    ensure(all(initial[k] != wider[k] for k in ("bevA", "bevB")), "Full extent failed")
    browser.click("#follow")
    ensure(js("document.querySelector('#follow').checked"), "Cannot restore follow mode")
    js("audit.check()")
    browser.click("#swap")
    ensure(js("audit.ids()") == first[::-1], "Swap failed")
    browser.click("#reset")
    js("audit.check(0)")
    browser.click("#next")
    js("audit.check(1)")
    browser.click("#prev")
    js("audit.check(0)")
    js('audit.pick("pick", "ego");audit.check()')
    start = js("audit.pixels()")
    # Use actual mouse input to scrub both screens simultaneously.
    x, y, w = js(
        """(() => {const s=document.getElementById('seek');
       s.scrollIntoView({block:'center',behavior:'instant'});
       const r=s.getBoundingClientRect();return [r.left,r.top+r.height/2,r.width]})()"""
    )
    for act, ratio in [
        ("mousePressed", 0.15),
        ("mouseMoved", 0.4),
        ("mouseMoved", 0.61),
        ("mouseReleased", 0.61),
    ]:
        browser.command(
            "Input.dispatchMouseEvent",
            type=act,
            x=x + ratio * w,
            y=y,
            button="left",
            buttons=0 if act == "mouseReleased" else 1,
            clickCount=1,
        )
    cursor = js('audit.check() / Number(document.getElementById("seek").max)')
    ensure(0.55 < cursor < 0.7, "Physical slider drag " + str(cursor))
    later = js("audit.pixels()")
    ensure(all(start[k] != later[k] for k in start), "One or more canvases did not change")
    js('audit.pick("speed", "2");audit.jump(20)')
    browser.click("#play")
    browser.wait("viewer.inspect().index>21")
    browser.click("#play")
    paused = js("audit.check()")
    time.sleep(0.15)
    js("audit.check(" + str(paused) + ")")
    for chart in ("plotV", "plotA", "plotF", "plotR"):
        js("audit.jump(0)")
        browser.click("#" + chart)
        ratio = js('audit.check() / Number(document.getElementById("seek").max)')
        ensure(0.32 < ratio < 0.57, "Chart click failed " + chart)
    for k in range(count):
        js("audit.runCase(" + str(k) + "," + str(width == 1440).lower() + ")")
    layout.update(js("audit.presets()"))
    ensure(not browser.errors and not browser.external, (browser.errors, browser.external))
    print(layout, flush=True)
    return layout


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Remote run directory with viewer.json and summary.json")
    p.add_argument("--receipt", type=Path, default=REPORT / "browser_check.json")
    opts = p.parse_args()
    html = REPORT / "index.html"
    receipt = verify_source(opts.run, html)
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, [14, 15] if {14, 15} <= set(cpus) else cpus[:2])
    TOOLS.mkdir(exist_ok=True)
    runtime_check()
    receipt["runtime"] = dict(chromium_sha256=CHROME_SHA, font_sha256=FONT_SHA)
    with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
        tmp = Path(temp)
        embed = notebook_html(tmp, REPORT)
        with Browser(tmp) as browser:
            receipt["browser"] = browser.version
            receipt["notebook_embed"] = test_embed(browser, embed)
            receipt["views"] = [
                test_layout(browser, w, h, html, receipt["cases"])
                for w, h in ((1440, 1050), (780, 1180), (375, 812))
            ]
            ensure(receipt["views"][0]["trace_samples"] > 0, "No motion traces checked")
            ensure(receipt["views"][0]["map_checks"] > 0, "Missing measured centreline")
            ensure(receipt["views"][0]["events"] == receipt["events"], "Incomplete event coverage")
            ensure(
                receipt["views"][0]["scrubbed_frames"] == receipt["states"], "Incomplete state coverage"
            )
            receipt.update(
                console_errors=browser.errors,
                external_requests=browser.external,
                interactions=[
                    "swap",
                    "scrub",
                    "step",
                    "play",
                    "pause",
                    "chart",
                    "presets",
                    "actor",
                    "events",
                    "follow",
                    "roster",
                    "roster_pick",
                    "map",
                    "history",
                    "body_pick",
                    "trace",
                    "gaps",
                ],
            )
    ensure(receipt["page_sha256"] == digest(html.read_bytes()), "Page changed during QA")
    ensure(receipt["notebook_sha256"] == digest(NOTEBOOK.read_bytes()), "Notebook changed during QA")
    for layout in receipt["views"]:
        path = TOOLS / ("viewer-" + str(layout["width"]) + ".png")
        layout["screenshot_sha256"] = digest(path.read_bytes())
    receipt["passed"] = True
    opts.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print("Browser and notebook checks passed", flush=True)


if __name__ == "__main__":
    main()
