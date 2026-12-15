"""Build the offline left-camera short-input comparison, with optional verified media."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from PIL import Image


GPU = Path(__file__).resolve().parents[3] / "deliverables/research/scene065_edit_20261213/progressive/gpu"
ROLES = ("reference", "actual", "warp")
FRAMES = {"still": [39, 58, 77, 145], "clip": list(range(48, 65))}
REPEAT_LENGTH = {5:2, 9:3, 17:5, 33:9}
# Common lateral_assess.ROI window centres in the 832-wide left-front camera.
POLES = {54: 410, 55: 355, 56: 295, 57: 229, 58: 155, 59: 74}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_sampling(run, key):
    """Keep the four independent repeated frames separate from genuine neighbours."""
    independent = key == "still"
    require(run["group"] == key and run["independent"] is independent and run["frames"] == FRAMES[key]
            and run["steps"] == 12 and run["seed"] == 0 and run["short_temporal_grid"]
            and not run["full_run"] and not run["training"], "Wrong short-input contract")
    if independent:
        repeat = run.get("repeat")
        require(type(repeat) is int and repeat in REPEAT_LENGTH and run.get("control_valid") is True
                and type(run.get("selected_index")) is int and run["selected_index"] == repeat//2,
                "A valid original-camera control and the middle repeated frame are required")
        length = REPEAT_LENGTH[repeat]
        expected = {(role,i) for role in ROLES for i in FRAMES[key]}
    else:
        require(run.get("control_valid", True) is True and run.get("repeat",1) == 1,
                "Invalid sequence control or repeated sequence")
        length = 5
        expected = {(role,FRAMES[key][0]) for role in ROLES}
    if "control_mae" in run:
        require(len(run["control_mae"]) == len(FRAMES[key]) and all(
            0 <= value <= 35 for value in run["control_mae"]), "Invalid unedited image control")
    require(len(run["calls"]) == len(expected), "Wrong short-input call count")
    for call in run["calls"]:
        ids = call["ids"]
        require(ids and call["finite_steps"] == 12 and call["latent_length"] == length,
                "Bad short-input sampling length")
        if independent:
            require(len(ids) in (1,repeat) and all(i==ids[0] for i in ids), "Still used neighbouring frames")
        else:
            require(ids == FRAMES[key], "Expected all 17 consecutive camera times")
        pair = (call["role"], ids[0])
        require(pair in expected, "Wrong or duplicate short-input role/time")
        expected.remove(pair)
    return length


def group(base, key):
    frames = FRAMES[key]
    proof = base / "checks" / f"tri_quick_{key}.json"
    data = {"frames": frames, "shots": {}}
    if not proof.is_file():
        return data
    run = json.loads(proof.read_bytes())
    # The original one-latent raw image control also produced whole-frame noise.
    # Do not expose those predictions, scores or outcome as a geometric comparison.
    if key == "still" and run.get("run") == "quick02":
        data["invalid_proof"] = proof.relative_to(base).as_posix()
        return data
    require(run["group"] == key and run["frames"] == frames and run.get("verified", True) is True
            and run.get("camera", "front_left") == "front_left" and run.get("case", "right025") == "right025",
            "Incorrect short-input sequence or camera")
    data["latent_length"] = check_sampling(run,key)
    if key == "still":
        data.update(repeat=run["repeat"],selected_index=run["selected_index"])
        archive = base / "checks" / "tri_quick_quick02_still.json"
        if archive.is_file():
            data["invalid_proof"] = archive.relative_to(base).as_posix()
    require(len(run["shots"]) == len(frames) * len(ROLES), "Incomplete shot count")
    data["proof"] = proof.relative_to(base).as_posix()
    for name in ("steps", "seed", "direct_source_camera_offset_m"):
        if name in run:
            v = run[name]
            require(type(v) in (int, float) and math.isfinite(v), f"Bad {name}")
            data[name] = v
    if "direct_source_camera_offset_m" in data:
        require(data["direct_source_camera_offset_m"] == 0, "Expected original source camera")
    matrix = {raw:{} for raw in frames}
    paths = set()
    for shot in run["shots"]:
        raw, role, file = (shot[n] for n in ("raw", "role", "file"))
        p = PurePosixPath(file)
        require(type(raw) is int and raw in frames and role in ROLES and role not in matrix[raw]
                and all(c not in file for c in ("\\",":","?","#")) and ".." not in p.parts
                and p.parts[:2] == ("media", "quick") and p.as_posix() == file
                and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and file not in paths,
                "Invalid or duplicate short-input shot")
        paths.add(file)
        path = base / file
        matrix[raw][role] = None
        if not path.is_file():
            continue
        require(hashlib.sha256(path.read_bytes()).hexdigest() == shot["sha256"], f"Changed shot {file}")
        with Image.open(path) as image:
            require(image.size == (832,480) and image.mode in ("RGB","RGBA"), f"Wrong canvas {file}")
            image.load()
        matrix[raw][role] = file
    require(all(set(row) == set(ROLES) for row in matrix.values()), "Incomplete comparison")
    data["shots"] = {i:[row[role] for role in ROLES] for i,row in matrix.items() if all(row.values())}
    metrics = run.get("metrics", {})
    if metrics.get("stats") and metrics.get("rows"):
        require(metrics["group"] == key and metrics["camera"] == "front_left" and
                metrics["case"] == "right025" and metrics["checkpoint"] == run["checkpoint"] and
                [r["raw"] for r in metrics["rows"]] == frames, "Mismatched short-input metrics")
        digests = {(s["raw"],s["role"]):s["sha256"] for s in run["shots"]}
        require(all(r[role]["sha256"] == digests[r["raw"],role] for r in metrics["rows"]
                    for role in ROLES), "Wrong score-to-frame binding")
        data.update(screen=metrics["advance"],stats=metrics["stats"],reasons=metrics["reasons"])
    return data


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>左前视短输入对照 · Scene 065</title>
<style>
:root{--bg:#09111b;--fg:#ecf4ff;--sub:#9fb4c9;--line:#293d51;--panel:#111d2b;--teal:#6ce3ca;--warm:#ffc980;--mono:Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1690px;padding:26px clamp(14px,3vw,54px) 36px;margin:auto}
button,input{cursor:pointer;accent-color:var(--teal)}button{font:inherit;white-space:nowrap;color:inherit;background:#162639;padding:7px 14px;border-radius:8px;border:1px solid var(--line)}
button:hover{border-color:#597795}button[aria-pressed=true]{color:var(--teal);background:#123833;border-color:#438e82}
button:disabled{cursor:default;opacity:.45}a{color:var(--teal);text-decoration:none}a:hover{text-decoration:underline}
button:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
[hidden]{display:none!important}h1,h2,p{margin:0}h1{font-size:clamp(24px,2vw,32px)}h2{font-size:16px}
header,.line,.buttons,nav,.toolbar,.row-title,.panel{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.line,.toolbar,.row-title,.panel{justify-content:space-between}header{margin-bottom:18px}
nav{gap:18px;font-size:14px}.tag{color:var(--teal);letter-spacing:.14em;font:600 12px var(--mono)}
.panel,.toolbar{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 15px}
.panel{margin-top:10px}.buttons{gap:7px}.mini button{padding:5px 11px;font-size:14px}
.muted,small,footer{color:var(--sub);font-size:13px}.warning{color:var(--warm)}
#status{font:15px var(--mono);color:var(--teal)}#clock{white-space:nowrap;color:var(--teal);font:16px var(--mono)}
#seek{min-width:90px;flex:1;width:100%}#play{min-width:86px;color:var(--teal)}
#clip{display:block}#clip .line{flex-wrap:nowrap}#clips{margin-top:9px}
#evidence{margin:12px 2px 4px}#evidence a{white-space:nowrap}
#metrics{display:flex;flex-wrap:wrap;gap:4px 16px;padding:8px 12px;margin-top:10px;background:#101f2c;border-left:3px solid var(--teal);font-size:13px;color:var(--sub)}
#metrics b{color:var(--teal)}#metrics.rejected{border-color:var(--warm)}#metrics.rejected b{color:var(--warm)}
.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
#heads{position:sticky;top:0;background:var(--bg);z-index:2;padding:10px 0 6px}
#heads div{border-radius:8px;background:#142336;padding:8px 13px;border-top:2px solid var(--c)}
#heads b{color:var(--c);font-size:15px}#heads small{display:block}
.row-title{margin:7px 2px}.row-title h2{font:600 16px var(--mono);color:var(--fg)}
.row-title span{font-size:13px;color:var(--sub)}.row-title a{font-size:13px}
article{scroll-margin-top:92px;margin-bottom:15px}article.active .row-title h2{color:var(--teal)}
.view{position:relative;aspect-ratio:832/480;overflow:hidden;background:#101e2e;border:1px solid var(--line);border-radius:9px;min-width:0;display:grid;place-content:center;font-size:14px;color:var(--sub)}
.view img{display:block;position:absolute;width:var(--w,100%);height:auto;left:var(--x,0);top:var(--y,0);user-select:none;cursor:zoom-in}
.view.zoom img{cursor:zoom-out}.view a{position:absolute;top:5px;right:6px;color:#ecf4ff;background:#09111bbd;border-radius:5px;font-size:13px;padding:1px 7px}
.view a:hover{background:#123833;text-decoration:none}
#details{margin:15px 0}.flow{display:flex;align-items:center;gap:10px}.flow b{color:var(--teal)}
.flow div{flex:1;min-width:0;text-align:center;padding:12px 6px;font-size:14px;background:#142538;border-radius:8px;border:1px solid var(--line)}.flow small{display:block}
footer{margin-top:15px}#grid[aria-busy=true]{opacity:.65}
#invalid{margin-top:15px;padding:11px 14px;border:1px solid var(--line);border-radius:9px;color:var(--sub);font-size:14px}
#invalid summary{cursor:pointer}#invalid p{margin-top:7px}
@media(max-width:850px){.buttons{gap:5px}button,.mini button{padding:6px 10px;font-size:13px}
.toolbar,.panel{padding:10px}.cols{gap:6px}.flow{gap:6px}.flow div{font-size:13px}}
@media(max-width:580px){main{padding:16px 9px 24px}header{gap:5px;margin-bottom:10px}nav{font-size:13px}
.toolbar,.panel{gap:8px}.toolbar button,.mini button{padding:6px 9px}
#heads{padding:6px 0 3px}#heads div{padding:5px}#heads b{font-size:13px}#heads small{font-size:11px}
.cols{gap:4px}.view{font-size:12px;border-radius:6px}.view a{top:2px;right:2px;padding:0 4px;font-size:11px}
.row-title h2{font-size:14px}.row-title span,.row-title a{font-size:12px}.row-title{gap:4px}
#clip .line{display:grid;grid-template-columns:auto auto auto 1fr;gap:7px}#play{min-width:70px}
#seek{grid-column:1/-1;grid-row:2}#clock{justify-self:end;font-size:14px}
.flow{flex-direction:column;gap:3px}.flow div{width:100%;padding:6px}.flow b{transform:rotate(90deg);line-height:1}
}
</style></head>
<body><main>
<header><div><div class="tag">SCENE 065　 /　S1 35K　 /　左前视</div><h1>ReCam 短输入对照</h1></div>
<nav><a href="qwen.html">Qwen 分层对照 ↗</a><a href="lateral.html?raw=58">横移画质对比 ↗</a><a href="index.html">三目回放 ↗</a></nav></header>
<section class="toolbar">
<div class="buttons" aria-label="短输入组"><button data-group="still">四帧独立诊断</button><button data-group="clip">连续 17 帧</button></div>
<div class="buttons mini" aria-label="放大区域"><button id="full">全画面</button><button id="pole">灯杆放大</button></div>
<span id="status" aria-live="polite"></span>
</section>
<section class="panel" id="still"><div id="stills" class="buttons mini"></div><small>仅用当前时刻 · 复制后取中间帧</small></section>
<section id="clip" class="panel" hidden><div class="line"><button id="play">▶ 播放</button><button id="prev" aria-label="上一帧">←</button><button id="next" aria-label="下一帧">→</button>
<input type="range" min="48" max="64" value="58" step="1" id="seek" aria-label="原始帧号"><span id="clock"></span></div><div class="buttons mini" id="clips"></div></section>
<div class="line muted" id="evidence"><span id="run"></span><a id="proof" hidden>核验记录 ↗</a></div>
<div id="metrics" hidden></div>
<div class="cols" id="heads">
<div style="--c:#a8c3ff"><b>原位对照</b><small>原位实拍 + 原位 35K</small></div>
<div style="--c:#e2e9f0"><b>横移对照</b><small>原位实拍 + 横移 35K</small></div>
<div style="--c:var(--teal)"><b>重投影修复</b><small>目标重投影 + 修复 35K</small></div>
</div>
<div id="grid" aria-busy="false"></div>
<div class="line muted" id="details"><span id="hint"></span><span>左前视 · 832 × 480</span></div>
<section class="flow" aria-label="短输入处理流程">
<div>同一原始时刻<small>左前视 · 真实轨迹</small></div><b>→</b>
<div>三组配对输入<small>参考图 + 35K 条件图</small></div><b>→</b>
<div>ReCam 短输入<small id="temporal">同帧复制或连续 17 帧</small></div><b>→</b>
<div>同帧对照<small>灯杆形态 · 车辆细节</small></div>
</section>
<details id="invalid"><summary>无效实验 · 原始单帧输入（quick02）</summary>
<p>未编辑的原位对照也出现整屏噪声。该轮结果已排除，不用于评价横移几何、灯杆或车辆外观。 <a id="invalid-proof" hidden>原始记录 ↗</a></p></details>
<footer>免责声明　同帧复制只用于单时刻诊断。它与连续 17 帧均为短输入适配，不能替代正式双窗口 199 帧的采样与时序验收。</footer>
</main>
<script>
"use strict";
const data=__DATA__, $=id=>document.getElementById(id), raw=n=>"raw"+String(n).padStart(3,"0");
if(data.still.invalid_proof){$("invalid-proof").href=data.still.invalid_proof;$("invalid-proof").hidden=false}
const q=new URLSearchParams(location.search), cameras=["原位对照","横移对照","重投影修复"];
let group=q.get("group")==="clip"?"clip":"still",n=Number(q.get("raw")),pole=q.get("focus")==="pole";
if(!data[group].frames.includes(n))n=58;
const zoom=new Map(),images=new Map(),buttons=document.querySelectorAll("[data-group]");
let epoch=0,playing=false,timer=0,playId=0;
const mark=(b,x)=>b.setAttribute("aria-pressed",String(!!x));
const narrow=()=>data[group].frames, still=()=>group==="still";
const blocked=()=>!still()&&!data.clip.proof&&data.still.screen===false;
function metrics(g){
  const panel=$("metrics");
  panel.hidden=!g.stats&&!blocked();panel.classList.toggle("rejected",blocked()||g.screen===false);
  panel.replaceChildren();
  if(panel.hidden)return;
  const header=document.createElement("b");panel.append(header);
  if(blocked()){header.textContent="四帧筛选未通过，未进入 17 帧采样。";return}
  header.textContent=g.screen?"重投影修复 · 短输入筛选通过":"重投影修复 · 短输入筛选未通过";
  function stat(label){
    const span=document.createElement("span");span.textContent=label;panel.append(span);
  }
  const score=(k,d=2)=>["actual","warp"].map(id=>Number.isFinite(g.stats[id][k])?g.stats[id][k].toFixed(d):"—").join(" → ");
  stat("横移对照 → 重投影修复");
  stat("位移保留比 "+score("displacement_ratio"));
  stat("raw058 杆轴偏差 "+score("pole58_error_px")+" px");
  if(!still())stat("灯杆帧间最大跳变 "+score("pole_jump_px")+" px");
  const names={insufficient_motion_support:"位移证据不足","displacement_outside_0.55_1.45":"位移保留比",raw058_axis_error_or_missing:"灯杆位置",raw058_shape:"灯杆形态",raw058_old_site_bright:"原位亮痕",raw145_photo_error:"回原位误差",raw145_a1_colour:"a1 颜色",raw145_a10_colour:"a10 颜色",shaft_jump_or_missing:"灯杆连续性",frame_jump:"画面跳变"};
  if(g.reasons.length)stat("未通过项　"+g.reasons.map(r=>names[r]||r).join("、"));
}
function link(){
  if(!playing)try{history.replaceState(null,"",location.pathname+"?group="+group+"&raw="+n+(pole?"&focus=pole":""))}catch{}
}
function controls(){
  const g=data[group],total=g.frames.length,available=Object.keys(g.shots).length;
  buttons.forEach(b=>mark(b,b.dataset.group===group));
  $("still").hidden=!still();$("clip").hidden=still();
  $("status").textContent=available===0?(g.proof?"本机未载入图片":blocked()?"未运行":"待出图"):available+"/"+total+" 时刻 × 3 列";
  $("play").disabled=total!==available;
  $("proof").hidden=!g.proof;if(g.proof)$("proof").href=g.proof;
  const temporal=still()?(g.repeat?"同帧复制至 "+g.repeat+" 帧，取第 "+(g.selected_index+1)+" 帧":"同帧复制，取中间帧"):"连续 17 个真实时刻";
  $("temporal").textContent=temporal;
  $("run").textContent=[temporal,still()?"4 个独立时刻":"raw048–064 · 10 Hz","右移峰值 0.25 m",
    g.steps!=null?g.steps+" 步":"",g.seed!=null?"seed "+g.seed:"",g.direct_source_camera_offset_m===0?"实拍参考偏移 0 m":""].filter(Boolean).join("　·　");
  $("hint").textContent="点选画面可同步放大三列。raw054–059 的灯杆使用同一组裁切坐标。";
  metrics(g);
}
function state(){
  $("clock").textContent=raw(n)+" · "+(n/10).toFixed(1)+" s";
  $("seek").value=n;$("prev").disabled=n===48;$("next").disabled=n===64;
  document.querySelectorAll("[data-raw]").forEach(b=>mark(b,+b.dataset.raw===n));
  mark($("pole"),pole);mark($("full"),!pole&&!zoom.size);
  document.querySelectorAll("article").forEach(b=>b.classList.toggle("active",Number(b.dataset.frame)===n));
  link();
}
function crop(){
  for(const b of $("grid").querySelectorAll("article")){
    const i=+b.dataset.frame,x=data.poles[i];
    const pos=zoom.get(i)||(pole&&x?[x/832,.5]:null);
    const z=pos?3.2:1,offset=a=>Math.max(1-z,Math.min(0,.5-z*a))*100+"%";
    b.style.setProperty("--w",z*100+"%");b.style.setProperty("--x",pos?offset(pos[0]):"0%");
    b.style.setProperty("--y",pos?offset(pos[1]):"0%");
    b.querySelectorAll(".view").forEach(v=>v.classList.toggle("zoom",!!pos));
  }
}
function cache(file){
  if(!images.has(file)){
    const image=new Image();image.src=file;
    images.set(file,image.decode().then(()=>image.naturalWidth===832&&image.naturalHeight===480?image:null).catch(()=>null));
  }
  return images.get(file);
}
function description(i){
  if(i===145)return "已回原位 · a10 与 a1";
  if(i===58)return "右移 0.25 m · 近处灯杆";
  if(data.poles[i])return "近处灯杆";
  return "横移段";
}
async function row(i,g){
  const paths=g.shots[i],nodes=paths?await Promise.all(paths.map(cache)):null;
  const ready=nodes&&nodes.every(Boolean),el=document.createElement("article");
  el.dataset.frame=i;el.id="r"+i;
  el.innerHTML='<div class="row-title"><div class="buttons"><h2>'+raw(i)+'</h2><span>'+description(i)+'</span></div></div><div class="cols"></div>';
  const line=el.querySelector(".row-title"),cols=el.querySelector(".cols");
  if(i===58){
    const a=document.createElement("a");a.textContent=still()?"同帧短片 ↗":"同帧单图 ↗";
    a.href="?group="+(still()?"clip":"still")+"&raw=58"+(pole?"&focus=pole":"");line.append(a);
  }
  for(const [k,label] of cameras.entries()){
    const cell=document.createElement("div");cell.className="view";
    if(ready){
      const pic=nodes[k].cloneNode();pic.alt=raw(i)+" · "+label;pic.draggable=false;
      const a=document.createElement("a");a.href=paths[k];a.target="_blank";a.rel="noopener";a.textContent="↗";a.title=pic.alt+" · 查看原图";
      cell.append(pic,a);
      pic.onclick=ev=>{
        pause();n=i;const r=cell.getBoundingClientRect();
        if(cell.classList.contains("zoom")){zoom.delete(i);pole=false}
        else zoom.set(i,[(ev.clientX-r.x)/r.width,(ev.clientY-r.y)/r.height]);
        crop();state();
      };
    }else cell.textContent=paths?"解码失败":g.proof?"本机未载入":blocked()?"未运行":"待出图";
    cols.append(cell);
  }
  return el;
}
async function render(value,scroll=false){
  const id=++epoch,g=data[group],list=still()?g.frames:[value];
  $("grid").setAttribute("aria-busy","true");
  const rows=await Promise.all(list.map(i=>row(i,g)));
  if(id!==epoch)return;
  n=value;$("grid").replaceChildren(...rows);$("grid").setAttribute("aria-busy","false");crop();state();
  if(scroll&&still())$("r"+n).scrollIntoView({block:"nearest"});
  if(!still()&&n<64)for(const path of g.shots[n+1]||[])cache(path);
}
function pause(){playing=false;playId++;clearTimeout(timer);$("play").textContent="▶ 播放";link()}
function select(i,scroll=true){
  pause();if(!narrow().includes(i))return;
  if(!still())zoom.clear();
  return render(i,scroll);
}
for(const btn of buttons)btn.onclick=()=>{
  if(btn.dataset.group===group)return;
  pause();group=btn.dataset.group;zoom.clear();$("grid").replaceChildren();controls();
  render(narrow().includes(n)?n:58);
};
for(const [id,seq] of [["stills",data.still.frames],["clips",[48,54,56,58,59,64]]]){
  for(const i of seq){const b=document.createElement("button");b.dataset.raw=i;b.textContent=raw(i);b.onclick=()=>select(i);$(id).append(b)}
}
$("full").onclick=()=>{pause();zoom.clear();pole=false;render(n)};
$("pole").onclick=()=>{pause();zoom.clear();pole=true;render(data.poles[n]?n:58,true)};
$("seek").oninput=e=>select(+e.target.value);
$("prev").onclick=()=>select(+$("seek").value-1);
$("next").onclick=()=>select(+$("seek").value+1);
$("play").onclick=()=>{
  if(playing){pause();return}
  playing=true;$("play").textContent="Ⅱ 暂停";zoom.clear();const id=++playId;
  async function tick(){
    if(!playing||id!==playId)return;
    const start=performance.now();await render(n===64?48:n+1);
    if(!playing||id!==playId)return;
    if(n===64){pause();return}
    timer=setTimeout(tick,Math.max(0,100-performance.now()+start));
  }
  tick();
};
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
document.addEventListener("keydown",e=>{
  if(e.target.id==="seek"||e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();select(narrow()[narrow().indexOf(n)+(e.key==="ArrowLeft"?-1:1)])}
});
controls();render(n,still()&&(q.has("raw")||pole));
</script></body></html>
"""


def build(base=GPU, check=False):
    data = {k:group(base,k) for k in FRAMES}
    info = json.dumps(dict(**data,poles=POLES), ensure_ascii=False, separators=(",",":"),
                      allow_nan=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", info).encode()
    dest = base / "quick.html"
    if not check:
        dest.write_bytes(html)
    require(dest.read_bytes() == html, "Outdated short-input review")
    print(hashlib.sha256(html).hexdigest(), len(html), {k:len(d["shots"]) for k,d in data.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    build(check=parser.parse_args().check)
