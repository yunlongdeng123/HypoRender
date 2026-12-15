"""Generate a local-only left-front 17-exposure comparison and link the compact evidence."""
import argparse
import hashlib
import json
from pathlib import Path


GPU = Path(__file__).resolve().parents[3] / "deliverables/research/scene065_edit_20261213/progressive/gpu"
CHECK = "checks/tri_quick_sequence.json"
FRAMES = tuple(range(48,65))
ROLES = ("actual","native","warp","qwen")


def payload(base):
    path = base / CHECK
    report = json.loads(path.read_bytes()) if path.is_file() else {}
    result = dict(verified=False,frames=FRAMES,roles=ROLES)
    if report.get("verified") is not True:
        return result
    rows,stats = report["rows"],report["stats"]
    if [r["raw"] for r in rows] != list(FRAMES):
        raise ValueError("Expected raw048 through raw064 in order")
    if not all(isinstance(stats[k]["candidate"],bool) and isinstance(stats[k]["reasons"],list) for k in ROLES):
        raise ValueError("Unverified comparison statistics")
    fields = ("candidate","reasons","supported","displacement_ratio","median_epe","pole58_error_px",
              "pole58_retained","pole_jump_px","pole_pairs","flicker_mae","sharpness_ratio",
              "detail_vs_native_pct","flicker_vs_native_pct")
    compact = []
    for row in rows:
        item = {"raw":row["raw"]}
        for role in ROLES:
            r = row[role]
            pole = r.get("pole") or {}
            movement = r.get("motion") or {}
            item[role] = dict(flicker=r.get("flicker_mae"),detail=r.get("detail_error"),
                              pole=pole.get("target_error_px") if pole.get("reliable") else None,retention=pole.get("retained") if pole.get("reliable") else None,
                              motion=movement.get("retention") if movement.get("reliable") else None)
        compact.append(item)
    control=json.loads((base/"checks/tri_quick_controls.json").read_bytes())
    layers=json.loads((base/"checks/tri_quick_seq01_effect.json").read_bytes())
    if report.get("run")!="quick_seq01" or not control["verified"] or not layers["verified"]:
        raise ValueError("Check temporal and spatial support before changing the report")
    result["roundtrip"]={k:r["stats"] for k,r in control["results"].items()}
    result["summary"]=layers["summary"]
    result.update(verified=True,proof=CHECK,stats={k:{f:stats[k].get(f) for f in fields} for k in ROLES},
                  rows=compact)
    for key in ("status","verdict","note"):
        result[key] = report.get(key) or ""
    return result


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>连续 17 帧 · 左前视横移诊断</title>
<style>
:root{--bg:#09111b;--panel:#111e2c;--fg:#ebf4ff;--sub:#a7bbcf;--line:#2b3e53;--teal:#76e6cd;--blue:#aac9fc;--warn:#ffc781;--mono:Consolas,monospace}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--fg);font-variant-numeric:tabular-nums}
main{max-width:1800px;margin:auto;padding:22px clamp(12px,2.6vw,43px) 33px}
[hidden]{display:none!important}h1,h2,p,figure{margin:0}h1{font-size:clamp(23px,2vw,33px)}h2{font-size:17px}
small,footer,.muted{font-size:13px;color:var(--sub)}button,summary,a,input{cursor:pointer}
a{color:var(--teal);text-decoration:none}a:hover{text-decoration:underline}
button{font:inherit;border:1px solid var(--line);border-radius:8px;background:#18283a;color:inherit;padding:7px 13px;white-space:nowrap}
button:hover{border-color:#63809d}button[aria-pressed=true]{background:#143a36;border-color:#468f84;color:var(--teal)}
button:disabled{opacity:.5;cursor:default}:focus-visible{outline:2px solid var(--teal);outline-offset:2px}
header,.line,.controls,.tabs,nav,.actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.line{justify-content:space-between}nav{font-size:14px;gap:18px}
.tag{font:600 12px var(--mono);letter-spacing:.13em;color:var(--teal)}
.flow{display:flex;align-items:center;gap:12px;margin:15px 0}
.flow div{flex:1;min-width:0;text-align:center;padding:9px;border:1px solid var(--line);background:#132435;border-radius:9px}
.flow small{display:block;margin-top:2px}.flow b{color:var(--teal)}
.card,details,.scene,article{background:var(--panel);border:1px solid var(--line);border-radius:10px}
.card,details{padding:13px 16px}#pending{padding:23px}#pending h2{color:var(--teal);margin-bottom:5px}#pending a{display:inline-block;margin-top:13px}
.controls{flex-wrap:nowrap}.controls input{min-width:0;flex:1;accent-color:var(--teal);height:23px}
#play{min-width:82px;color:var(--teal)}#raw{color:var(--teal);font:600 16px var(--mono)}#time{white-space:nowrap;font:15px var(--mono);color:var(--sub)}
.tabs,.actions{gap:6px}.tabs button,.actions button{font-size:13px;padding:5px 10px}
.line{margin-top:12px;margin-bottom:8px;gap:6px}#bar .line{margin-bottom:0}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}
#player[data-single=true] .images{grid-template-columns:minmax(0,1fr);max-width:900px;margin-inline:auto}
.scene{overflow:hidden;min-width:0}figcaption{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:14px;padding:6px 10px}
figcaption small{color:var(--blue);font:13px var(--mono)}#down figcaption small{color:var(--teal)}
.pixels{position:relative;display:grid;place-content:center;aspect-ratio:512/160;background:#0b1621;color:var(--sub);font-size:13px}
.pixels img{width:100%;height:100%;object-fit:contain;position:absolute;inset:0}
.pixels button{margin:0;padding:0;cursor:zoom-in;position:absolute;inset:0;border:0;border-radius:0}
#player[data-single=true] .pixels button{cursor:zoom-out}.pixels button:focus-visible{outline-offset:-3px}
.risk,#verdict{color:var(--warn)}.ok{color:var(--teal)}
details{margin-top:14px}summary{font-size:14px}#control{margin:11px auto 0}#reference p{margin:8px 0}
#ref-title{color:var(--sub);font:13px var(--mono)}
article{padding:12px 13px;min-width:0;overflow-wrap:anywhere;font-size:14px}
article strong{font-size:15px}article small{display:block;margin-top:7px}article p{margin-top:6px}
.stat{display:flex;justify-content:space-between;gap:8px;color:var(--sub);font-size:13px}
.stat span:last-child{color:var(--fg);text-align:right;font:14px var(--mono)}
.subhead{font-size:13px;color:var(--blue);margin:9px 0 6px;border-top:1px solid var(--line);padding-top:7px}
.stat+.stat{margin-top:4px}
#verdict{font-size:14px;white-space:pre-line}footer{margin-top:15px;border-top:1px solid var(--line);padding-top:11px;white-space:pre-line}
@media(max-width:1040px){.grid{gap:6px}.flow{gap:6px}.flow div{font-size:14px;padding:8px 4px}.flow small,figcaption small{font-size:12px}
figcaption{font-size:13px;padding:6px}.tabs button,.actions button{padding:5px 8px}}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.card{padding:11px}.controls{gap:7px}}
@media(max-width:630px){main{padding-top:15px}header{gap:6px;line-height:1.4}nav{font-size:13px;gap:16px}
.flow{display:grid;grid-template-columns:1fr auto 1fr;margin:12px 0}.flow div{font-size:13px}.flow small{font-size:11px}.flow b:nth-of-type(2){display:none}
.controls{display:grid;grid-template-columns:auto auto auto minmax(0,1fr) auto}.controls input{grid-row:2;grid-column:1/-1;width:100%;margin:0}#raw{justify-self:end;font-size:14px}#time{font-size:13px}
.controls button{padding:5px 9px;font-size:14px}#play{min-width:68px}.actions,.tabs{gap:4px}.tabs button,.actions button{padding:4px 6px;font-size:12px}
.line{gap:5px}.card,details,article{padding:10px}.stat{flex-wrap:wrap;gap:2px}.stat span:last-child{font-size:13px}
.scene{border-radius:7px}figcaption{font-size:12px;gap:2px;padding:5px}figcaption small{font-size:11px}h2{font-size:16px}}
</style>
</head><body><main>
<header>
<div><div class="tag">SCENE 065　/　左前视　/　S1 35K</div><h1>横移诊断 · 连续 17 帧</h1></div>
<nav><a id="four" href="qwen.html?raw=58">四帧分层对照 ↗</a><a href="index.html">三目回放 ↗</a></nav>
</header>
<section class="flow" aria-label="真实连续时刻与 ReCam 局部处理流程">
<div>连续 17 帧<small>raw048–064 · 左前视</small></div><b>→</b>
<div>首尾各补 52 帧<small>重复端点至 121 帧</small></div><b>→</b>
<div>ReCam 局部生成<small>12 步 · seed 0</small></div><b>→</b>
<div>保留中心 17 帧<small>512 × 160 · 10 Hz</small></div>
</section>
<section class="card" id="pending"><h2>17 帧采样中</h2><p class="muted">连续序列尚未完成核验。</p><a href="qwen.html?raw=58">查看四个独立时刻的分层对照 ↗</a></section>
<section id="player" hidden>
<div class="line"><span class="muted" id="status"></span><a id="proof">定量记录 ↗</a></div>
<div id="bar" class="card">
<div class="controls"><button id="play">▶ 播放</button><button id="prev" aria-label="前一帧">←</button><button id="next" aria-label="后一帧">→</button>
<input type="range" aria-label="原始时刻" min="48" max="64" step="1" id="seek" value="58"><span id="raw"></span><span id="time"></span></div>
<div class="line"><div id="marks" class="actions" aria-label="关键时刻"></div><div id="tabs" class="tabs" aria-label="放大指定组"></div></div>
</div>
<div id="paired" aria-busy="true">
<div class="line"><h2>参考输入</h2><small>左上角 (0, 112) · 条件图均为目标原生 35K</small></div>
<div class="grid images" id="up"></div>
<div class="line"><h2>ReCam 局部输出</h2><small id="coverage"></small></div>
<div class="grid images" id="down"></div>
<details id="reference"><summary>未编辑对照 · 灯杆在哪一步消失　<span id="ref-title"></span></summary>
<div id="control" class="grid"></div>
<p id="diagnosis"></p><p id="cadence" class="muted"></p>
<a href="checks/tri_quick_controls.json">原位检测记录 ↗</a>　<a href="checks/tri_quick_seq01_effect.json">处理前后测量 ↗</a></details>
</div>
<div class="line"><h2>连续帧检查</h2><span id="verdict"></span></div>
<div class="grid" id="metrics"></div>
<div class="line"><small id="method">位移比以 35K 原生横移量为分母。整体位移相对原位 ReCam 测量，灯杆位移相对原位实拍测量。细节与闪烁改善率以原生 35K 经 ReCam 的结果为基准，正值表示改善。样本不足时显示横线。</small></div>
</section>
<footer id="note"></footer>
</main>
<script>
"use strict";
const d=__DATA__, $=id=>document.getElementById(id), raw=i=>"raw"+String(i).padStart(3,"0");
const labels={actual:"实拍直注",native:"目标原生 35K",warp:"几何重投影",qwen:"Qwen 分层",reference:"局部 ReCam · 12 步",official:"正式全幅 · 50 步",edge:"仅视频编解码",photo:"实拍"};
const short={all:"四列",actual:"实拍",native:"原生",warp:"重投影",qwen:"Qwen"};
const q=new URLSearchParams(location.search), dir="media/quick/seq/";
let i=d.frames.includes(+q.get("raw"))?+q.get("raw"):58,desired=i;
let view=d.roles.includes(q.get("view"))?q.get("view"):"all";
let playing=false,timer=0,serial=0,epoch=0;
const cache=new Map();
function note(){
  $("note").textContent="免责声明　"+(d.note?d.note.replace(/^免责声明[　 ]*/,"")+" ":"")+"仅评估左前视 17 个连续时刻。局部与正式全幅还存在视场、时间上下文和步数差异，无法单独归因。首尾补帧不计入观测数量。";
}
function share(){
  if(!playing)try{
    const args=new URLSearchParams({raw:i,view});
    if($("reference").open)args.set("ref","1");
    history.replaceState(null,"",location.pathname+"?"+args);
  }catch{}
}
function mark(el,v){el.setAttribute("aria-pressed",String(!!v))}
function button(box,text,field,value,action){
  const b=document.createElement("button");b.dataset[field]=value;b.textContent=text;b.onclick=action;$(box).append(b);
}
function image(path){
  if(!cache.has(path)){
    const img=new Image();img.src=path;img.draggable=false;
    cache.set(path,img.decode().then(()=>img.naturalWidth===512&&img.naturalHeight===160?img:null).catch(()=>null));
  }
  return cache.get(path);
}
function path(row,key,k){return dir+row+"/"+key+"/"+raw(k)+".png"}
async function parts(k){
  return Promise.all([...["inputs","outputs"].flatMap(row=>d.roles.map(key=>image(path(row,key,k)))),image(path("outputs","reference",k)),image(path("outputs","edge",k)),image(path("outputs","official",k))]);
}
function card(img,key,row){
  const fig=document.createElement("figure"),title=document.createElement("figcaption"),extra=document.createElement("small");
  const body=document.createElement("div");
  fig.className="scene";fig.dataset.role=key;fig.dataset.raw=i;
  title.textContent=labels[key];extra.textContent=raw(i);title.append(extra);body.className="pixels";fig.append(title,body);
  if(!img){body.textContent="本机图像不可用";return fig}
  const link=document.createElement("a");link.href=path(row,key,i);link.target="_blank";link.rel="noopener";link.textContent=" ↗";
  link.setAttribute("aria-label","查看"+labels[key]+raw(i)+"原图");extra.append(link);
  img.alt=labels[key]+" · "+raw(i)+(row==="outputs"?" 输出":" 参考");
  if(!d.roles.includes(key))body.append(img);
  else{
    const b=document.createElement("button");b.setAttribute("aria-label","切换"+img.alt+"对齐放大");
    b.onclick=()=>choose(view==="all"?key:"all");b.append(img);body.append(b);
  }
  return fig;
}
function choose(key){
  view=key;$("player").dataset.single=view!=="all";
  for(const f of document.querySelectorAll(".images figure"))f.hidden=view!=="all"&&f.dataset.role!==view;
  for(const b of $("tabs").children)mark(b,b.dataset.view===view);
  share();
}
async function render(k){
  if(!d.frames.includes(k))return;
  desired=k;const stamp=++serial;$("paired").setAttribute("aria-busy","true");
  const imgs=await parts(k);
  if(stamp!==serial)return;
  i=k;
  $("up").replaceChildren(...d.roles.map((key,j)=>card(imgs[j],key,"inputs")));
  $("down").replaceChildren(...d.roles.map((key,j)=>card(imgs[j+4],key,"outputs")));
  const photo=imgs[0]?imgs[0].cloneNode():null;
  const source=card(photo,"photo","inputs"),link=source.querySelector("a");
  if(link)link.href=path("inputs","actual",i);
  $("control").replaceChildren(source,card(imgs[9],"edge","outputs"),card(imgs[8],"reference","outputs"),card(imgs[10],"official","outputs"));
  $("ref-title").textContent=raw(i);$("seek").value=i;$("raw").textContent=raw(i);
  $("time").textContent=(i/10).toFixed(1)+" s";$("prev").disabled=i===48;$("next").disabled=i===64;
  const count=d.roles.filter((_,k)=>imgs[k]&&imgs[k+4]).length;
  $("coverage").textContent=raw(i)+" · "+count+"/4 组同帧对照";
  for(const b of $("marks").children)mark(b,+b.dataset.frame===i);
  choose(view);scores();$("paired").setAttribute("aria-busy","false");
  if(i<64)void parts(i+1);
}
function stop(){
  epoch++;clearTimeout(timer);playing=false;$("play").textContent="▶ 播放";share();
}
function jump(k){stop();return render(Math.min(64,Math.max(48,k)))}
function toggle(){
  if(playing){jump(i);return}
  playing=true;const token=++epoch;$("play").textContent="Ⅱ 暂停";
  async function step(){
    if(token!==epoch)return;
    const t=performance.now();await render(i===64?48:i+1);
    if(token!==epoch)return;
    if(i===64){stop();return}
    timer=setTimeout(step,Math.max(0,100-performance.now()+t));
  }
  timer=setTimeout(step,i===64?0:100);
}
const reasons={insufficient_motion_support:"位移样本不足","displacement_outside_0.55_1.45":"整体位移比越界",
  raw058_axis_error_or_missing:"灯杆位置",raw058_shape:"灯杆形态",raw058_old_site_bright:"原位亮痕",
  raw058_retention:"灯杆位移比越界",shaft_jump_or_missing:"灯杆跳变或观测不足",frame_jump:"帧间突变",
  invalid_reference:"原位对照失真",aligned_flicker:"运动对齐后闪烁"};
function scores(){
  const box=$("metrics"),row=d.rows[i-48];box.replaceChildren();
  for(const key of d.roles){
    const stats=d.stats[key],frame=row[key],article=document.createElement("article"),title=document.createElement("strong"),outcome=document.createElement("p");
    title.textContent=labels[key];article.append(title);
    outcome.textContent=stats.candidate?"短测筛选通过":"短测筛选未通过";outcome.className=stats.candidate?"ok":"risk";article.append(outcome);
    function subhead(s){const h=document.createElement("div");h.className="subhead";h.textContent=s;article.append(h)}
    function metric(label,v,unit="",digits=2){
      const line=document.createElement("div"),name=document.createElement("span"),num=document.createElement("span");
      line.className="stat";name.textContent=label;num.textContent=Number.isFinite(v)?v.toFixed(digits)+unit:"—";
      line.append(name,num);article.append(line);
    }
    subhead(raw(i)+" · 当前帧");
    metric("整体位移比",frame.motion);metric("灯杆偏差",frame.pole," px");
    metric("对齐后闪烁",frame.flicker);metric("高频细节误差",frame.detail);
    subhead("全段 · 17 帧");
    metric("有效位移时刻",stats.supported,"",0);
    metric("整体位移比",stats.displacement_ratio);
    const count=d.summary.outputs[key].tracked_poles;
    metric("灯杆可靠定位",count," / 6",0);
    metric("灯杆偏差 · 058",d.rows[10][key].pole," px");
    metric("灯杆位移比 · 058",d.rows[10][key].retention);
    metric("灯杆最大跳变",stats.pole_jump_px," px");
    metric("对齐后闪烁",stats.flicker_mae);
    metric("闪烁改善",stats.flicker_vs_native_pct,"%",1);
    metric("细节改善",stats.detail_vs_native_pct,"%",1);
    if(stats.reasons.length){
      const reason=document.createElement("small");reason.textContent=stats.reasons.map(code=>reasons[code]||code).join("、");article.append(reason);
    }
    box.append(article);
  }
}
function init(){
  note();if(!d.verified)return;
  $("pending").hidden=true;$("player").hidden=false;$("reference").open=q.get("ref")==="1";
  $("proof").href=d.proof;$("status").textContent=d.status+" · 对照异常，仅供排查";$("verdict").textContent=d.verdict;
  const m=d.roundtrip, e=m.edge, v=k=>m[k].recam.visible;
  $("diagnosis").textContent="raw054–059 灯杆可定位帧数　编解码 "+e.codec.visible+"/6　局部 ReCam "+e.recam.visible+"/6　正式全幅 "+e.formal.visible+"/6。全幅灯杆中心与实拍平均相差 "+e.formal.centre_mae.toFixed(2)+" px。";
  $("cadence").textContent="局部原位复测　重复端点 "+v("edge")+"/6　镜像延拓 "+v("reflect")+"/6　每帧重复 4 次 "+v("four")+"/6　重复 7 次 "+v("seven")+"/6。以下指标仅用于排查，不能据此比较外观方法优劣。";
  for(const k of [48,54,56,58,59,64])button("marks",raw(k),"frame",k,()=>jump(k));
  for(const key of ["all",...d.roles])button("tabs",short[key],"view",key,()=>choose(key));
  $("play").onclick=toggle;$("prev").onclick=()=>jump(desired-1);$("next").onclick=()=>jump(desired+1);
  $("seek").oninput=e=>jump(+e.target.value);$("reference").ontoggle=share;
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.target.id==="seek")return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();jump(desired+(e.key==="ArrowRight"?1:-1))}
    else if(e.code==="Space"&&e.target===document.body){e.preventDefault();toggle()}
  });
  render(i);
}
init();
</script></body></html>
"""


def build(base=GPU,check=False):
    data = json.dumps(payload(base), ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("</","<\\/")
    source = PAGE.replace("__DATA__",data).encode()
    dest = base / "sequence.html"
    if not check:
        dest.write_bytes(source)
    if dest.read_bytes()!=source:
        raise ValueError("Stale continuous frame report")
    print(dest,len(source),hashlib.sha256(source).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    build(check=parser.parse_args().check)
