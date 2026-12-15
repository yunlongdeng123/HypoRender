"""Build the self-contained left-front layer comparison from a small local review."""
import argparse
import hashlib
import json
from pathlib import Path


GPU = Path(__file__).resolve().parents[3] / "deliverables/research/scene065_edit_20261213/progressive/gpu"
RAW = (39, 58, 77, 145)
RECEIPT = "checks/tri_quick_qwen.json"
# Preliminary left-camera windows from quick_patch.run in 832 x 480 coordinates.
DEFAULT_ROI = {"39":[464,144,224,160], "58":[32,112,224,160],
               "77":[432,96,224,160], "145":[160,240,288,160]}


def data(base):
    path = base / RECEIPT
    report = json.loads(path.read_bytes()) if path.is_file() else {}
    rows = report.get("summary", [])
    if not isinstance(rows, list) or any(
            item.get("raw") not in RAW or not isinstance(item.get("title"), str)
            or not isinstance(item.get("body"), str) for item in rows):
        raise ValueError("Unexpected short-run summary")
    active = report.get("recam_raw", [])
    if not isinstance(active, list) or not set(active).issubset(RAW) or len(active) != len(set(active)):
        raise ValueError("Unexpected ReCam timestamps")
    roi = dict(DEFAULT_ROI)
    for key, box in (report.get("roi") or {}).items():
        if key not in roi or not isinstance(box,list) or len(box)!=4 or any(type(v)!=int for v in box):
            raise ValueError("Invalid ReCam region")
        x,y,w,h = box
        if min(x,y)<0 or min(w,h)<1 or x+w>832 or y+h>480:
            raise ValueError("ReCam region outside the input image")
        roi[key] = box
    return dict(raw=RAW, proof=RECEIPT if report else None, status=report.get("status") or "未验证",
                note=report.get("note") or "", verdict=report.get("verdict") or "",
                recam=report.get("recam") is True, recam_raw=active, summary=rows, roi=roi)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>左前视横移 · Qwen 分层与 ReCam</title>
<style>
:root{--bg:#09111b;--card:#111e2c;--line:#2a3d51;--txt:#edf5ff;--sub:#a5bad0;--teal:#77e5ce;--blue:#afcaff;--amber:#ffca8a;--mono:Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1820px;margin:auto;padding:22px clamp(12px,2.5vw,44px) 32px}
button{font:inherit;cursor:pointer;padding:7px 13px;border-radius:8px;border:1px solid var(--line);color:var(--txt);background:#17283a;white-space:nowrap}
button:hover{border-color:#69829d}button[aria-pressed=true]{color:var(--teal);border-color:#4e998f;background:#163c39}
a{color:var(--teal);text-decoration:none}a:hover{text-decoration:underline}button:focus-visible,a:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
[hidden]{display:none!important}h1,h2,p,figure{margin:0}h1{font-size:clamp(24px,2vw,33px)}h2{font-size:17px}small,footer{color:var(--sub);font-size:13px}
.line,nav,.tabs,header,.group{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.line,.tabs{justify-content:space-between}nav{gap:20px;font-size:14px}
.tag{font:600 12px var(--mono);color:var(--teal);letter-spacing:.12em}
.flow{display:flex;align-items:center;gap:12px;margin:16px 0}.flow div{flex:1;min-width:0;text-align:center;padding:10px 6px;background:#132334;border:1px solid var(--line);border-radius:10px;font-size:15px}
.flow small{display:block;margin-top:2px}.flow b{color:var(--teal);font-weight:400}
.tabs,.box,figure{border:1px solid var(--line);background:var(--card);border-radius:10px;overflow:hidden}
.tabs{padding:11px 13px;gap:10px}.group{gap:7px}.group span{font:14px var(--mono)}.group em{font-size:13px;font-style:normal;margin-left:7px}
#mode button{padding:6px 11px;font-size:14px}
.line{margin:13px 0 7px}.line small{font-size:13px}
#run{color:var(--sub);font-size:14px;margin:10px 0}
#run a{font-size:13px}#tag{color:var(--teal);font:600 15px var(--mono)}
#result{color:var(--amber);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}
figure{min-width:0}figcaption{display:flex;justify-content:space-between;align-items:center;gap:5px;padding:7px 10px;font-size:14px}
figcaption small{font-size:12px;color:var(--blue);white-space:nowrap}
.post figcaption small{color:var(--teal)}
.view{position:relative;display:grid;place-content:center;background:#0d1824;aspect-ratio:832/480;overflow:hidden;font-size:13px;color:var(--sub)}
.view img,.view canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;user-select:none}
#before .view img{cursor:zoom-in}#before .view canvas{cursor:zoom-out}
#compare[data-focus=roi] #before .view,#after .view{aspect-ratio:var(--ratio,224/160)}
#compare[data-focus=roi] #before img,#compare[data-focus=all] #before canvas{display:none}
#compare[data-focus=all] #before figure[data-loaded=true] .view::after{
  content:"";position:absolute;pointer-events:none;box-sizing:border-box;left:var(--left);top:var(--top);
  width:var(--width);height:var(--height);border:2px solid var(--teal);box-shadow:0 0 0 1px #08141d99,0 0 0 2000px #08141d2b}
figcaption a{margin-left:5px;color:inherit}
#spec{color:var(--teal)}
#compare[aria-busy=true]{opacity:.55}#compare[aria-busy=true] .view{pointer-events:none}
#layers .grid{grid-template-columns:repeat(3,minmax(0,1fr))}
#layers .view{aspect-ratio:2.12;background-color:#162435;background-image:conic-gradient(#1d2e41 25%,transparent 0 50%,#1d2e41 0 75%,transparent 0);background-size:20px 20px}
#layers img{cursor:default}
#stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.box{padding:12px 15px;overflow-wrap:anywhere}.box p{font-size:14px;color:#c1d1e2;margin-top:5px;white-space:pre-line}.box b{font-weight:600}
.box.active{border-color:#42887f}.box button{font:600 13px var(--mono);padding:3px 7px;margin-right:10px}
footer{margin-top:18px;padding-top:12px;border-top:1px solid var(--line);white-space:pre-line}
@media(max-width:1100px){.flow{gap:6px}.flow div{font-size:14px}.flow small{font-size:12px}
figcaption{font-size:13px;padding:6px}.grid{gap:6px}.tabs{padding:9px}.group button{padding:6px 9px}}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}#mode button{font-size:13px}.group em{display:none}
#layers .view{aspect-ratio:1.5}.flow div{font-size:13px}}
@media(max-width:620px){main{padding-top:16px}header{gap:6px}nav{gap:14px;font-size:13px}
.flow{display:grid;grid-template-columns:1fr auto 1fr;gap:6px;margin:13px 0}
.flow div{padding:6px 4px}.flow b:nth-of-type(2){display:none}.flow small{font-size:11px}
.tabs{gap:7px}.group{gap:5px}.group span{font-size:13px}.group button{padding:6px}
.line{gap:3px}.line small{font-size:12px}#run{font-size:13px}
#stats{grid-template-columns:1fr}.box{padding:11px}
#layers .grid{grid-template-columns:1fr}#layers .view{aspect-ratio:2}
figcaption{font-size:12px;line-height:1.4;flex-wrap:wrap}figcaption small{font-size:11px}
#compare figcaption{flex-direction:column;gap:2px;align-items:start}h2{font-size:16px}}
</style></head>
<body><main>
<header>
<div><div class="tag">SCENE 065　 /　S1 35K　 /　左前视</div><h1>横移对照 · Qwen 分层与 ReCam</h1></div>
<nav><a href="sequence.html?raw=58&amp;ref=1">17 帧时序 ↗</a><a href="lateral.html?raw=58">横移画质 ↗</a><a href="index.html">三目回放 ↗</a></nav>
</header>
<section class="flow" aria-label="分层修复与对照流程">
<div>四路单帧参考<small>实拍 · 原生 · 重投影 · Qwen</small></div><b>→</b>
<div>同一区域裁切<small>统一条件图 · 目标原生 35K</small></div><b>→</b>
<div>ReCam 局部生成<small>每路仅用一帧，重复至 121 帧</small></div><b>→</b>
<div>取正中帧<small>只输出第 61 帧的完整裁块</small></div>
</section>
<div class="tabs">
<div class="group" id="frames" role="group" aria-label="选择时刻"></div>
<div class="group" id="mode" role="group" aria-label="输入显示范围"><button id="roi">上下对齐裁块</button><button id="all">全幅输入</button></div>
</div>
<div class="line" id="run"><span id="status"></span><a id="proof" hidden>定量记录 ↗</a></div>
<section id="compare" data-focus="roi" aria-busy="false">
<div class="line"><h2>参考图　<span id="tag"></span></h2><small id="caption"></small></div>
<div id="before" class="grid"></div>
<div class="line"><h2>ReCam 中间帧　<small id="spec"></small></h2><small id="coverage"></small></div>
<div id="after" class="grid post"></div>
</section>
<section id="quant">
<div class="line"><h2>定量检查</h2><span id="result"></span></div>
<div id="stats"></div>
</section>
<section id="layers" hidden>
<div class="line"><h2>a10 独立车辆层</h2><small>同摄固定参考 · 棋盘格表示透明区域</small></div>
<div class="grid" id="actor"></div>
</section>
<footer id="note"></footer>
</main>
<script>
"use strict";
const data=__DATA__, $=id=>document.getElementById(id),raw=i=>"raw"+String(i).padStart(3,"0");
const query=new URLSearchParams(location.search),root="media/quick/qwen/";
const inputs=[["photo","原位实拍"],["native","目标 35K"],["warp","目标几何重投影"],["qwen","Qwen 可见贡献合成"]];
const outputs=[["real","实拍直注"],["native","目标 35K"],["warp","目标几何重投影"],["qwen","Qwen 分层合成"]];
const vehicle=[["before","a10 · 原生车辆层","raw145"],["ref","a10 · 固定参考","raw146"],["pred","a10 · Qwen 预测","raw145"]];
const names={39:"横移起段",58:"近处灯杆",77:"横移回程",145:"原位车流"};
let n=data.raw.includes(Number(query.get("raw")))?Number(query.get("raw")):58;
let focus=query.get("focus")==="all"?"all":"roi",epoch=0;
const mark=(b,on)=>b.setAttribute("aria-pressed",String(Boolean(on)));
function mode(value){
  focus=value==="all"?"all":"roi";
  const el=$("compare"),[x,y,w,h]=data.roi[n];
  el.dataset.focus=focus;
  el.style.setProperty("--ratio",w+"/"+h);
  for(const [key,p] of Object.entries({left:x/832,top:y/480,width:w/832,height:h/480})){
    el.style.setProperty("--"+key,(100*p)+"%");
  }
  $("spec").textContent=w+" × "+h+" px";
  const label=n===58?"右移 0.25 m · 近处灯杆":n===145?"回到原位 · a10":"右移轨迹";
  $("caption").textContent=label+"　·　"+(focus==="all"?"绿框为生成区域":"与下排逐像素对齐")+"　·　左上角 ("+x+", "+y+")";
  for(const k of ["all","roi"])mark($(k),focus===k);
  try{history.replaceState(null,"",location.pathname+"?raw="+n+"&focus="+focus)}catch{}
}
async function figure(label,tag,path,crop=null,expected=null){
  const figure=document.createElement("figure"),heading=document.createElement("figcaption");
  const sub=document.createElement("small"),view=document.createElement("div");
  heading.textContent=label;sub.textContent=tag;heading.append(sub);view.className="view";
  view.textContent="未验证";figure.append(heading,view);
  if(!path)return figure;
  const picture=new Image();picture.alt=tag+" · "+label;picture.src=path;picture.draggable=false;
  try{await picture.decode()}catch{return figure}
  if(!picture.naturalWidth||!picture.naturalHeight)return figure;
  if(expected&&(picture.naturalWidth!==expected[0]||picture.naturalHeight!==expected[1])){
    view.textContent="尺寸不符 · 未验证";return figure;
  }
  const link=document.createElement("a");link.href=path;link.target="_blank";link.rel="noopener";link.textContent="↗";
  link.title=picture.alt+" · 查看原图";link.setAttribute("aria-label",link.title);
  sub.append(link);view.replaceChildren(picture);
  if(crop){
    const [x,y,w,h]=crop,canvas=document.createElement("canvas");
    canvas.width=w;canvas.height=h;canvas.setAttribute("aria-label",picture.alt+" · 对齐区域");
    canvas.getContext("2d").drawImage(picture,x,y,w,h,0,0,w,h);
    canvas.onclick=()=>mode("all");picture.onclick=()=>mode("roi");
    view.append(canvas);
  }
  figure.dataset.loaded="true";return figure;
}
function stats(){
  const area=$("stats");area.replaceChildren();
  const rows=data.summary.slice();
  for(const [raw,title] of [[58,"灯杆位置与形态"],[145,"a10 车辆外观"]]){
    if(!rows.some(r=>r.raw===raw))rows.push({raw,title,body:"未验证"});
  }
  rows.sort((a,b)=>a.raw-b.raw);
  for(const r of rows){
    const box=document.createElement("article"),b=document.createElement("button"),title=document.createElement("b"),body=document.createElement("p");
    box.className="box"+(r.raw===n?" active":"");
    b.textContent=raw(r.raw);mark(b,r.raw===n);b.onclick=()=>show(r.raw);
    title.textContent=r.title;body.textContent=r.body||"未验证";box.append(b,title,body);area.append(box);
  }
}
async function show(i,zoom=focus){
  const token=++epoch,stamp=raw(i),file=stamp+".png",ready=data.recam_raw.includes(i),box=data.roi[i];
  $("compare").setAttribute("aria-busy","true");
  const tasks=[
    inputs.map(([key,title])=>figure(title,stamp,data.proof?root+key+"/"+file:null,box,[832,480])),
    outputs.map(([key,title])=>figure(title,stamp,ready?root+"recam/"+key+"/"+file:null,null,box.slice(2))),
    i===145?vehicle.map(([key,title,t])=>figure(title,t,data.proof?root+"a10_"+key+".png":null)):[]
  ];
  const [before,after,actor]=await Promise.all(tasks.map(group=>Promise.all(group)));
  if(token!==epoch)return;
  n=i;mode(zoom);
  $("before").replaceChildren(...before);$("after").replaceChildren(...after);
  $("actor").replaceChildren(...actor);$("layers").hidden=i!==145;
  $("tag").textContent=stamp;
  const count=after.filter(f=>f.dataset.loaded).length;
  $("coverage").textContent=count===4?"同帧 4 路 · "+stamp:count?"本机可见 "+count+" / 4 路 · 其余未验证":"此时刻未验证";
  for(const b of $("frames").children)mark(b,+b.dataset.frame===n);
  stats();$("compare").setAttribute("aria-busy","false");
}
for(const i of data.raw){
  const b=document.createElement("button"),s=document.createElement("span"),e=document.createElement("em");
  b.dataset.frame=i;s.textContent=raw(i);e.textContent=names[i];b.append(s,e);b.onclick=()=>show(i);$("frames").append(b);
}
for(const k of ["all","roi"])$(k).onclick=()=>mode(k);
document.addEventListener("keydown",e=>{
  if(e.altKey||e.metaKey||e.ctrlKey)return;
  if(e.key==="ArrowRight"||e.key==="ArrowLeft"){
    const i=data.raw.indexOf(n)+(e.key==="ArrowRight"?1:-1);e.preventDefault();if(data.raw[i]!=null)show(data.raw[i]);
  }
});
$("status").textContent=data.status;$("result").textContent=data.verdict;
if(data.proof){$("proof").href=data.proof;$("proof").hidden=false}
$("note").textContent="免责声明　"+(data.note?data.note.replace(/^免责声明[　 ]*/,"")+" ":"")+"每次仅使用一个真实时刻，将参考图与目标原生 35K 条件图的同一区域分别复制至 121 帧。ReCam 只生成局部，保留第 61 帧。此诊断无法评价真实运动时序或全幅三目一致性。";
show(n,focus);
</script>
</body></html>
"""


def build(base=GPU, check=False):
    src = json.dumps(data(base), separators=(",",":"), ensure_ascii=False, allow_nan=False).replace("</","<\\/")
    body = PAGE.replace("__DATA__",src).encode()
    dest = base / "qwen.html"
    if not check:
        dest.write_bytes(body)
    if dest.read_bytes() != body:
        raise ValueError("Outdated left-front layer comparison")
    print(dest,len(body),hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    build(check=parser.parse_args().check)
