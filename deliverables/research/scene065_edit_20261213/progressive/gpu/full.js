"use strict";
(() => {
const $=id=>document.getElementById(id), {status:s,groups,tasks}=window.R04;
const cams=["front_left","front","front_right"], names=["BEV 轨迹","左前视","正前视","右前视"];
const cases={right10:"右移 1 米再回正",right025:"右移 0.25 米再回正",fixed10:"固定右移 1 米"};
if(groups.a7_delete)cases.a7_delete="a7 删除";
const modes={aligned:"ReCam · 校正",raw:"ReCam · 原版",native:"35K 原生"};
const fmt=i=>"raw"+String(i).padStart(3,"0");
const params=new URLSearchParams(location.search);
let key=Object.hasOwn(groups,params.get("case"))?params.get("case"):"right10",mode,playing=false,timer;
let wanted=params.has("raw")?Math.min(198,Math.max(0,Math.round(Number(params.get("raw"))||0))):58,rendered=-1;
let stamp=0,slots=[],busy=false;
function buttons(id,values,selected,select,active=()=>true) {
 const target=$(id);target.replaceChildren();
 Object.entries(values).forEach(([k,v])=>{
  const b=document.createElement("button");b.textContent=v;b.dataset.key=k;
  b.setAttribute("aria-pressed",String(k===selected)); b.disabled=!active(k);
  b.onclick=()=>{if(!b.disabled)select(k)};target.append(b);
 });
}
function panel(id,source,edited,j) {
 const fig=document.createElement("figure"),title=document.createElement("div"),canvas=document.createElement("canvas");
 fig.className="panel";title.className="title";title.innerHTML="<b>"+(edited?"编辑后":"编辑前")+"</b><span>"+names[j]+"</span>";
 canvas.width=832;canvas.height=480;
 canvas.onclick=()=>document.fullscreenElement?document.exitFullscreen():fig.requestFullscreen();
 fig.append(title,canvas);$(id).append(fig);
 const item={canvas,edited,source};
 if(source){
  const v=document.createElement("video");v.muted=true;v.playsInline=true;v.preload="auto";v.src=source;
  item.video=v;
 }
 slots.push(item);
}
function gallery(id,k){
 for(const edit of [true,false]){
  panel(id,null,edit,0);
  cams.forEach((c,j)=>panel(id,edit?groups[key].videos[k][c]:k==="native"&&groups[key].videos.base?groups[key].videos.base[c]:"media/"+(k==="native"?"log_"+c+"_native":"unedited_"+c+"_recam")+".mp4",edit,j+1));
 }
}
function seek(v,i){
 return new Promise((resolve,reject)=>{
  const t=(i+.25)/10;
  function done(){
   clearTimeout(wait);
   for(const ev of ["seeked","error","abort"])v.removeEventListener(ev,done);
   if(!v.error && !v.seeking && v.readyState>=2 && Math.abs(v.currentTime-t)<.004)resolve();
   else reject(new Error("Media unavailable"));
  }
  const wait=setTimeout(done,12500);
  if(v.error||(!v.seeking&&v.readyState>=2&&Math.abs(v.currentTime-t)<.004))return done();
  for(const ev of ["seeked","error","abort"])v.addEventListener(ev,done);
  v.currentTime=t;
 });
}
function stop(){playing=false;clearTimeout(timer);$("play").textContent="播放"}
async function paint(){
 if(busy)return;
 busy=true;
 let rev=stamp,i=wanted;const t=performance.now();
 try{
  await Promise.all(slots.filter(p=>p.video).map(p=>seek(p.video,i)));
  // Wait for the first decoded surfaces without requiring privileged canvas reads.
  if(rendered<0)await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
  if(rev!==stamp||i!==wanted)return;
  for(const {canvas,video,edited} of slots){
   if(!video){window.drawSceneBev(canvas,key,i,edited); continue}
   const g=canvas.getContext("2d",{willReadFrequently:true});
   if(video.videoWidth===480)g.drawImage(video,0,-38,832,555);
   else g.drawImage(video,0,0,832,480);
  }
  rendered=i;
  $("views").dataset.raw=String(i);$("views").classList.remove("reveal");
  $("raw").textContent=fmt(i);$("slider").value=i;
  $("phase").textContent=(i/10).toFixed(1)+" 秒　·　"+(key==="a7_delete"?"a7 已移除":"右移 "+groups[key].rows[i][2].toFixed(2)+" m");
  const audit=groups[key].reviews?.[mode];
  if(audit){
   const tag=[audit.sync_times.includes(i)?"同步":"",audit.times.includes(i)?"跨视角":""].filter(Boolean);
   $("auditText").textContent="同步"+(audit.sync?"通过":"告警 "+audit.sync_times.length+" 帧")+"　·　跨视角"+(audit.cross?"通过":"告警 "+audit.issues+" 项，涉及 "+audit.times.length+" 帧")+(tag.length?"　·　"+fmt(i)+" "+tag.join("、")+"告警":"");
   $("auditText").className=tag.length?"warn":"";
  }
  $("offline").hidden=true;
  for(const b of $("keys").children)b.setAttribute("aria-pressed",String(b.textContent.startsWith(fmt(i))));
 }catch(e){if(rev===stamp){console.error(e);stop();$("offline").hidden=false}}
 finally{
  busy=false;
  if(rev!==stamp||i!==wanted)paint();
  else if(playing){if(i===198)stop();else timer=setTimeout(()=>{wanted=i+1;paint()},Math.max(0,100-(performance.now()-t)))}
 }
}
function select(i){stop();wanted=Math.min(198,Math.max(0,+i));paint()}
function checkAppearance(c){
 const d=window.R04.appearance[c],t=$("quality").tBodies[0];
 $("quality").closest("details").hidden=!d;
 if(!d)return;
 t.replaceChildren();
 $("appearance").href="checks/tri_full_appearance_"+c+"_"+d.phase+".json";
 const names={photo:"原位实拍",unedited:"未编辑 ReCam",target:"横移 35K",old:"原横移 ReCam",source:"新外观源",raw:"新横移 ReCam",aligned:"新横移 ReCam · 校正",joint:"构图与灯杆修复"};
 const out=$("releaseCheck");
 out.hidden=!d.wall;
 if(d.wall){
  const a=d.wall.original,b=d.wall.final;
  out.replaceChildren();
  const note=document.createElement("span");
  note.textContent="右前 raw048–064　参考构图锁定 "+a.locked+" → "+b.locked+" 帧，墙沿最大额外跳动 "+a.wall+" → "+b.wall+" px，屋顶 "+a.roof+" → "+b.roof+" px";
  out.append(note);
  for(const [k,title] of [["left","左前测量"],["review","右前测量"],["joint_readback","三目读回"]]){
   const link=document.createElement("a"); link.href="checks/"+d.prefix+k+".json"; link.textContent=title+" ↗"; out.append(link);
  }
 }
 for(const [k,label] of Object.entries(names)){
  const p=d.pole[k],v=d.vehicle[k];
  if(!p&&!["raw","source"].includes(k))continue;
  const r=t.insertRow();
  const vals=p?[label,p.reliable?p.x_px.toFixed(1)+" px":"未检出",p.reliable&&Number.isFinite(p.target_error_px)&&["old","source","raw","aligned","joint"].includes(k)?p.target_error_px.toFixed(2)+" px":"—",v.cyan.toFixed(2)+"%",v.mae.toFixed(2)]:[label,"待生成","—","—","—"];
  if(!p&&k==="source"&&c==="right10")vals.splice(0,3,label+" · 单帧","93.6 px","0.06 px");
  vals.forEach(x=>r.insertCell().textContent=x);
 }
}
function init(c,prefer){
 stop();stamp++;rendered=-1;
 for(const p of slots){
  if(p.video){p.video.removeAttribute("src");p.video.load()}
  p.canvas.width=p.canvas.height=0;
 }
 slots=[];key=c;const g=groups[c],state=s.groups[c];
 $("probe").hidden=c!=="right10";
 $("poleTest").hidden=!["right10","right025"].includes(c);
 if(!$("poleTest").hidden){
  const quarter=c==="right025";
  $("poleGrid").replaceChildren();
  $("poleScore").textContent=(quarter?"0.25 米 · 调整 14 帧 · raw058 杆轴误差 29.10 → 0.22 px":"1 米 · 调整 15 帧 · raw058 杆轴误差 11.71 → 0.08 px");
  for(const [file,label] of [["full_"+c+"_01_front_left_58_raw","ReCam 原版"],[c+"_pole058","首次校正 · 右侧残影"],[c+"_clean058","校正位置与背景"]]){
   const a=document.createElement("a"),img=new Image();
   img.alt=label;img.loading="lazy";img.style.cssText="display:block;width:100%;margin:6px 0";
   img.src="media/r04_preview/"+file+".png";a.href=img.src;
   a.append(img,label);$("poleGrid").append(a);
  }
 }
 $("zoom").hidden=c!=="right10";
 const review=window.R04.clips?.[c], table=$("motion").tBodies[0];
 $("clip").hidden=!review;
 table.replaceChildren();
 cams.forEach((cam,i)=>{
  const result=review?.[cam];if(!result)return;
  const data=result.summary, s=data.source, r=table.insertRow();
  const residual=k=>data[k]?.median_mae.toFixed(2)||"—";
  for(const x of [names[i+1],...["condition","source","raw","aligned"].map(residual),
    s.pole_pairs?s.pole_max_px.toFixed(2)+" px · "+s.pole_pairs+" 帧":"—"])r.insertCell().textContent=x;
  const cell=r.insertCell(), trial=result.exposure;
  if(trial){
   const l=document.createElement("a");
   l.href="checks/"+trial.src+".json";
   l.textContent=trial.summary.source.peak_mae.toFixed(2)+" → "+trial.summary.candidate.peak_mae.toFixed(2);
   const ids=trial.raws.map(fmt).join("、");
   cell.append(l,document.createElement("br"),ids||"无调整");
  }else cell.textContent="—";
  const a=document.createElement("a");a.href="checks/"+result.src+".json";
  a.textContent="逐帧 ↗";r.insertCell().append(a);
 });
 checkAppearance(c);
 mode=g.videos[prefer]?prefer:g.selected||Object.keys(modes).find(k=>g.videos[k]);
 $("views").replaceChildren();$("nativeViews").replaceChildren();
 $("views").classList.add("reveal");
 $("native").hidden=mode==="native";
 $("caption").textContent=mode==="native"?"上下均为 35K 原生 · 同一裁剪范围":"上方为新链路 ReCam，下方为未编辑实拍参考 ReCam";
 const count=state?Object.values(state.cameras).reduce((a,v)=>a+v.predictions,0):0;
 $("stats").innerHTML="<b>35K　199 × 3</b><span>"+(state?"Qwen 8 步　"+count+" / 225":"固定偏移 · 原生对照")+"</span><span>"+(c==="fixed10"?"全程保留横移和原车姿态":"raw058 达峰 · raw096 回正")+"</span>"+(c==="right10"?"<span>与 a17 的扫掠间距下界 0.274 米</span>":"")+"<a href='"+g.receipt+"'>逐帧回执 ↗</a>";
 if(c==="a7_delete"){
  $("stats").innerHTML="<b>35K　199 × 3</b><span>左前复用完整双窗　·　正前保留原整图　·　右前单独生成</span><a href='"+g.receipt+"'>核验记录 ↗</a>";
  if(mode!=="native")$("caption").textContent="上方为删车后 ReCam，下方为未编辑 ReCam";
 }
 buttons("choose",cases,c,x=>init(x));
 const opts={...modes};
 if(g.videos.overlap)opts.overlap="35K 重叠区约束";
 if(g.videos.guard)opts.guard="构图修复 · ReCam";
 if(g.videos.guardAligned)opts.guardAligned="构图修复 · 校正";
 if(g.videos.guardOverlap)opts.guardOverlap="构图修复 · 35K 约束";
 if(g.videos.guardJoin)opts.guardJoin="构图修复 · 统一接窗";
 if(g.videos.guardJoint)opts.guardJoint="构图与灯杆修复";
 const ordered=[...new Set([g.selected,"raw","native",...Object.keys(opts)])].filter(k=>g.videos[k]);
 buttons("modes",Object.fromEntries(ordered.map(k=>[k,opts[k]])),mode,m=>init(c,m));
 if(ordered.length>3){
  const details=document.createElement("details"),summary=document.createElement("summary");
  details.style.cssText="border:0;padding:3px;margin:0;max-width:100%";
  summary.textContent="中间版本";
  summary.style.fontSize="13px";
  const older=document.createElement("div");older.className="segment";
  const prior=Array.from($("modes").children).slice(3);
  details.open=prior.some(b=>b.dataset.key===mode);
  older.append(...prior);details.append(summary,older);$("modes").append(details);
 }
 if(mode.startsWith("guard"))$("caption").textContent="上方为右前视独立重采样"+(mode==="guardJoint"?"与左前灯杆修复":"")+" · 下方为原轨 ReCam";
 const check=g.reviews?.[mode];
 $("auditLine").hidden=!check;
 if(check){
  if(!(check.sync&&check.cross))$("caption").textContent+="　·　工程告警，仅供回放";
  if(Number.isInteger(check.cut))$("caption").textContent+="　·　第二窗从 "+fmt(check.cut)+" 开始";
  const ids=[...new Set([...check.times,...check.sync_times])].sort((a,b)=>a-b);
  $("auditDoc").href=check.file;$("nextIssue").hidden=!ids.length;
  $("nextIssue").onclick=()=>select(ids.find(i=>i>wanted)??ids[0]);
 }
 buttons("keys",Object.fromEntries((c==="a7_delete"?[0,7,8,88,93,99,100,119,145,198]:[0,20,39,58,77,96,99,145,198]).map(i=>[i,fmt(i)])),String(wanted),select);
 gallery("views",mode);
 if(mode!=="native"&&$("native").open)gallery("nativeViews","native");
 paint();
}
function filter(k){
 buttons("filters",{all:"全部",P0:"P0",P1:"P1",对照:"对照"},k,filter);
 const tbody=$("cases").tBodies[0];tbody.replaceChildren();
 tasks.filter(t=>k==="all"||t.level===k).forEach(t=>{
  const row=tbody.insertRow();
  for(const x of [t.key+" · "+t.level,t.name,t.done||"待验证",t.gap||"见需求表"])row.insertCell().textContent=x;
  if(t.native){
   const small=document.createElement("small");small.style.display="block";
   small.textContent="三目全段复测　"+t.native.done+" / "+t.native.total;
   row.cells[1].append(small);
  }
  const a=document.createElement("a");a.href=t.src?"checks/"+t.src+".json":"../../../scene065_closed_loop_matrix_20261214/index.html#"+t.key;
  a.textContent=t.src?"回执 ↗":"需求 ↗";row.insertCell().append(a);
 });
}
for(const [c,g] of Object.entries(groups)){
 const t=s.groups[c],r=$("runs").tBodies[0].insertRow();
 if(c==="a7_delete"){
  window.SCENE_BEV.cases[c]={target:"a7",kind:"delete",rows:g.rows};
  const job=s.r16||{},st=job.stage,j=job.task?.[0];
  const step=j&&j.total?" · "+j.step+"/"+j.total:"";
  const right=g.audit.verified?"199 / 199":st==="sampling"?(job.mode==="formal"?"第 "+(job.start===0?1:2)+" 窗":"试跑")+step:
    st==="waiting_for_r04"?"横移之后":st==="review"?"正在核验":st==="incomplete"?"需排查":"输入已备";
  const review=g.audit.verified?(g.passed?"通过 · 199 组":"告警 · 仅回放"):"待验";
  for(const v of [cases[c],"597 / 597","既有固定参考","199 · 复用","199 · 已有",right,review])r.insertCell().textContent=v;
  continue
 }
 window.SCENE_BEV.cases[c]={target:"ego",kind:"lateral",rows:g.rows};
 const served=t?.readback;
 const x=served?.frames?(g.passed?"通过 · 199 组":"告警 · 仅回放"):(t?"待验":"原生对照");
 const n=t?cams.reduce((a,k)=>a+t.cameras[k].predictions,0):0;
 const progress=cam=>{
  if(!t)return "—";
  const a=t.cameras[cam],j=a.current[0];
  if(a.video)return "199 / 199";
  if(j)return (j.phase==="formal"?"第 "+(j.window==="0"?1:2)+" 窗":"试跑")+" · "+j.step+"/"+j.total;
  return a.windows.length?"1 / 2 窗":"待生成";
 };
 for(const v of [cases[c],"597 / 597",t?n+" / 225":"—",...cams.map(progress),x])r.insertCell().textContent=v;
 if(t){
  const progressLabel=document.createElement("small");
  progressLabel.style.display="block";
  progressLabel.textContent="左 / 中 / 右　"+cams.map(k=>t.cameras[k].predictions).join(" / ");
  r.cells[2].append(progressLabel);
  for(const [id,label] of Object.entries({four:"四帧",replay:"冷重放",clip:"连续 17 帧",full:"全段合成",gate:"ReCam 复验"})){
   if(!(id==="gate"?t.gate:t.stages[id]))continue;
   const a=document.createElement("a");
   a.href="checks/tri_full_"+c+"_"+id+".json";
   a.style.cssText="display:inline-block;font-size:12px;margin:6px 9px 0 0";
   a.textContent=label+" ↗";r.cells[2].append(a);
  }
 }
}
for(const [k,title] of [["tri","35K 目标"],["source","8 步合成源"],["soft","平滑修复试验"]]){
 const div=document.createElement("div");
 div.textContent=title;
 for(const raw of [55,56]){
  const a=document.createElement("a"),img=new Image();
  img.alt="右前视 "+fmt(raw)+" · "+title;
  img.loading="lazy";img.style.cssText="display:block;width:100%;margin:5px 0";
  img.src="media/r04_preview/right10_front_right_"+raw+"_"+(raw===56&&k==="soft"?"source":k)+".png";
  a.href=img.src;a.append(img,fmt(raw));div.append(a);
 }
 $("wall").append(div);
}
for(const [k,z] of Object.entries(window.R04.zoom||{})){
 const row=$("walls").tBodies[0].insertRow();
 const mag=x=>x==null?"不可测":Math.abs(x)+" px";
 for(const x of [{raw:"原合成源 → ReCam",aligned:"ReCam 重叠区校正",full:"平滑修复 · 生成前",guard:"构图修复 → ReCam",guardAligned:"构图修复 → ReCam 校正"}[k],z.locked+" 帧",mag(z.wall),mag(z.roof)])row.insertCell().textContent=x;
 $("fullZoom").hidden=false;
}
for(const [tag,title] of [["tri","35K 目标"],["full_right10_01","ReCam 首版"],["full_guard01","构图修复后 ReCam"]]){
 if(tag==="full_guard01"&&!window.R04.zoom?.guard)continue;
 const div=document.createElement("div");div.textContent=title;
 for(const i of [55,56]){
  const a=document.createElement("a"),img=new Image();
  img.loading="lazy";img.alt=fmt(i)+" · "+title;img.style.cssText="display:block;width:100%;margin:5px 0";
  img.src="media/r04_preview/"+(tag==="tri"?"right10_front_right_"+i+"_tri":tag+"_front_right_"+i+"_raw")+".png";
  a.href=img.src;a.append(img,fmt(i));div.append(a);
 }
 $("outputWall").append(div);
}
if(window.R04.zoom?.guard){
 const a=document.createElement("a");a.textContent="构图修复复测 ↗";a.href="checks/tri_full_guard_zoom.json";$("fullZoom").after(a);
}
for(const [k,title] of [["tri","raw039 · 35K 目标"],["source","8 步合成源"],["color_pilot","同帧静态细节迁移"]]){
 const a=document.createElement("a"),img=new Image();
 img.alt=title;img.loading="lazy";img.style.cssText="display:block;width:100%;margin:5px 0";
 img.src="media/r04_preview/right10_front_right_39_"+k+".png";a.href=img.src;
 a.append(img,title);$("donor").append(a);
}
const arm=s.guard||{}, g=groups.right10?.guard;
const detail=arm.task?.[0], label=({prepared:"199 张输入已备",waiting_for_r16:"已排在 a7 之后",awaiting_gpu:"等待显卡",sampling:"正式采样或重放",review:"三目核验中",incomplete:"需排查"})[arm.stage];
$("guardPhase").textContent="构图修复 · 右前 ReCam　"+(groups.right10?.passed?"组合版三目工程通过":g?(g.review_only?"独立重跑仍有工程告警":"三目工程检查通过"):(label||"准备中"))+(detail?.total?"　"+detail.step+" / "+detail.total+" 步":"");
if(g){
 const link=document.createElement("a");link.href=groups.right10?.passed?"checks/tri_full_guard_joint_readback.json":"checks/tri_full_guard_readback.json";link.textContent="　三目读回 ↗";$("guardPhase").append(link);
}
const current=s.state;
const vision=window.R04.vision||[];
$("follow").hidden=!vision.length;
for(const row of vision){
 const tr=$("driving").tBodies[0].insertRow(), ready="certified" in row;
 const values=[row.delay+" 帧",row.branch==="base"?"原轨":"制动",row.contact==null?"无":"raw"+row.contact.toFixed(2),
  ready?(row.certified?"无接触":"待复核"):"待复测",ready?row.front.toFixed(3)+" m":"—",ready?row.rear.toFixed(3)+" m":"—",ready?(row.screen?"通过":"未通过"):"—"];
 values.forEach(x=>tr.insertCell().textContent=x);
 if(ready){$("guard").hidden=false;tr.cells[6].className=row.screen?"selected":"warn"}
}
for(const run of window.R04.vision_versions||[]){
 const line=document.createElement("p"),a=document.createElement("a");
 line.textContent=run.done+run.gap+"　";a.href="checks/"+run.src+".json";
 a.textContent="试验回执 ↗";line.append(a);$("marginStats").append(line);
 const table=$("driving");
 table.tHead.rows[0].insertAdjacentHTML("beforeend","<th>"+run.margin.toFixed(2)+" 米 · 前距 / 后距</th>");
 vision.forEach((old,j)=>{
  const t=run.runs[old.branch+"_d"+old.delay],cell=table.tBodies[0].rows[j].insertCell();
  if(!t){cell.textContent="未扩组";return}
  cell.textContent=t.front.toFixed(3)+" / "+t.rear.toFixed(3)+" m";
  cell.className=t.certified&&t.screen?"selected":"warn";
 });
}
const prev=Object.keys(window.R04.existing),prior=s.earlier.delete_a3.current?.progress[0];
const revision=prev.includes("delete_a3")?"a3 删除已通过":prior?"a3 右前视第 "+(+prior.window===0?1:2)+" 窗 "+prior.step+" / "+prior.total+" 步":"a3 修订版待复核";
$("older").textContent="既有十组中 "+prev.length+" 组通过三目工程检查　·　"+revision;
const grid=window.R04.grid;
const coverage=s.grid?.cameras;
const complete=coverage?coverage.front.filter(k=>cams.every(c=>coverage[c].includes(k))).length:0;
$("coverage").textContent=grid.verified?"51 条分支的 199 个时刻已核对。共 "+grid.query_count+" 路原生查询，"+grid.distinct_camera_calls+" 次独立渲染。":"状态接口已覆盖 51 条分支，每条 199 个时刻。三目原生全段复测进度为 "+complete+" / 51。";
if(grid.verified){const l=document.createElement("a");l.href="checks/tri_full_grid.json";l.textContent="五层核验 ↗";$("coverage").append(l)}
for(const [c,review] of Object.entries(window.R04.geometry||{})){
 if(!review.front)continue;
 const a=document.createElement("a");a.style.display="block";
 a.href="checks/tri_full_"+c+"_geom_full.json";
 a.textContent=cases[c]+" · 左中右构图告警 "+cams.map(k=>review[k].rejected.length).join(" / ")+" 帧 ↗";
 $("clip").append(a);
}
const now=!current.alive&&!["finished","review_only","incomplete"].includes(current.status)?"队列待复核":
 current.status==="waiting_for_earlier_jobs"?(s.early?.stage==="four"?"1 米 · Qwen 首批生成中":s.a3_revision==="sampling"?"a3 右前视采样中":"等待已有任务"):
 current.status==="executing"?cases[current.case]+" · "+(current.stage.startsWith("turbo")?({turbo_four:"Qwen 四帧",turbo_replay:"Qwen 冷重放",turbo_clip:"Qwen 连续 17 帧",turbo_full:"Qwen 全段生成"}[current.stage]||"Qwen 生成"):current.stage.startsWith("recam")?"ReCam 采样":current.stage==="audit"?"三目核验":"输入预检"):
 current.status==="auditing"?"三目验收中":current.status==="finished"?"队列结束":current.status==="review_only"?"工程告警 · 仅回放":current.status==="incomplete"?"部分任务需复核":"准备中";
const ready=Object.values(groups).filter(group=>group.passed).length;
$("stamp").textContent=(ready?ready+" / 3 组三目工程通过":now)+"　·　"+new Date(s.asof*1000).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false})+" UTC+8";
$("slider").oninput=e=>select(e.target.value);$("prev").onclick=()=>select(wanted-1);$("next").onclick=()=>select(wanted+1);
$("play").onclick=()=>{if(playing)return stop();playing=true;$("play").textContent="暂停";if(wanted===198)wanted=0;paint()};
$("native").ontoggle=()=>{if(mode!=="native")init(key,mode)};
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();select(wanted+(e.key==="ArrowRight"?1:-1))}});
filter("all");init(key,params.get("mode"));
function openDetail(){
 const link=$(location.hash.slice(1));
 if(link?.tagName==="DETAILS"&&!link.hidden){link.open=true;link.scrollIntoView()}
}
addEventListener("hashchange",openDetail);
openDetail();
})();
