"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const error = message => { $("error").textContent=message; $("error").hidden=false; };
  const data = window.GPU;
  function evidence(names) {
    $("proofs").replaceChildren();
    for (const name of new Set(names)) {
      const a=document.createElement("a");
      a.href="checks/"+name;
      a.textContent=name;
      a.title="SHA-256 "+data.proofs[name];
      $("proofs").append(a);
    }
  }
  function reportOnly() {
    $("groups").hidden=$("viewer").hidden=true;
    $("offline").hidden=false;
    $("records").open=true;
    for (const b of document.querySelectorAll("#matrix button")) b.disabled=true;
    if (data) evidence(Object.keys(data.proofs));
    else $("offline-note").textContent="未载入本地回放索引。可直接打开实验记录和轨迹核验清单。";
    if ($("zoom").open) $("zoom").close();
  }
  if (!data) { reportOnly(); return; }
  const {cases,groups} = data;
  const titles = {creep:"a9 缓起",park:"自车停车",matched:"同车距对照",side:"机位横移",delete:"a3 删除"};
  const cameras = {front_left:"左前视",front:"正前视",front_right:"右前视",triple:"三目同步",pair:"正前 + 右前",bev:"BEV 轨迹"};
  const stages = {video:"原生视频",probe:"原生关键帧",recam:"ReCam",qwen:"Qwen"};
  const labels = {
    log:"原轨迹",creep05:"a9 前进 0.5 米",creep10:"a9 前进 1 米",
    stop_back05:"自车少走 0.5 米",stop_back10:"自车少走 1 米",
    stop_forward05:"自车多走 0.5 米",stop_forward10:"自车多走 1 米",
    right025:"右移 0.25 米",right05:"右移 0.5 米",left05:"左移 0.5 米",delete_a3:"删除 a3"
  };
  const notes = {
    creep:"raw130–160 · 白色 Mazda a9 从静止缓起，再停车。观察车尾、阴影和新露出的路面。",
    park:"raw010–080 · 调整自车停车位置，之后保留位置差。对比 a9 的投影大小和道路标线。",
    matched:"对比 a9 前进与自车少走相同距离。两组最终车距接近，注意路面与旁车位置。",
    side:"车道内横移 · raw058 偏移最大，raw096 回到原位。raw145 检查左前 a10 和 a1 的外观。",
    delete:"移除右侧黑色轿车 a3 及其投影阴影。观察正前视和右前视的路面与车道线。"
  };
  const defaults = {creep:160,park:160,matched:160,side:58,delete:80};
  const colors = ["#a7bbd2","#7be6cb","#f7c389","#a4b4ff"];
  const pad = n => String(n).padStart(3,"0");
  const count = n => n.toLocaleString("zh-CN");
  const cams = Object.keys(cameras).slice(0,3);
  const pair = ["front","front_right"];
  const caseKeys = Object.values(groups).flat();
  // ReCam is selectable only through its own verified media index. Older
  // manifests supplied a single front output in the recam field.
  const versions = {raw:"ReCam 原版",aligned:"ReCam · 重叠区校正"};
  const release = (k,v) => v==="aligned" ? cases[k]?.aligned : cases[k];
  const streams = (k,v) => release(k,v)?.outputs ||
    (v!=="aligned" && cases[k]?.recam ? {front:cases[k].recam} : {});
  const readyCams = (k,v) => cams.filter(c=>streams(k,v)[c]);
  const covered = (k,v) => readyCams(k,v).length;
  function passes(k,v) {
    const a=release(k,v)?.audit;
    return covered(k,v)===3 && a?.sync_pass===true && a?.cross_view_pass===true;
  }
  const delivered = (k,v) => passes(k,v) && release(k,v)?.readout?.count===199;
  const accepted = k => delivered(k,"raw") || delivered(k,"aligned");
  const preferredVersion = k => delivered(k,"aligned") ? "aligned" : "raw";
  const preferred = list => list.find(accepted) || list.find(k=>covered(k)===3) ||
    list.find(k=>covered(k)) || list[0];
  const members = c => c==="triple" ? cams : c==="pair" ? pair : [c];
  const playable = (k,c,v) => members(c).every(m=>cams.includes(m) && streams(k,v)[m]);
  function recamCamera(k) {
    if (playable(k,"triple")) return "triple";
    if (k==="delete_a3" && playable(k,"pair")) return "pair";
    return streams(k).front ? "front" : readyCams(k)[0] || "triple";
  }
  const shared = (data.keys.delete_a3 || []).filter(i=>pair.every(c=>cases.delete_a3?.qwen?.[c]?.[i]));
  const deleteView = cases.delete_a3?.video ? "video" : shared.length ? "qwen" : "probe";
  const params = new URLSearchParams(location.search);
  const amplitudes = ["05","10"];
  const matched = s => ["creep"+s,"stop_back"+s];
  const choose = (keys,want) => keys.includes(want) ? want : keys[0];
  const isMovie = v => v==="video" || v==="recam";
  function available(g,v) {
    if (g==="matched")
      return ["probe","video"].includes(v) ? amplitudes.flatMap(s =>
        matched(s).every(k => cases[k]?.[v]) ? matched(s) : []) : [];
    return groups[g].filter(k=>cases[k]?.[v==="recam"?"video":v]);
  }
  const views = g => Object.keys(stages).filter(v=>available(g,v).length);
  const present = Object.keys(titles).filter(g=>views(g).length);
  const defaultView = (g,k) => g!=="matched" && accepted(k) ? "recam" :
    g==="delete" ? deleteView : views(g)[0];
  let variant = params.get("case") || (!params.has("group") && !params.has("view") ?
    preferred(caseKeys.filter(k=>covered(k))) : "") || "";
  const inferred = present.find(g=>groups[g]?.includes(variant));
  let group = choose(present,params.get("group") || inferred);
  if (inferred!==group && group!=="matched") variant=preferred(available(group,"recam")) || "";
  let view = params.get("view") || defaultView(group,variant);
  let version = choose([preferredVersion(variant),"raw","aligned"],params.get("version"));
  let framing = params.get("framing")==="full" ? "full" : "match";
  let size = params.has("size") ? (["0.5","05"].includes(params.get("size")) ? "05" : "10")
    : (params.get("case") || "").endsWith("05") ? "05" : "10";
  let cam = params.get("camera") || (view==="recam" ? recamCamera(variant) : group==="delete" ? "pair" : "front");
  let raw = params.has("raw") ? Number(params.get("raw")) : defaults[group];
  if (!Number.isInteger(raw)) raw=defaults[group];
  let items, ticks, panels=[], epoch=0, zoomIndex=0, playing=false, timer=0;
  const canPlay = ()=>isMovie(view) || (group==="delete" && ticks.length>1);

  const totals = Object.values(cases);
  const full = totals.filter(t=>t.video).length;
  const streamCount=caseKeys.reduce((n,k)=>n+covered(k),0);
  $("total").textContent = "原生三目 "+full+"/"+caseKeys.length+" 组 · ReCam "+streamCount+"/"+(caseKeys.length*3)+" 路";
  $("groups").style.setProperty("--groups",present.length);
  function verdict(k,field,v) {
    const value=release(k,v)?.audit?.[field];
    return value===true ? "通过" : value===false ? "未过" : covered(k,v)===3 ? "待验" : "—";
  }
  function openStream(k,c,v) {
    group=present.find(g=>groups[g]?.includes(k));
    variant=k; view="recam"; cam=c; version=v; raw=defaults[group];
    $("coverage").open=false;
    configure();
    $("viewer").scrollIntoView({block:"nearest"});
  }
  $("coverage").hidden=false;
  if (location.hash==="#coverage") $("coverage").open=true;
  if (data.asOf) {
    const job=data.sampling;
    const items=[data.asOf.slice(5)+" 更新"];
    if (job && !playable(job.case,job.camera,"raw"))
      items.push(labels[job.case]+" · "+cameras[job.camera]+" · 第 "+(job.start?2:1)+" 窗 "+job.steps+"/50 步");
    if (cases.delete_a3?.qwenFrames && !playable("delete_a3","front_right","raw") && job?.case!=="delete_a3")
      items.push("a3 右前 · 修复版待采样");
    $("as-of").textContent=items.join("　");
    $("as-of").hidden=false;
  }
  $("progress").textContent="三目交付 "+caseKeys.filter(accepted).length+"/"+caseKeys.length+
    " 组 · 已接入 "+count(streamCount*199)+" 帧";
  const corrections=caseKeys.filter(k=>passes(k,"aligned")).length;
  $("version-counts").hidden=false;
  $("version-counts").textContent="同步与跨视角检查通过 "+caseKeys.filter(k=>passes(k,"raw")||passes(k,"aligned")).length+
    " 组"+(corrections?"，其中校正版 "+corrections+" 组":"")+"。下游读回 199 帧后计入交付，每组计一次。";
  function addRow(k,v) {
    const row=$("matrix").insertRow();
    row.dataset.edit=k;
    row.dataset.version=v;
    function button(label,target) {
      const b=document.createElement("button");
      b.textContent=label;
      b.setAttribute("aria-label",labels[k]+" · "+versions[v]+" · "+cameras[target]);
      if (cases[k].reused?.[target]) b.title="双窗输入逐帧相同，复用"+labels[cases[k].reused[target]]+"的同摄 ReCam";
      b.onclick=()=>openStream(k,target,v);
      row.insertCell().append(b);
    }
    if (covered(k,v)) button(labels[k],recamCamera(k));
    else row.insertCell().textContent=labels[k];
    if (passes(k,"aligned")) {
      const tag=document.createElement("small");
      tag.textContent=v==="aligned" ? "重叠区校正" : "原版";
      row.cells[0].firstChild.append(tag);
    }
    for (const c of cams) {
      if (playable(k,c,v)) button("199",c);
      else row.insertCell().textContent="—";
    }
    for (const field of ["sync_pass","cross_view_pass"]) {
      const td=row.insertCell();
      td.textContent=verdict(k,field,v);
      td.dataset.state=td.textContent;
    }
    const td=row.insertCell();
    if (delivered(k,v)) {
      const link=document.createElement("a");
      link.href="checks/"+release(k,v).readout.file;
      link.textContent="199";
      link.setAttribute("aria-label",labels[k]+" · "+versions[v]+" · 下游读回 199 帧");
      td.append(link);
    } else td.textContent=passes(k,v) ? "待验" : "—";
  }
  for (const k of caseKeys) {
    addRow(k,"raw");
    if (passes(k,"aligned")) addRow(k,"aligned");
  }
  function buttons(id,field,keys,selected,label,onChange) {
    const node=$(id);
    node.hidden=!keys.length;
    node.replaceChildren();
    for (const key of keys) {
      const b=document.createElement("button");
      b.dataset[field]=key;
      b.innerHTML=label(key);
      b.setAttribute("aria-pressed",String(selected===key));
      b.onclick=()=>onChange(key);
      node.append(b);
    }
  }
  function stageLabel(v) {
    if (group!=="delete") return stages[v];
    const item=cases.delete_a3;
    if (v==="video") return "原生视频 · "+Object.keys(item.video.front).length+" 帧";
    if (v==="probe") return "原生关键帧 · "+data.keys.delete_a3.length;
    if (v==="qwen") {
      if (shared.length && !item.qwen[cam]) return "早期 Qwen · "+shared.length+" 对关键帧";
      const frames=item.qwen[cam] || Object.values(item.qwen)[0];
      return "早期 Qwen · "+Object.keys(frames).length+" 张关键帧";
    }
    return stages[v];
  }
  function configure() {
    pause();
    const oldView=view, oldVariant=variant;
    view=choose(views(group),view);
    let list=available(group,view);
    variant=choose(list,variant);
    const selectOne=view==="recam";
    const bySize=!selectOne && ["park","matched"].includes(group);
    const sizes=bySize ? amplitudes.filter(s=>list.some(k=>k.endsWith(s))) : [];
    if (bySize) {
      size=choose(sizes,size);
      list=list.filter(k=>k.endsWith(size));
      variant=choose(list,variant);
    }
    items=selectOne ? [variant] : list;
    if (variant!==oldVariant) version=preferredVersion(variant);
    const qwen=cases[items[0]].qwen;
    const choices=view==="qwen" ? cams.filter(c=>qwen[c]) : [...cams,"triple"];
    if (group==="delete" && (view!=="qwen" || shared.length)) choices.unshift("pair");
    if (!choices.includes(cam)) cam=choose(choices,group==="delete" ? "pair" : "front");
    const unavailable=selectOne && !playable(variant,cam,version);
    const keys=view==="qwen" ? (cam==="pair" ? shared : Object.keys(qwen[cam]).map(Number))
      : group==="matched" ? [160,198] : data.keys[items[0]];
    const cut=release(variant,version)?.cut ?? 99;
    const jumps=view==="recam" ? [...new Set([cut-1,cut,...keys,...(group==="side"?[145]:[])])].sort((a,b)=>a-b) : keys;
    ticks=isMovie(view) ? Array.from({length:199},(_,i)=>i) : keys;
    if (!ticks.includes(raw)) {
      if (oldView!==view && ticks.includes(defaults[group])) raw=defaults[group];
      else raw=ticks.reduce((a,b)=>Math.abs(raw-b)<Math.abs(raw-a) ? b : a);
    }
    buttons("groups","group",present,group,g=>titles[g],g=>{
      if (g===group) return;
      group=g;
      variant=g==="matched" ? "" : preferred(available(g,"recam")) || "";
      version=preferredVersion(variant);
      cam=g==="delete" ? "pair" : cam==="triple" ? cam : "front";
      raw=defaults[g];
      view=defaultView(g,variant);
      if (view==="recam") cam=recamCamera(variant);
      configure();
    });
    buttons("views","view",views(group),view,stageLabel,v=>{
      if(v===view) return;
      view=v;
      if (v==="recam") {
        cam=recamCamera(variant);
      }
      if (group==="delete" && v!=="recam") cam="pair";
      configure();
    });
    buttons("cameras","camera",choices,cam,c=>cameras[c],c=>{cam=c;configure();});
    if (selectOne) for (const b of $("cameras").children) b.disabled=!playable(variant,b.dataset.camera,version);
    buttons("sizes","size",sizes,size,s=>s==="05"?"0.5 米":"1 米",s=>{size=s;configure();});
    buttons("variants","case",selectOne ? list : [],variant,k=>labels[k]+" <small>"+covered(k)+"/3</small>",k=>{
      variant=k;
      version=preferredVersion(k);
      if (!playable(k,cam) || covered(k)===3) cam=recamCamera(k);
      configure();
    });
    const hasCorrection=passes(variant,"aligned");
    buttons("versions","version",selectOne && (hasCorrection || version==="aligned") ? ["raw","aligned"] : [],
      version,v=>versions[v],v=>{version=v;configure();});
    if (selectOne && !hasCorrection && version==="aligned")
      $("versions").querySelector("[data-version=aligned]").disabled=true;
    buttons("framing","framing",selectOne && !unavailable ? ["match","full"] : [],framing,
      f=>f==="match"?"同视场":"完整原图",setFraming);
    buttons("frames","raw",jumps,raw,i=>"<span>raw</span>"+pad(i),i=>{pause();draw(i);});
    for (const id of ["scrub","zoom-scrub"]) {
      $(id).max=ticks.length-1;
      $(id).disabled=ticks.length<2;
    }
    for (const id of ["play","zoom-play"]) $(id).hidden=!canPlay();
    evidence([...items.flatMap(k=>cases[k].proofs),...(selectOne && data.baseline?[data.baseline.proof]:[])]);
    $("native-check").hidden=!selectOne || unavailable;
    if ($("native-check").hidden) $("native-check").open=false;
    $("stream-status").hidden=!selectOne;
    $("pending").hidden=!unavailable;
    $("pending").textContent=unavailable ? labels[variant]+" · "+cameras[cam]+" · "+versions[version]+" 尚未接入。" : "";
    for (const node of [$("timeline"),$("frames"),$("stamp"),$("gallery"),document.querySelector(".guidance")])
      node.hidden=unavailable;
    $("error").hidden=true;
    if (selectOne) {
      const n=covered(variant,version), audit=release(variant,version)?.audit;
      const label=n===1 ? cameras[readyCams(variant,version)[0]]+"单路" : n===3 ? "三路" :
        n===2 ? "双路" : "待接入";
      const report=n===3 ? "同步 "+verdict(variant,"sync_pass",version)+
        " · 跨视角 "+verdict(variant,"cross_view_pass",version) : "待验收";
      const status=$("stream-status");
      status.dataset.state=delivered(variant,version)?"pass":audit && !passes(variant,version)?"failed":"partial";
      status.textContent=labels[variant]+" · "+versions[version]+" · "+label+(n>1?"各 199 帧":n?" 199 帧":"");
      const result=document.createElement("span");
      result.textContent=report;
      status.append(result);
      if (audit) {
        const a=document.createElement("a");
        a.href="checks/"+audit.file;
        a.textContent="验收记录 ↗";
        status.append(a);
      }
      if (delivered(variant,version)) {
        const link=document.createElement("a");
        link.href="checks/"+release(variant,version).readout.file;
        link.className="readout";
        link.textContent="下游读回 199 帧 ↗";
        status.append(link);
      } else if (passes(variant,version)) status.append("待下游读回");
      if (version==="aligned" && hasCorrection && !passes(variant,"raw")) {
        const a=document.createElement("a");
        const raw=cases[variant].audit;
        a.href="checks/"+raw.file;
        a.className="warning";
        a.textContent="原版"+[!raw.sync_pass && "同步", !raw.cross_view_pass && "跨视角"].filter(Boolean).join("、")+"未过 ↗";
        status.append(a);
      }
      if (group==="side") {
        const quality=document.createElement("a");
        quality.href="lateral.html";
        quality.className="quality-link";
        quality.textContent="车道内扰动 · 画质待修复 ↗";
        status.append(quality);
      }
    }
    rebuild();
    if (!unavailable) draw(raw);
  }

  function note(i) {
    const warning=view==="qwen" && i===90 && ["front_right","pair"].includes(cam);
    $("note").dataset.warning=warning;
    if (view!=="qwen") {
      const cut=version==="aligned" ? (cases[variant]?.aligned?.cut??99) : 99;
      return notes[group]+(view==="recam"?" ReCam 上下裁剪，raw"+String(cut).padStart(3,"0")+" 切至第二窗。":"");
    }
    if (warning) return "早期探针 · 右前 raw090 新增两条斜白线，未通过道路标线检查。";
    if (i===70 && ["front","pair"].includes(cam))
      return "正前 raw070 · 车影减轻。请对照白车和皮卡的车底阴影、路面纹理。";
    return cam==="pair" ? "正前与右前同步 · "+shared.length+" 个共同扩散时刻" : "a3 删除 · 固定外观参考";
  }

  function rebuild() {
    ++epoch;
    for (const p of panels) if (p.video) {
      p.video.removeAttribute("src");
      p.video.load();
    }
    panels=[];
    const gallery=$("gallery");
    gallery.replaceChildren();
    delete gallery.dataset.raw;
    $("stamp").textContent="raw"+pad(raw);
    const compare=view==="recam";
    const modes=compare ? ["recam","baseline"] : ["log",...items];
    if (view==="qwen") modes.push(view);
    const chosen=members(cam);
    gallery.style.setProperty("--cols",compare ? chosen.length+1 : cam==="triple" ? 3 : modes.length);
    const native=$("native-gallery");
    native.replaceChildren();
    delete native.dataset.raw;
    native.style.setProperty("--cols",chosen.length);
    gallery.dataset.count=modes.length;
    gallery.dataset.triple=cam==="triple";
    gallery.dataset.pair=cam==="pair";
    gallery.dataset.view=view;
    gallery.dataset.version=view==="recam" ? version : "";
    gallery.dataset.group=group;
    gallery.dataset.variant=items[0];
    gallery.dataset.framing=framing;
    gallery.setAttribute("aria-busy","false");
    if (gallery.hidden) return;
    // Both ReCam rows use one clock and camera order. Native is loaded on demand.
    const layout=compare ? modes.map(k=>["bev",...chosen].map(c=>[k,c]))
      : cam==="pair" ? pair.map(c=>modes.map(k=>[k,c]))
      : modes.map(k=>(cam==="triple" ? cams : [cam]).map(c=>[k,c]));
    if (compare && $("native-check").open) layout.push(chosen.map(c=>[variant,c]));
    for (const row of layout) {
      for (const [k,c] of row) {
        const index=modes.indexOf(k);
        const el=document.createElement("button");
        const diagnostic=compare && !modes.includes(k), bev=c==="bev";
        const title=compare ? (diagnostic ? "35K 原生" : k==="recam" ? "编辑后" : "编辑前")
          : cam==="pair" ? {log:"原轨迹",delete_a3:"原生删除",qwen:"固定参考"}[k]
          : k==="qwen" ? "Qwen · 删除 a3" : labels[k];
        el.className="shot";
        el.dataset.case=k;
        el.dataset.camera=c;
        el.style.setProperty("--tone",k==="recam" ? colors[1] : view==="recam" ? colors[0] : colors[index]);
        el.innerHTML='<span class="imageTitle"><strong>'+title+'</strong><span>'+cameras[c]+'</span></span>'+
          '<canvas width="480" height="320"></canvas><span class="caption"><b></b><span></span></span>';
        const p={k,c,el,title,diagnostic,bev,canvas:el.querySelector("canvas"),caption:el.querySelector(".caption")};
        if (bev) {
          p.canvas.width=832;
          p.canvas.height=480;
        } else if (isMovie(view)) {
          const v=p.video=document.createElement("video");
          v.muted=true;
          v.playsInline=true;
          v.preload="auto";
          v.src=k==="log" ? data.log_video[c] : k==="recam" ? streams(items[0],version)[c] :
            k==="baseline" ? data.baseline.files[c] : cases[k].files[c];
        }
        const idx=panels.length;
        el.onclick=()=>{
          if (gallery.getAttribute("aria-busy")==="true" || !gallery.dataset.raw) return;
          pause(); zoomIndex=idx; $("zoom").showModal(); zoom();
        };
        panels.push(p);
        (diagnostic ? native : gallery).append(el);
      }
    }
  }
  function picture(p,i) {
    const im=new Image();
    im.src=p.k==="log" ? data.log_still[p.c][i] : p.k==="qwen" ?
      cases.delete_a3.qwen[p.c][i] : cases[p.k].probe[p.c][i].src;
    return im.decode().then(()=>im);
  }
  function seek(v,i) {
    return new Promise((resolve,reject)=>{
      const t=(i+.25)/10;
      function finish() {
        clearTimeout(deadline);
        v.removeEventListener("seeked",finish);
        v.removeEventListener("error",finish);
        if (!v.error && !v.seeking && v.readyState>=2 && Math.abs(v.currentTime-t)<.005) resolve(v);
        else reject(new Error(v.src));
      }
      const deadline=setTimeout(finish,12000);
      if (v.error || (v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-t)<.005)) return finish();
      v.addEventListener("seeked",finish);
      v.addEventListener("error",finish);
      v.currentTime=t;
    });
  }
  function metrics(p,i) {
    const {k,c}=p;
    if (p.bev) {
      const edited=k==="recam", item=cases[variant];
      const gap=(edited?item.gaps:data.log_gaps)[i];
      const delta=edited?(item.offsets?.[i]||0):0;
      const stamp=group==="delete" ? (edited?"a3 已删除":"a3 在场")
        : group==="side" ? (delta>0?"右移 ":delta<0?"左移 ":"横移 ")+Math.abs(delta).toFixed(2)+" m"
        : "车距 "+gap.toFixed(2)+" m";
      const role=group==="delete" ? "同帧在场名单" : group==="side" ? "自车轨迹" : labels[variant];
      return [stamp,edited ? role : "原轨迹"];
    }
    if (k==="baseline")
      return ["未编辑 ReCam","实拍 + 35K"];
    if (k==="recam") {
      const item=cases[items[0]];
      const qwen=item.inputMethods?.[c]==="qwen" && (item.qwenFrames?.[c]?.[i] ?? true);
      const label=item.reused?.[c] ? "ReCam · 同摄双窗复用" : qwen ? "Qwen + ReCam" : "35K + ReCam";
      return [label,"832 × 480 · "+(i<(release(items[0],version)?.cut??99)?"第一窗":"第二窗")];
    }
    if (k==="qwen") return ["固定外观参考",c==="front_right" && i===90 ? "新增斜白线" : "静态层修复"];
    const log=k==="log";
    const row=cases[log ? items[0] : k][isMovie(view)?"video":"probe"][c][i];
    const prefix=log?"log_":"";
    const pixels=key=>count(row[prefix+key+"_pixels"])+" px";
    const changes=log ? "S1 原生" : "变化 "+count(row.changed)+" px";
    if (group==="delete") return ["a3 归属 "+pixels("a3"),changes];
    if (group==="side") {
      const d=log?0:cases[k].offsets[i];
      return [d===0?"横移 0 m":(d>0?"向右 ":"向左 ")+Math.abs(d).toFixed(2)+" m",changes];
    }
    return ["车距 "+(log?data.log_gaps:cases[k].gaps)[i].toFixed(2)+" m","a9 归属 "+pixels("a9")];
  }
  function paint(canvas,source,crop=false) {
    if (crop) {
      // Match the extent of the official resize and crop. The canvas clips
      // rows outside [38, 518), with no changes to the encoded media.
      canvas.width=832;
      canvas.height=480;
      canvas.getContext("2d").drawImage(source,0,-38,832,555);
      return;
    }
    canvas.width=source.videoWidth || source.naturalWidth || source.width;
    canvas.height=source.videoHeight || source.naturalHeight || source.height;
    canvas.getContext("2d").drawImage(source,0,0);
  }
  function paintPanel(p,source,i) {
    if (p.bev) {
      window.drawSceneBev(p.canvas,variant,i,p.k==="recam");
      return;
    }
    paint(p.canvas,source,p.diagnostic && framing==="match");
  }
  function setFraming(next) {
    framing=next;
    $("gallery").dataset.framing=framing;
    for (const b of $("framing").children)
      b.setAttribute("aria-pressed",String(b.dataset.framing===next));
    // An outstanding seek will paint all panels together with the new choice.
    if ($("gallery").getAttribute("aria-busy")==="true" || !$("error").hidden) return;
    for (const p of panels) if (p.diagnostic) paintPanel(p,p.video);
  }
  function zoom() {
    const p=panels[zoomIndex];
    paint($("zoom-image"),p.canvas);
    const framingLabel=p.diagnostic ? (framing==="match"?" · 同视场裁剪":" · 完整原图") : "";
    $("zoom-title").textContent=p.title+" · "+cameras[p.c]+framingLabel;
    $("zoom-caption").textContent=Array.from(p.caption.children,n=>n.textContent).join(" · ");
    $("zoom-stamp").textContent="raw"+pad(Number($("gallery").dataset.raw));
  }
  async function draw(i) {
    const seq=++epoch;
    raw=i;
    const gallery=$("gallery");
    const start=performance.now();
    gallery.setAttribute("aria-busy","true");
    $("error").hidden=true;
    try {
      const sources=await Promise.all(panels.map(p=>p.bev?null:p.video?seek(p.video,i):picture(p,i)));
      if (seq!==epoch) return;
      const stats=panels.map(p=>metrics(p,i));
      for (const [idx,p] of panels.entries()) {
        paintPanel(p,sources[idx],i);
        p.caption.firstChild.textContent=stats[idx][0];
        p.caption.lastChild.textContent=stats[idx][1];
        p.el.dataset.raw=i;
      }
      gallery.dataset.raw=i;
      if ($("native-gallery").childElementCount) $("native-gallery").dataset.raw=i;
      $("note").textContent=note(i);
      const pos=ticks.indexOf(i);
      $("prev").disabled=!pos;
      $("next").disabled=pos===ticks.length-1;
      $("stamp").innerHTML="raw"+pad(i)+"<small>"+(i/10).toFixed(1)+" 秒 · "+
        (isMovie(view)?"199 帧 / 10 Hz":ticks.length+" 个时刻"+(canPlay()?" · 每秒一张":""))+"</small>";
      for (const id of ["scrub","zoom-scrub"]) {
        $(id).value=pos;
        $(id).setAttribute("aria-valuetext","raw"+pad(i));
      }
      for (const b of $("frames").children) b.setAttribute("aria-pressed",String(+b.dataset.raw===i));
      gallery.setAttribute("aria-busy","false");
      if ($("zoom").open) zoom();
      if (playing && pos===ticks.length-1) pause();
      if (playing) timer=setTimeout(()=>draw(ticks[pos+1]),Math.max(0,(isMovie(view)?100:1000)-(performance.now()-start)));
    } catch (e) {
      if (seq!==epoch) return;
      pause();
      gallery.setAttribute("aria-busy","false");
      const sample=Object.values(data.log_still.front || {})[0];
      if (sample) {
        const test=new Image();
        test.src=sample;
        const absent=await test.decode().then(()=>false,()=>true);
        if (seq!==epoch) return;
        if (absent) { reportOnly(); return; }
      }
      error("raw"+pad(i)+" 解码失败，请检查媒体文件。");
      console.error(e);
    }
  }
  function pause() {
    clearTimeout(timer);
    playing=false;
    $("play").textContent=$("zoom-play").textContent="播放";
  }
  function toggle() {
    if (!canPlay()) return;
    if (playing) return pause();
    playing=true;
    $("play").textContent=$("zoom-play").textContent="暂停";
    draw(raw===ticks[ticks.length-1]?ticks[0]:raw);
  }
  function advance(d) {
    pause();
    if ($("gallery").hidden) return;
    const next=ticks[ticks.indexOf(raw)+d];
    if (next!==undefined) draw(next);
  }
  function rotate(d) {
    zoomIndex=(zoomIndex+d+panels.length)%panels.length;
    zoom();
  }
  $("native-check").ontoggle=()=>{
    if (view!=="recam" || $("gallery").hidden ||
        $("native-check").open===Boolean($("native-gallery").childElementCount)) return;
    pause();
    rebuild();
    draw(raw);
  };
  $("play").onclick=$("zoom-play").onclick=toggle;
  $("prev").onclick=()=>advance(-1);
  $("next").onclick=()=>advance(1);
  $("before").onclick=()=>rotate(-1);
  $("after").onclick=()=>rotate(1);
  $("close").onclick=()=>$("zoom").close();
  $("zoom").onclose=pause;
  for (const id of ["scrub","zoom-scrub"]) $(id).oninput=e=>{pause();draw(ticks[+e.target.value]);};
  document.addEventListener("visibilitychange",()=>{if (document.hidden) pause();});
  document.addEventListener("keydown",e=>{
    if (e.target.type==="range" || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key==="ArrowLeft" || e.key==="ArrowRight") {
      e.preventDefault();
      advance(e.key==="ArrowLeft"?-1:1);
    }
  });
  configure();
})();
