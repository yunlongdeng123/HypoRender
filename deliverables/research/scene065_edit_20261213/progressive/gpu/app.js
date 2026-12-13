"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const error = message => { $("error").textContent=message; $("error").hidden=false; };
  const data = window.GPU;
  function evidence(names) {
    $("proofs").replaceChildren();
    for (const name of names) {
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
    if (data) evidence(Object.keys(data.proofs));
    else $("offline-note").textContent="未载入本地回放索引。可直接打开实验记录和轨迹核验清单。";
    if ($("zoom").open) $("zoom").close();
  }
  if (!data) { reportOnly(); return; }
  const {cases,groups} = data;
  const titles = {creep:"a9 缓起",park:"自车停车",matched:"同车距对照",side:"机位横移",delete:"a3 删除"};
  const cameras = {front_left:"左前视",front:"正前视",front_right:"右前视",triple:"三目同步",pair:"正前 + 右前"};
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
    side:"raw020–096 · 三目机位同步横移，raw058 达到最大偏移。观察车道线和近处车身。",
    delete:"移除右侧黑色轿车 a3 及其投影阴影。观察正前视和右前视的路面与车道线。"
  };
  const defaults = {creep:160,park:160,matched:160,side:58,delete:80};
  const colors = ["#a7bbd2","#7be6cb","#f7c389","#a4b4ff"];
  const pad = n => String(n).padStart(3,"0");
  const count = n => n.toLocaleString("zh-CN");
  const cams = Object.keys(cameras).slice(0,3);
  const pair = ["front","front_right"];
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
    return groups[g].filter(k=>cases[k]?.[v]);
  }
  const views = g => Object.keys(stages).filter(v=>available(g,v).length);
  const present = Object.keys(titles).filter(g=>views(g).length);
  let variant = params.get("case") || "";
  const inferred = present.find(g=>groups[g]?.includes(variant));
  let group = choose(present,params.get("group") || inferred);
  let view = params.get("view") || (group==="delete" ? deleteView : null);
  let framing = params.get("framing")==="full" ? "full" : "match";
  if (inferred === group && !available(group,view).includes(variant))
    view=views(group).find(v=>cases[variant][v]);
  let size = variant.endsWith("05") || ["0.5","05"].includes(params.get("size")) ? "05" : "10";
  let cam = params.get("camera") || (group==="delete" ? "pair" : "front");
  let raw = params.has("raw") ? Number(params.get("raw")) : defaults[group];
  if (!Number.isInteger(raw)) raw=defaults[group];
  let items, ticks, panels=[], epoch=0, zoomIndex=0, playing=false, timer=0;
  const canPlay = ()=>isMovie(view) || (group==="delete" && ticks.length>1);

  const totals = Object.values(cases);
  const probes = totals.filter(t=>t.probe).length;
  const full = totals.filter(t=>t.video).length;
  const restored = totals.filter(t=>t.recam).length;
  const qcount = Object.values(cases.delete_a3?.qwen || {}).reduce((n,rows)=>n+Object.keys(rows).length,0);
  $("total").textContent = [probes && probes+" 组关键帧",full && full+" 组三目视频",
    restored && restored+" 组正前 ReCam",qcount && qcount+" 张 Qwen"].filter(Boolean).join(" · ");
  $("groups").style.setProperty("--groups",present.length);
  $("output").textContent=full ? "同帧对照与 199 帧回放" : "三目关键帧对照";
  function flow(parts) {
    const el=document.createElement("div");
    el.className="flow";
    el.innerHTML=parts.map(t=>"<span>"+t+"</span>").join("<b>→</b>");
    $("pipeline").append(el);
  }
  if (restored) {
    flow(["正前视编辑序列","raw000–120 与 raw078–198","ReCam 分窗推理","raw099 切至第二窗","199 帧正前视视频"]);
    $("limits").textContent+=" ReCam 仅处理所列方案的正前视。同视场只对齐原生画面的裁剪范围，归属像素仍按完整原图统计。";
  }
  if (qcount) {
    flow(["a3 删除关键帧","静态层与固定外观参考","Qwen 生成","按可见贡献合成","同帧对照"]);
    $("limits").textContent+=" Qwen 双路对照只展示正前视和右前视均完成扩散的时刻。";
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
      if (shared.length && !item.qwen[cam]) return "Qwen · "+shared.length+" 对关键帧";
      const frames=item.qwen[cam] || Object.values(item.qwen)[0];
      return "Qwen · "+Object.keys(frames).length+" 张关键帧";
    }
    return stages[v];
  }
  function configure() {
    pause();
    const oldView=view;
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
    const qwen=cases[items[0]].qwen;
    const choices=selectOne ? ["front"] : view==="qwen" ? cams.filter(c=>qwen[c]) : [...cams,"triple"];
    if (group==="delete" && !selectOne && (view!=="qwen" || shared.length)) choices.unshift("pair");
    if (!choices.includes(cam)) cam=choose(choices,group==="delete" ? "pair" : "front");
    const keys=view==="qwen" ? (cam==="pair" ? shared : Object.keys(qwen[cam]).map(Number))
      : group==="matched" ? [160,198] : data.keys[items[0]];
    const jumps=view==="recam" ? [...new Set([98,99,...keys])].sort((a,b)=>a-b) : keys;
    ticks=isMovie(view) ? Array.from({length:199},(_,i)=>i) : keys;
    if (!ticks.includes(raw)) {
      if (oldView!==view && ticks.includes(defaults[group])) raw=defaults[group];
      else raw=ticks.reduce((a,b)=>Math.abs(raw-b)<Math.abs(raw-a) ? b : a);
    }
    buttons("groups","group",present,group,g=>titles[g],g=>{
      if (g===group) return;
      group=g;
      cam=g==="delete" ? "pair" : cam==="triple" ? cam : "front";
      raw=defaults[g];
      if (g==="delete") view=deleteView;
      if (!available(g,view).length) view=null;
      configure();
    });
    buttons("views","view",views(group),view,stageLabel,v=>{view=v; configure();});
    buttons("cameras","camera",choices,cam,c=>cameras[c],c=>{cam=c;configure();});
    buttons("sizes","size",sizes,size,s=>s==="05"?"0.5 米":"1 米",s=>{size=s;configure();});
    buttons("variants","case",selectOne ? list : [],variant,k=>labels[k],k=>{variant=k;configure();});
    buttons("framing","framing",selectOne ? ["match","full"] : [],framing,
      f=>f==="match"?"同视场":"完整原图",setFraming);
    buttons("frames","raw",jumps,raw,i=>"<span>raw</span>"+pad(i),i=>{pause();draw(i);});
    for (const id of ["scrub","zoom-scrub"]) {
      $(id).max=ticks.length-1;
      $(id).disabled=ticks.length<2;
    }
    for (const id of ["play","zoom-play"]) $(id).hidden=!canPlay();
    evidence(items.flatMap(k=>cases[k].proofs));
    rebuild();
    draw(raw);
  }

  function note(i) {
    const warning=view==="qwen" && i===90 && ["front_right","pair"].includes(cam);
    $("note").dataset.warning=warning;
    if (view!=="qwen")
      return notes[group]+(view==="recam"?" ReCam 上下裁剪，raw099 切至第二窗。":"");
    if (warning) return "右前 raw090 · 车影减轻，右下方新增两条斜白线。该帧未通过道路标线检查。";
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
    const modes=["log",...items];
    if (view==="recam" || view==="qwen") modes.push(view);
    gallery.style.setProperty("--cols",cam==="triple" ? 3 : modes.length);
    gallery.dataset.count=modes.length;
    gallery.dataset.triple=cam==="triple";
    gallery.dataset.pair=cam==="pair";
    gallery.dataset.view=view;
    gallery.dataset.group=group;
    // In pair mode rows are cameras and columns are processing stages.
    const layout=cam==="pair" ? pair.map(c=>modes.map(k=>[k,c]))
      : modes.map(k=>(cam==="triple" ? cams : [cam]).map(c=>[k,c]));
    for (const row of layout) {
      for (const [k,c] of row) {
        const index=modes.indexOf(k);
        const el=document.createElement("button");
        const title=cam==="pair" ? {log:"原轨迹",delete_a3:"原生删除",qwen:"固定参考"}[k]
          : k==="recam" ? "ReCam · "+labels[items[0]] : k==="qwen" ? "Qwen · 删除 a3" : labels[k];
        el.className="shot";
        el.dataset.case=k;
        el.dataset.camera=c;
        el.style.setProperty("--tone",colors[index]);
        el.innerHTML='<span class="imageTitle"><strong>'+title+'</strong><span>'+cameras[c]+'</span></span>'+
          '<canvas width="480" height="320"></canvas><span class="caption"><b></b><span></span></span>';
        const p={k,c,el,title,canvas:el.querySelector("canvas"),caption:el.querySelector(".caption")};
        if (isMovie(view)) {
          const v=p.video=document.createElement("video");
          v.muted=true;
          v.playsInline=true;
          v.preload="auto";
          v.src=k==="log" ? data.log_video[c] : k==="recam" ? cases[items[0]].recam : cases[k].files[c];
        }
        const idx=panels.length;
        el.onclick=()=>{
          if (gallery.getAttribute("aria-busy")==="true" || !gallery.dataset.raw) return;
          pause(); zoomIndex=idx; $("zoom").showModal(); zoom();
        };
        panels.push(p);
        gallery.append(el);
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
    if (k==="recam") return ["正前视 · 832 × 480",i<99?"第一窗":"第二窗"];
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
  function paintPanel(p,source) {
    const native=view==="recam" && p.k!=="recam";
    const crop=native && framing==="match";
    if (native) p.el.querySelector(".imageTitle span").textContent=crop?"同视场裁剪":"完整原图";
    paint(p.canvas,source,crop);
  }
  function setFraming(next) {
    framing=next;
    for (const b of $("framing").children)
      b.setAttribute("aria-pressed",String(b.dataset.framing===next));
    // An outstanding seek will paint all panels together with the new choice.
    if ($("gallery").getAttribute("aria-busy")==="true" || !$("error").hidden) return;
    for (const p of panels) if (p.k!=="recam") paintPanel(p,p.video);
  }
  function zoom() {
    const p=panels[zoomIndex];
    paint($("zoom-image"),p.canvas);
    const framingLabel=view==="recam" && p.k!=="recam" ? " · "+p.el.querySelector(".imageTitle span").textContent : "";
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
      const sources=await Promise.all(panels.map(p=>p.video?seek(p.video,i):picture(p,i)));
      if (seq!==epoch) return;
      const stats=panels.map(p=>metrics(p,i));
      for (const [idx,p] of panels.entries()) {
        paintPanel(p,sources[idx]);
        p.caption.firstChild.textContent=stats[idx][0];
        p.caption.lastChild.textContent=stats[idx][1];
        p.el.dataset.raw=i;
      }
      gallery.dataset.raw=i;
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
    const next=ticks[ticks.indexOf(raw)+d];
    if (next!==undefined) draw(next);
  }
  function rotate(d) {
    zoomIndex=(zoomIndex+d+panels.length)%panels.length;
    zoom();
  }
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
