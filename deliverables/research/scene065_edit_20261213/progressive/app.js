"use strict";
(() => {
  const $ = id => document.getElementById(id);
  if (!window.PREVIEW) {
    $("gallery").textContent = "关键帧清单未载入";
    return;
  }
  const {groups, rows, plans} = window.PREVIEW;
  const titles = {creep:"a9 缓起", park:"自车停车", matched:"同车距对照", side:"机位横移", delete:"a3 删除"};
  const cameras = {front_left:"左前视", front:"正前视", front_right:"右前视", triple:"三目同步"};
  const labels = {
    log:"原轨迹", creep05:"a9 前进 0.5 米", creep10:"a9 前进 1 米",
    stop_back05:"自车少走 0.5 米", stop_back10:"自车少走 1 米",
    stop_forward05:"自车多走 0.5 米", stop_forward10:"自车多走 1 米",
    right025:"右移 0.25 米", right05:"右移 0.5 米", left05:"左移 0.5 米", delete_a3:"删除 a3"
  };
  const notes = {
    creep:"raw130–160 · 白色 Mazda a9 从静止缓起，再停车。观察车尾、阴影和新露出的路面。",
    park:"raw010–080 · 调整自车行程，之后保留位置差。净距按自车与 a9 的车框计算。",
    matched:"对比 a9 前进与自车少走相同距离。两组最终车距接近，注意路面与旁车位置。",
    side:"raw020–096 · 三目机位沿自车横轴同步平移，raw058 达到最大偏移。",
    delete:"移除右侧黑色轿车 a3 及其投影阴影。对照正前和右前视角的路面与车道线。"
  };
  const defaultFrame = {creep:160,park:160,matched:160,side:58,delete:90};
  const colors = ["#a7bbd2","#7be6cb","#f7c389","#a4b4ff"];
  const pad = n => String(n).padStart(3,"0");
  const count = n => n.toLocaleString("zh-CN");
  const index = new Map(rows.map(row => [[row.case,row.camera,row.raw].join("/"),row]));
  const params = new URLSearchParams(location.search);
  const requested = params.get("case") || "";
  const fallback = Object.keys(titles).find(g => groups[g].cases.includes(requested)) || "creep";
  let group = Object.hasOwn(titles,params.get("group")) ? params.get("group") : fallback;
  let camera = params.get("camera") || params.get("view");
  if (camera === "all") camera = "triple";
  if (!Object.hasOwn(cameras,camera)) camera = group === "delete" ? "front_right" : "front";
  let size = requested.endsWith("05") || ["0.5","05"].includes(params.get("size")) ? "05" : "10";
  let raw = Number(params.get("raw"));
  if (!groups[group].frames.includes(raw)) raw = defaultFrame[group];
  let chosen = null;
  const plan = (name,i) => {
    const list = plans[name]?.rows;
    return list?.[i]?.raw === i ? list[i] : list?.find(row => row.raw === i);
  };
  function cases() {
    const names = groups[group].cases;
    const narrow = group === "matched" || group === "park";
    return ["log", ...names.filter(name => !narrow || name.endsWith(size))];
  }
  function option(parent,key,value,label,action) {
    const b = document.createElement("button");
    b.dataset[key] = value;
    b.innerHTML = label;
    b.onclick = action;
    $(parent).append(b);
    return b;
  }
  function mark(id,key,value) {
    for (const b of $(id).children) b.setAttribute("aria-pressed",String(b.dataset[key] === String(value)));
  }
  function keyframes() {
    $("frames").replaceChildren();
    for (const frame of groups[group].frames) {
      const b = option("frames","raw",frame,"<span>raw</span>"+pad(frame),() => { raw = frame; draw(); });
      b.setAttribute("aria-label","raw"+pad(frame));
    }
    $("sizes").hidden = !["park","matched"].includes(group);
    for (const b of $("sizes").children) {
      b.dataset.case = (group === "park" ? "stop_back" : "creep") + b.dataset.size;
    }
  }
  function advance(d) {
    const frames = groups[group].frames;
    const next = frames[frames.indexOf(raw)+d];
    if (next !== undefined) { raw = next; draw(); }
  }
  function metadata(name,cam) {
    const row = index.get([name,cam,raw].join("/"));
    if (!row) throw Error("Missing preview " + [name,cam,raw].join("/"));
    const state = plan(name,raw);
    let primary, secondary;
    if (group === "delete") {
      primary = "a3 归属 " + count(row.a3_pixels) + " px";
      secondary = "变化 " + count(row.changed) + " px";
    } else if (group === "side") {
      const d = state?.ego_right_m || 0;
      primary = d === 0 ? "横移 0 m" : (d>0 ? "向右 " : "向左 ") + Math.abs(d).toFixed(2) + " m";
      secondary = "变化 " + count(row.changed) + " px";
    } else {
      // Removing only a3 leaves the reference ego and a9 boxes untouched.
      const gap = state?.gap_m ?? plan("delete_a3",raw)?.gap_m;
      primary = Number.isFinite(gap) ? "前车净距 " + gap.toFixed(2) + " m" : "原始位置";
      secondary = "a9 归属 " + count(row.a9_pixels) + " px";
    }
    return {name,cam,source:"media/"+row.file, title:labels[name]+" · "+cameras[cam]+" · raw"+pad(raw), primary,secondary};
  }
  function magnify(name,cam) {
    const item = metadata(name,cam);
    chosen = item;
    $("zoom-title").textContent = item.title;
    $("zoom-caption").textContent = item.primary+"　"+item.secondary;
    $("zoom-image").src = item.source;
    $("zoom-image").alt = item.title;
    if (!$("zoom").open) $("zoom").showModal();
  }
  function compare(d) {
    const list = cases();
    magnify(list[(list.indexOf(chosen.name)+d+list.length)%list.length],chosen.cam);
  }
  function renderGallery() {
    const gallery = $("gallery"), names = cases();
    const views = camera === "triple" ? ["front_left","front","front_right"] : [camera];
    const cols = views.length === 3 ? 3 : names.length;
    gallery.dataset.count = cols;
    gallery.style.setProperty("--cols",cols);
    const fragment = document.createDocumentFragment();
    names.forEach((name,col) => views.forEach(cam => {
      const item = metadata(name,cam);
      const tile = document.createElement("button");
      tile.className = "shot";
      tile.dataset.branch = name;
      tile.style.setProperty("--tone",colors[col]);
      tile.setAttribute("aria-label","放大 "+item.title);
      tile.innerHTML = '<span class="imageTitle"><strong>'+labels[name]+'</strong><span>'+cameras[cam]+' ↗</span></span>' +
        '<img width="480" height="320" alt=""><span class="caption"><b>'+item.primary+'</b><span>'+item.secondary+'</span></span>';
      const image = tile.querySelector("img");
      image.alt = item.title;
      image.src = item.source;
      tile.onclick = () => magnify(name,cam);
      fragment.append(tile);
    }));
    gallery.replaceChildren(fragment);
  }

  function renderChart() {
    const wrap = $("chart"), names = cases().slice(1);
    wrap.hidden = true;
    if (group === "delete" || names.some(name => plans[name].rows.length !== 199)) return;
    const field = group === "side" ? "ego_right_m" : group === "park" ? "ego_longitudinal_delta_m" :
      group === "creep" ? "a9_longitudinal_delta_m" : "gap_m";
    const text = {creep:"a9 前移量", park:"自车行程变化", matched:"自车至 a9 净距", side:"机位横移量 · 向右为正"};
    const start = group === "matched" ? 119 : 0;
    const series = names.map(name => plans[name].rows.slice(start).map(r => r[field]));
    if (!series.flat().every(Number.isFinite)) return;
    wrap.hidden = false;
    const width = wrap.clientWidth-32;
    const lo = Math.min(0,...series.flat()), hi = Math.max(.25,...series.flat());
    const x = i => 42+(width-69)*(i-start)/(198-start);
    const y = v => 95-80*(v-lo)/(hi-lo);
    const label = (xx,yy,t,align) => '<text x="'+xx+'" y="'+yy+'" text-anchor="'+align+'">'+t+'</text>';
    const line = (x1,y1,x2,y2,color) => '<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke="'+color+'"/>';
    let svg = "";
    for (const v of new Set([lo,hi,0])) {
      svg += line(x(start),y(v),x(198),y(v),"#324558")+label(33,y(v)+4,Number(v.toFixed(2)),"end");
    }
    for (const n of [start,Math.floor((start+198)/2),198]) svg += label(x(n),117,pad(n),"middle");
    let legend = "<strong>"+text[group]+"（m）</strong>";
    series.forEach((values,i) => {
      const color = colors[i+1], coords = values.map((v,j) => x(start+j)+","+y(v)).join(" ");
      legend += '<i style="--tone:'+color+'">'+labels[names[i]]+'　'+values[raw-start].toFixed(2)+'</i>';
      svg += '<polyline fill="none" stroke-width="2.25" stroke="'+color+'" points="'+coords+'"/>';
    });
    svg += line(x(raw),4,x(raw),99,"#bccfe4");
    series.forEach((values,i) => {
      svg += '<circle r="4" fill="'+colors[i+1]+'" stroke="#101820" cx="'+x(raw)+'" cy="'+y(values[raw-start])+'"/>';
    });
    wrap.innerHTML = '<div class="legend">'+legend+'</div><svg aria-hidden="true" viewBox="0 0 '+width+' 126">'+svg+'</svg>';
  }
  function draw() {
    mark("groups","group",group);
    mark("cameras","camera",camera);
    mark("sizes","size",size);
    mark("frames","raw",raw);
    const {frames} = groups[group];
    $("prev").disabled = raw === frames[0];
    $("next").disabled = raw === frames[frames.length-1];
    const seconds = plan(cases()[1],raw)?.time_s ?? raw/10;
    $("stamp").innerHTML = "raw"+pad(raw)+"<small>"+seconds.toFixed(1)+" 秒</small>";
    $("note").textContent = notes[group];
    renderGallery();
    renderChart();
    const q = new URLSearchParams({group,camera,raw:pad(raw)});
    if (!$("sizes").hidden) q.set("size",size);
    try { history.replaceState(null,"","?"+q); } catch { /* Some local viewers disable history updates. */ }
  }
  $("total").textContent = count(index.size)+" 张 · 480 × 320";
  Object.entries(titles).forEach(([name,title],i) => {
    option("groups","group",name,"<small>0"+(i+1)+"</small>"+title,() => {
      if (name === group) return;
      group = name;
      if (!groups[group].frames.includes(raw)) raw = defaultFrame[group];
      if (group === "delete" && camera !== "triple") camera = "front_right";
      else if (group !== "side" && camera !== "triple") camera = "front";
      keyframes();
      draw();
    });
  });
  Object.entries(cameras).forEach(([cam,title]) =>
    option("cameras","camera",cam,title,() => { camera = cam; draw(); }));
  for (const n of ["05","10"]) {
    option("sizes","size",n,n === "05" ? "0.5 米" : "1 米",() => { size = n; draw(); });
  }
  $("prev").onclick = () => advance(-1);
  $("next").onclick = () => advance(1);
  $("before").onclick = () => compare(-1);
  $("after").onclick = () => compare(1);
  $("close").onclick = () => $("zoom").close();
  document.addEventListener("keydown",e => {
    if (e.ctrlKey || e.altKey || e.metaKey || !["ArrowLeft","ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const d = e.key === "ArrowRight" ? 1 : -1;
    if ($("zoom").open) compare(d); else advance(d);
  });
  window.addEventListener("resize",renderChart);
  keyframes();
  draw();
})();
