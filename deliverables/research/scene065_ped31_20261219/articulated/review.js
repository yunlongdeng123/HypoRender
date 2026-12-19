(() => {
  "use strict";
  const data = window.PED31 || {};
  const trial = !data.review && data.engineering?.run === "sh_transition";
  const review = data.review || (trial ? data.engineering : {});
  const version = trial ? "短测 " + review.step + " 步" : "5K";
  const train = data.train || {};
  const root = data.mediaRoot || "file:///D:/worldsim_artifacts/scene065_ped31_20261219/";
  const $ = id => document.getElementById(id);
  const elem = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const num = (x, n = 2) => Number.isFinite(x) ? x.toFixed(n) : "—";
  const milli = x => Number.isFinite(x) ? (x === 0 ? "0" : x.toExponential(2)) : "—";
  const yes = v => v === true ? "通过" : v === false ? "未通过" : "待核验";
  const raw = n => "raw" + String(n).padStart(3, "0");
  const button = (text, action, active) => {
    const b = elem("button", text);
    b.setAttribute("aria-pressed", String(active));
    b.onclick = action;
    return b;
  };
  const first = [38, 51, 58, 77];
  const groups = [
    ["四帧与验证", ["four", "holdout"]], ["遮挡边缘", ["edge", "edge_val"]],
    ["连续抽帧", ["sequence"]], ["连续遮挡", ["edge_clip"]], ["车辆 a27", ["a27"]]
  ];
  const stageNames = {four:"四帧",holdout:"独立验证",edge:"遮挡边缘",edge_val:"遮挡验证",
    sequence:"连续序列",edge_clip:"连续遮挡",a27:"车辆 a27"};
  const tabs = {review:version+" 整场对照",fit4:"骨架拟合",probe4:"独立人体",probe17:"连续 17 帧"};
  const sources = {probe4:"probe4_preview.jpg",probe17:"probe17_preview.jpg",fit4:"fit4_preview.jpg"};
  const hasReview = (trial || review.step === 5000) && Array.isArray(review.rows) && review.rows.length > 0;
  const reviewRows = hasReview ? review.rows.filter(r => r.camera === (r.stage === "a27" ? "CAM_FRONT_LEFT" : "CAM_FRONT")) : [];
  const actualGroups = groups.filter(([, stages]) => reviewRows.some(r => stages.includes(r.stage)));
  let tab = hasReview ? "review" : "probe4", group = 0, idx = 0, frames = [], request = 0;
  const step = train.step ?? review.step;
  $("phase").textContent = data.state === "complete" && review.step === 5000 ? "正式训练完成" : (train.phase || (hasReview ? "5K 评估记录" : "独立人体探针"));
  $("step").textContent = Number.isFinite(step) ? step.toLocaleString("en-US") + " / 5,000 步" : "";
  $("updated").textContent = train.updated || "正前视 · 原生高斯渲染";
  if (data.note) {
    $("note").textContent = data.note;
    $("note").hidden = false;
  }

  function evidence(title, coverage, result, detail, passed) {
    const tr = elem("tr");
    tr.append(elem("td",title),elem("td",coverage),
      elem("td",result, passed === true ? "ok" : passed === false ? "warn" : ""), elem("td",detail));
    $("evidence").append(tr);
  }
  if (data.fit4) {
    const f = data.fit4;
    evidence("骨架拟合", (f.measured ?? f.rows?.length ?? "—") + " 个时刻",
      "关键点投影", Number.isFinite(f.fit_seconds) ? "拟合耗时 " + num(f.fit_seconds) + " 秒" : "训练时刻");
  }
  for (const name of ["probe4","probe17"]) {
    const p = data[name];
    if (!p) continue;
    evidence(name === "probe4" ? "独立人体 · 四帧" : "独立人体 · 连续段",
      (p.rendered ?? "—") + " / " + (name === "probe4" ? 4 : 17) + " 帧",
      "工程检查" + yes(p.engineering_ok), "反向 " + (p.backward_count ?? "—") + " 次 · 更新 " +
      (p.optimizer_updates ?? "—") + " 步", p.engineering_ok);
  }
  if (Number.isFinite(train.smoke_seconds) || train.restored != null) {
    evidence("工程短跑", num(train.smoke_seconds,1) + " 秒", "恢复" + yes(train.restored),
      "与正式训练分开计步", train.restored);
  }
  const resume = data.provenance?.recovery;
  if (resume) {
    evidence("正式训练断点", "第 " + resume.step + " 步",
      resume.equal ? "完整状态恢复通过" : "保存文件已核验",
      "额外计算 " + resume.discarded + " 步 · 不计入有效步数", resume.equal ? true : null);
    if (resume.sampler_matches) evidence("断点重放",resume.sampler_matches+" 步采样一致",
      "损失差均值 "+num(resume.repeated_mean_loss_delta,5),"最大差 "+num(resume.repeated_max_loss_delta,5));
  }
  if (train.saved && train.cadence) {
    evidence("最近完整保存","第 "+train.saved+" 步","每 "+train.cadence+" 步滚动保存","每 20 步检查显存余量");
  }
  const body = data.body5000 || data.body1200 || data.body1000 || data.body600;
  if (body?.editing?.length) {
    const restored = body.editing.every(r => r.restore_max === 0 && r.identity_rgb_delta === 0);
    evidence((body.smoke ? "短测" : "正式") + " · " + body.step + " 步",
      body.points + " 个高斯", "姿态替换与恢复" + yes(restored),
      "行人更新 " + body.person_updates + " 次 · 4 组几何测试", restored);
  }
  if (data.fitall?.metrics) {
    const f = data.fitall;
    evidence("轨迹姿态", f.valid + " / 184 个时刻", "关键点投影误差",
      num(f.metrics.initial_weighted_px) + " → " + num(f.metrics.weighted_px) + " 像素 · " + f.measured + " 帧拟合");
  }
  for (const g of data.gaps || []) {
    evidence("遮挡区间",raw(g.first)+"–"+raw(g.last),
      g.blocked_centres+" 帧投影中心被挡",
      "框内 "+g.in_box+" 个回波 · "+g.behind_actors+" 个受前景遮挡");
  }
  if (data.layer_edit) {
    const e = data.layer_edit;
    evidence("分层编辑", e.views + " 个相机视图", "工程检查" + yes(e.engineering_ok),
      "独立图层、平移、姿态替换与恢复", e.engineering_ok);
    if (e.paired?.mean) {
      const mean = e.paired.mean;
      for (const [id, label] of [["old5k","旧版 5K"],["new5k","关节高斯 5K"],["old35k","旧版 35K"]]) {
        evidence(label,"4 个验证时刻 × 3 路","PSNR " + num(mean[id].psnr) + " dB · SSIM " + num(mean[id].ssim,3),
          "raw039、044、049、139 · 全图有效像素");
      }
    }
  }
  if (hasReview) {
    for (const [key, name] of Object.entries(stageNames)) {
      const s = review.stages?.[key];
      if (!s?.available) continue;
      const subset = reviewRows.filter(r => r.stage === key && r.preview);
      evidence(version+" · " + name, s.frames + " / " + s.expected + " 个相机视图",
        "工程检查" + yes(s.engineering_ok), "对照图 " + subset.length + " 张", s.engineering_ok);
      if (["sequence","edge_clip"].includes(key)) {
        const pairs = Object.values(s.temporal || {}).filter(p => p.residual_motion_px?.n > 0);
        const count = pairs.reduce((acc,p) => acc + p.residual_motion_px.n,0);
        if (count) evidence("正前视 · "+name, count+" / 16 对相邻帧可测",
          "中心偏差变化最大 "+num(Math.max(...pairs.map(p=>p.residual_motion_px.max)))+" px",
          key === "edge_clip" ? "raw141–144 遮挡，缺少可用观测" : "以行人投影框中心为参照");
      }
    }
  } else {
    evidence("整场 5K", "目标 5,000 步", train.phase || "待载入", "等待正式评估记录");
  }

  function selectTab(next, keepRaw) {
    tab = next;
    $("tabs").replaceChildren();
    for (const [key, title] of Object.entries(tabs)) {
      $("tabs").append(button(title, () => selectTab(key, frames[idx]?.raw), key === tab));
    }
    $("group").hidden = tab !== "review" || actualGroups.length < 2;
    if (tab === "review") {
      if (hasReview) {
        const selected = actualGroups[group]?.[1] || [];
        frames = reviewRows.filter(r => selected.includes(r.stage) &&
          (!["sequence","edge_clip"].includes(r.stage) || r.preview || r.preview_status === "missing_strip"));
      } else frames = [];
    } else {
      const rows = data[tab]?.rows;
      frames = rows?.length ? rows.filter(r => tab === "fit4" || r.preview)
        : (tab === "probe17" ? [48,49,51,54,58,61,64] : first).map(raw => ({raw}));
    }
    idx = Math.max(0,frames.findIndex(f => f.raw === keepRaw));
    update();
  }
  actualGroups.forEach(([label], i) => $("group").add(new Option(label, i)));
  $("group").onchange = () => { group = +$("group").value; selectTab("review"); };
  function move(delta) {
    if (frames.length < 2) return;
    idx = (idx + delta + frames.length) % frames.length;
    update();
  }
  $("prev").onclick = () => move(-1);
  $("next").onclick = () => move(1);
  document.addEventListener("keydown", e => {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.target.tagName === "SELECT") return;
    if (["ArrowLeft","ArrowRight"].includes(e.key)) {
      e.preventDefault();
      move(e.key === "ArrowLeft" ? -1 : 1);
    }
  });

  function stat(label, value, color) {
    const box = elem("div");
    box.append(elem("small",label),elem("b",value ?? "—",color));
    $("stats").append(box);
  }
  function describe(r) {
    const held = r.raw % 5 === 4;
    const split = held ? "验证帧" : "训练帧";
    const who = r.target === "a27" ? "车辆 a27 · 左前视" : "行人 31 · 正前视";
    $("context").textContent = [raw(r.raw),split,who].join("　·　");
    if (tab === "review") {
      $("info").textContent = "上方定位　下方同域" + (r.zoom ? " " + r.zoom + " 倍" : "") + "放大　·　点击画面放大";
      const region = r.target === "a27" ? r.vehicles?.a27 : r.person;
      const delta = region?.delta_mae;
      stat("旧 35K · 框内 MAE",num(region?.before_mae));
      stat(version+" · 框内 MAE",num(region?.mae));
      stat("MAE 变化 · 越低越好",(delta > 0 ? "+" : "") + num(delta),delta < 0 ? "better" : delta > 0 ? "worse" : "");
      stat("投影框面积 · px",region?.pixels);
      stat("删人后框内变化",num(r.target === "a27" ? region?.delete_mae_change : r.delete?.roi_mae_change));
      stat("恢复最大误差",milli(r.restore_max));
    } else if (tab === "fit4") {
      $("info").textContent = "正前视原图裁剪　·　坐标单位为原图像素";
      if (Number.isFinite(r.error_px)) {
        stat("关键点检测置信度",num(r.score,3));
        stat("拟合前误差 · px",num(r.initial_error_px));
        stat("拟合后误差 · px",num(r.error_px));
        stat("投影高度 · px",num(r.height,1));
      }
    } else {
      $("info").textContent = (tab === "probe17" ? "连续段抽帧　·　" : "") + "独立渲染　·　灰底显示人体，白色表示不透明度";
      if (r.rendered) {
        stat("可见高斯 / 总数",r.visible + " / " + r.splats);
        stat("LiDAR 支撑点",r.lidar_count);
        stat("支撑点加权不透明度",num(r.lidar_alpha,3));
        stat("框外占比",Number.isFinite(r.off_box) ? num(r.off_box*100,1)+"%" : "—");
        stat("平移最大误差 · m",milli(r.translation_max_error_m));
        stat("恢复最大误差",milli(r.restore_max));
      }
    }
  }
  function blank(message, detail) {
    const node = elem("div",message,"blank");
    if (detail) node.append(elem("small",detail));
    $("visual").replaceChildren(node);
    $("zoom").disabled = true;
    if ($("viewer").open) $("viewer").close();
  }
  function slice(img, x, y, w, h, pixel) {
    const win = elem("span",null,pixel ? "sprite pixel" : "sprite");
    win.style.aspectRatio = w + "/" + h;
    const tile = img.cloneNode();
    tile.style.width = (img.naturalWidth / w * 100) + "%";
    tile.style.left = (-x / w * 100) + "%";
    tile.style.top = (-y / h * 100) + "%";
    win.append(tile);
    return win;
  }
  function show(img, row) {
    const formal = tab === "review", fit = tab === "fit4";
    const names = formal ? ["实拍","旧版 35K","关节高斯 "+version,"删除行人 31"] :
      fit ? ["实拍","人体关键点","骨架拟合"] :
      ["实拍 · 480","旧版 35K","实拍 · 1920","人体 · 4×","不透明度 · 4×","平移 0.4 米"];
    const dimensions = formal ? [1596,662] : fit ? [654,218*frames.length] : [1152,36+240*frames.length];
    if (img.naturalWidth !== dimensions[0] || img.naturalHeight !== dimensions[1]) {
      blank("图像尺寸与帧索引不一致","请核对实验批次");
      return;
    }
    const plate = elem("div", null, formal ? "plate" : fit ? "plate three" : "plate six");
    plate.style.setProperty("--n",names.length);
    names.forEach((name,i) => {
      const col = elem("figure",null,i === (formal || fit ? 2 : 3) ? "key" : "");
      const caption = elem("figcaption",name);
      caption.append(elem("span","0"+(i+1)));
      col.append(caption);
      if (formal) col.append(slice(img,12+396*i,72,384,256), slice(img,12+396*i,338,384,312,true));
      else if (fit) col.append(slice(img,218*i,218*idx,218,218));
      else col.append(slice(img,192*i,36+240*idx,192,240,true));
      plate.append(col);
    });
    $("visual").replaceChildren(plate);
    $("zoom").disabled = false;
    $("zoomTitle").textContent = tabs[tab] + "　·　" + raw(row.raw);
    $("enlarged").replaceChildren(plate.cloneNode(true));
    plate.onclick = () => $("viewer").showModal();
  }
  function update() {
    const ticket = ++request;
    $("frames").replaceChildren();
    $("stats").replaceChildren();
    $("visual").replaceChildren();
    $("zoom").disabled = true;
    $("next").disabled = $("prev").disabled = frames.length < 2;
    frames.forEach((r,i) => {
      const val = r.raw % 5 === 4;
      const b = button(raw(r.raw)+(val ? " · 验证" : ""), () => { idx=i; update(); }, i === idx);
      if (val) b.className="val";
      $("frames").append(b);
    });
    const row = frames[idx];
    if (!row) {
      $("context").textContent = $("info").textContent = "";
      blank(tab === "review" ? "尚未载入 5K 整场对照" : "当前阶段没有可显示的抽帧");
      return;
    }
    describe(row);
    if (tab === "review" && !row.preview) {
      blank("此帧仅有指标记录");
      return;
    }
    const path = tab === "review" ? (trial ? "review2k/" : "review5k/") + row.preview : sources[tab];
    const unavailable = () => blank("此处仅展示轻量记录，原图保存在实验机和本机媒体目录。", path);
    if (/^file:/i.test(root) && location.protocol !== "file:") { unavailable(); return; }
    const img = new Image();
    img.alt = tabs[tab] + " " + raw(row.raw);
    img.onload = () => { if (ticket === request) show(img,row); };
    img.onerror = () => { if (ticket === request) unavailable(); };
    img.src = root.replace(/\/?$/, "/") + path;
  }
  $("zoom").onclick = () => $("viewer").showModal();
  $("close").onclick = () => $("viewer").close();
  $("viewer").onclick = e => { if (e.target === $("viewer")) $("viewer").close(); };
  selectTab(tab,58);
})();
