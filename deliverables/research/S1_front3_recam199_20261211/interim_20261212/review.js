(() => {
  'use strict';
  const get = id => document.getElementById(id);
  const base = new URL('../', document.baseURI);
  const url = file => new URL(file, base).href;
  const formatRaw = frame => 'raw' + String(frame).padStart(3, '0');
  const data = window.S1Recam199Data;
  const study = window.autoStudy;
  const layers = window.SelectedLayers;
  const rawRows = new Map(study?.rows?.map(row => [row.raw, row]));
  const cameraLabels = {front_left:'左前视', front:'正前视', front_right:'右前视'};
  const cameras = Object.keys(cameraLabels);
  const file = (stage, frame, camera = 'front') => data.images[stage]?.[camera]?.[frame]?.file;
  const imageCache = new Map();
  const snapshot = 'temporal_auto_20261212';
  const movie = 'media/' + snapshot + '/result_199_10hz.mp4';
  const timeline = Array.from({length:199}, (_, i) => i);
  // The study and interim pages are siblings. Keep all gallery paths relative to their shared root.
  const selected = (stage, frame) => rawRows.get(frame)[stage].slice(3);
  const confirmed = study?.status === 'complete' && data?.contract?.checkpoint_sha256 === layers?.checkpoint &&
    layers?.study === snapshot && rawRows.size === 199 && timeline.every(i => {
      const row = rawRows.get(i);
      const root = '../media/' + snapshot;
      return row?.recam === root + '/recam/' + formatRaw(i) + '.webp' &&
        row.qwen === (i < 57 ? '../' + file('delete_qwen', i) : root + '/qwen/' + formatRaw(i) + '.png') &&
        row.oldReCam === '../' + file('delete_recam', i) && file('delete_native', i) &&
        cameras.every(cam => file('recam', i, cam) && file('native', i, cam));
    });
  if (!confirmed) {
    get('pictures').textContent = '未能核对 35K 来源或 199 帧清单，请检查本地报告文件。';
    return;
  }

  const params = new URLSearchParams(location.search);
  const modes = [...document.querySelectorAll('.routes button')];
  const clamp = n => Math.max(0, Math.min(198, Math.round(n)));
  let mode = modes.some(b => b.dataset.mode === params.get('mode')) ? params.get('mode') : 'formal';
  const openComparison = params.get('mode') === 'compare';
  if (openComparison) mode = 'edit';
  let raw = /^\d{1,3}$/.test(params.get('raw')) ? clamp(Number(params.get('raw'))) : 103;
  let stage = params.get('stage') === 'qwen' ? 'qwen' : 'recam';
  let zoom = params.get('view') === 'tail';
  let revision = 0, playing = false, looping = false, scheduled;
  const picture = (title, note, file, extra = {}) => ({title, note, file, ...extra});
  const titles = {
    formal: '三目 ReCam · 保留车辆',
    native: '三目原生 · 保留车辆',
    edit: '正前视移除 a9 · 保留 a20 · 时序修复版'
  };

  function pictures(frame) {
    if (mode === 'formal' || mode === 'native') {
      const formal = mode === 'formal';
      return cameras.map(cam => picture(cameraLabels[cam], formal ? 'ReCam · 50 步' : '35K 原生',
        file(formal ? 'recam' : 'native', frame, cam)));
    }
    return [
      picture('保留 a9', '35K 原生', file('native', frame)),
      picture('移除 a9', '35K 原生', file('delete_native', frame)),
      picture('分层合成', '固定参考 Qwen', selected('qwen', frame)),
      picture('最终输出', '时序修复版 ReCam', selected('recam', frame), {primary:true})
    ];
  }

  function comparisonPictures(frame) {
    const label = stage === 'recam' ? 'ReCam · 50 步' : 'Qwen · 40 步';
    return [
      picture('旧版', label, stage === 'recam' ? selected('oldReCam', frame) : file('delete_qwen', frame)),
      picture('时序修复版', label, selected(stage, frame), {primary:true})
    ];
  }

  function frameNote(frame, comparison = false) {
    const row = rawRows.get(frame);
    if (comparison) {
      const point = study.series[stage].find(p => p[0] === frame);
      if (point) {
        const label = stage === 'recam' ? '固定车尾区域' : '尾灯对齐区域';
        return formatRaw(frame - 1) + ' → ' + formatRaw(frame) + '　' + label +
          '帧间差　旧版 ' + point[1].toFixed(2) + '　时序修复版 ' + point[2].toFixed(2);
      }
      if (frame === 57) return row.note;
      return '前 57 帧共用同一批 Qwen 合成图，时序修复版的 ReCam 使用更新后的整窗输入。';
    }
    if (mode === 'formal') return '三路相机同步播放。raw000–098 取第一窗，raw099–198 取第二窗。';
    if (mode === 'native') return '三路相机均使用原始曝光机位。';
    if (row.kind === 'fallback') return '黑色皮卡 a20 的尾灯配准未通过，合成保留该帧的 35K 原生车辆层。';
    return frame < 57 ? '保留同一 35K 帧的局部放大扩散结果。' :
      '黑色皮卡 a20 按当帧尾灯位置对齐，生成后投回原位。ReCam 采用居中裁切视场。';
  }

  function layerPictures(frame) {
    const input = layers.frames[frame];
    if (!input) return [];
    const fallback = rawRows.get(frame).kind === 'fallback';
    return [
      picture('35K 静态层', '原生分层', input.staticInput),
      picture('道路外观', '固定参考', layers.references.static),
      picture('静态层结果', '合成用', input.static),
      picture('a20 输入', frame < 57 ? '局部放大' : '当帧尾灯对齐', input.actorInput, {checker:true}),
      picture('a20 外观', '固定参考', layers.references.a20),
      picture('a20 车辆层', fallback ? '配准回退 · 原生' : '合成用', input.actor, {checker:true})
    ];
  }

  async function loadImage(file) {
    if (!imageCache.has(file)) {
      const asset = new Image();
      asset.decoding = 'async';
      asset.src = url(file);
      imageCache.set(file, asset.decode().then(() => asset).catch(() => null));
      if (imageCache.size > 36) imageCache.delete(imageCache.keys().next().value);
    }
    return imageCache.get(file);
  }

  async function makeFigure(spec, frame) {
    const figure = document.createElement('figure');
    figure.classList.toggle('primary', Boolean(spec.primary));
    const caption = document.createElement('figcaption');
    const title = document.createElement('strong');
    const kind = document.createElement('small');
    title.textContent = spec.title;
    kind.textContent = spec.note;
    caption.append(title, kind);
    const body = document.createElement(spec.file ? 'a' : 'div');
    body.className = spec.checker ? 'picture checker' : 'picture';
    const asset = spec.file ? await loadImage(spec.file) : null;
    if (asset) {
      const image = asset.cloneNode();
      image.alt = `${spec.title} · ${spec.note} · ${formatRaw(frame)}`;
      body.href = asset.src;
      body.target = '_blank';
      body.rel = 'noopener';
      body.append(image);
      figure.dataset.file = spec.file;
    } else {
      const label = document.createElement('span');
      label.className = 'pending';
      label.textContent = '图像读取失败';
      body.append(label);
    }
    figure.dataset.raw = String(frame);
    figure.dataset.state = asset ? 'ready' : 'error';
    figure.append(caption, body);
    return figure;
  }

  function markButtons(selector, name, value) {
    for (const btn of document.querySelectorAll(selector)) {
      btn.setAttribute('aria-pressed', String(btn.dataset[name] === value));
    }
  }

  function showLinks(frame) {
    const area = get('formal-movies');
    if (area.dataset.mode !== mode) {
      const items = mode === 'formal' ? data.artifacts.filter(item => item.stage === 'recam' && item.frames === 199)
        : mode === 'native' ? [] : [{camera:'front', file:movie}];
      area.replaceChildren(...items.map(item => {
        const a = document.createElement('a');
        a.href = url(item.file);
        a.textContent = (mode === 'formal' ? cameraLabels[item.camera] : '移除 a9 时序修复版') + ' · 199 帧视频';
        a.target = '_blank';
        a.rel = 'noopener';
        return a;
      }));
      area.hidden = !items.length;
      area.dataset.mode = mode;
    }
    get('current-edit').href = '?mode=edit&raw=' + frame;
    get('study-link').href = url(snapshot + '/index.html?raw=' + frame + '&mode=' + stage +
      '&view=' + (zoom ? 'tail' : 'full'));
  }

  const gallery = get('pictures');
  const archive = get('history');
  const pair = get('comparison');
  const details = get('layers');
  async function draw(frame) {
    raw = frame = clamp(frame);
    const ticket = ++revision;
    const editing = mode === 'edit';
    const comparing = archive.open;
    const includeLayers = editing && details.open;
    gallery.setAttribute('aria-busy', 'true');
    if (comparing) pair.setAttribute('aria-busy', 'true');
    const [comparison, figures, panels] = await Promise.all([
      comparing ? Promise.all(comparisonPictures(frame).map(spec => makeFigure(spec, frame))) : [],
      Promise.all(pictures(frame).map(spec => makeFigure(spec, frame))),
      includeLayers ? Promise.all(layerPictures(frame).map(spec => makeFigure(spec, frame))) : []
    ]);
    if (ticket !== revision) return;
    get('seek').value = String(frame);
    get('prev').disabled = frame === 0;
    get('next').disabled = frame === 198;
    get('raw-label').textContent = formatRaw(frame);
    get('time-label').textContent = (frame / 10).toFixed(1) + ' 秒';
    get('view-title').textContent = titles[mode];
    get('view-coverage').textContent = editing ? 'raw000–198 · 199 帧' : 'raw000–198 · 三摄共 597 帧';
    get('view-note').textContent = frameNote(frame);
    get('view-note').dataset.fallback = String(editing && rawRows.get(frame).kind === 'fallback');
    if (comparing) {
      get('archive-seek').value = String(frame);
      get('archive-prev').disabled = frame === 0;
      get('archive-next').disabled = frame === 198;
      get('archive-label').textContent = formatRaw(frame);
      get('archive-note').textContent = frameNote(frame, true);
      pair.dataset.stage = stage;
      pair.dataset.zoom = String(zoom);
      pair.dataset.raw = String(frame);
      pair.replaceChildren(...comparison);
      pair.setAttribute('aria-busy', 'false');
    }
    markButtons('.routes button', 'mode', mode);
    markButtons('button[data-stage]', 'stage', stage);
    markButtons('button[data-view]', 'view', zoom ? 'tail' : 'full');
    for (const jump of jumps) {
      jump.setAttribute('aria-current', String(Number(jump.dataset.jump) === frame));
      if (jump.hasAttribute('data-edit')) jump.hidden = !editing;
    }
    gallery.dataset.mode = mode;
    gallery.dataset.raw = String(frame);
    gallery.replaceChildren(...figures);
    details.hidden = !editing;
    if (includeLayers) {
      get('layer-description').textContent = panels.length ?
        formatRaw(frame) + ' · 静态场景与 a20 分别使用固定外观参考。' :
        formatRaw(frame) + ' 未收录独立分层图，点击上方帧号查看。';
      get('layer-pictures').replaceChildren(...panels);
    }
    showLinks(frame);
    gallery.setAttribute('aria-busy', 'false');
  }

  function playbackState(active) {
    for (const id of ['play','archive-play']) {
      get(id).textContent = active ? '暂停' : '播放';
      get(id).setAttribute('aria-pressed', String(active));
    }
    get('loop').setAttribute('aria-pressed', String(looping));
  }
  function stop() {
    playing = looping = false;
    clearTimeout(scheduled);
    playbackState(false);
  }
  function move(frame) {
    stop();
    draw(frame);
  }
  async function advance(frame) {
    const start = performance.now();
    const ticket = revision + 1;
    await draw(frame);
    if (!playing || ticket !== revision) return;
    if (raw === 198) return stop();
    scheduled = setTimeout(() => advance(looping && raw === 112 ? 97 : raw + 1),
      Math.max(0, 100 - performance.now() + start));
  }
  function play(loop) {
    if (playing && (!loop || looping)) return stop();
    stop();
    playing = true;
    looping = loop;
    playbackState(true);
    advance(loop ? 97 : raw === 198 ? 0 : raw);
  }

  for (const n of Object.keys(layers.frames)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = n.padStart(3, '0');
    button.dataset.jump = n;
    get('layer-keys').append(button);
  }
  const jumps = [...document.querySelectorAll('[data-jump]')];
  for (const jump of jumps) jump.onclick = () => move(Number(jump.dataset.jump));
  for (const button of modes) button.onclick = () => { mode = button.dataset.mode; move(raw); };
  for (const b of document.querySelectorAll('button[data-stage]')) b.onclick = () => { stage = b.dataset.stage; move(raw); };
  for (const b of document.querySelectorAll('button[data-view]')) b.onclick = () => { zoom = b.dataset.view === 'tail'; move(raw); };
  get('current-edit').onclick = event => {
    if (event.ctrlKey || event.shiftKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    mode = 'edit';
    move(raw);
  };
  details.ontoggle = () => { if (mode === 'edit') move(raw); };
  archive.ontoggle = () => {
    move(raw);
    if (!archive.open) pair.replaceChildren();
  };
  for (const prefix of ['', 'archive-']) {
    get(prefix + 'play').onclick = () => play(false);
    get(prefix + 'seek').oninput = event => move(Number(event.target.value));
    get(prefix + 'prev').onclick = () => move(raw - 1);
    get(prefix + 'next').onclick = () => move(raw + 1);
  }
  get('loop').onclick = () => play(true);
  document.addEventListener('keydown', event => {
    if (event.target.matches('input') || event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.key === 'ArrowLeft') move(raw - 1);
    else if (event.key === 'ArrowRight') move(raw + 1);
    else if (event.code === 'Space' && !event.target.matches('button, summary, a')) play(false);
    else return;
    event.preventDefault();
  });

  for (const [n, label] of [[99,'窗口拼接'],[104,'车尾亮带'],[173,'车轮间隙']]) {
    const [, previous, current] = study.series.recam.find(point => point[0] === n);
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = formatRaw(n-1) + ' → ' + formatRaw(n).slice(-3) + ' · ' + label;
    const value = document.createElement('b');
    const prior = document.createElement('i');
    prior.textContent = previous.toFixed(2);
    value.append(prior, ' → ' + current.toFixed(2));
    b.append(value);
    b.onclick = () => {
      stage = 'recam';
      zoom = true;
      move(n);
      get('archive-view').scrollIntoView({block:'start'});
    };
    get('metrics').append(b);
  }

  get('checkpoint').textContent = layers.checkpoint;
  get('snapshot-time').textContent = study.updated;
  get('formal-count').textContent = '199 × 3 帧';
  get('qwen-count').textContent = rawRows.size + ' 帧';
  if (openComparison) archive.open = true;
  draw(raw).then(() => { if (openComparison) archive.scrollIntoView({block:'start'}); });
})();
