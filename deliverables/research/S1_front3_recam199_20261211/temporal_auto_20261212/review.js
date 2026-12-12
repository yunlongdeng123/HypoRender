'use strict';
(() => {
  const byId = id => document.getElementById(id);
  const node = (tag, text) => {
    const target = document.createElement(tag);
    target.textContent = text;
    return target;
  };
  const params = new URLSearchParams(location.search);
  const rawName = n => 'raw' + String(n).padStart(3, '0');
  const clamp = n => Math.max(0, Math.min(198, Math.round(n)));
  const kinds = {reuse:'沿用原结果', canonical:'统一画布', matched:'等倍率', hard:'硬约束修复', fallback:'回退'};
  const modes = {
    qwen: ['original','qwen'],
    recam: ['oldReCam','recam'],
    chain: ['qwen','recam']
  };
  const names = {
    original:'原版 Qwen', qwen:'本轮 Qwen',
    oldReCam:'原版 ReCam', recam:'本轮 ReCam'
  };
  let mode = Object.hasOwn(modes, params.get('mode')) ? params.get('mode') : 'qwen';
  let view = params.get('view') === 'tail' ? 'tail' : 'full';
  let raw = clamp(Number(params.get('raw') || '103'));
  if (!Number.isFinite(raw)) raw = 103;
  let complete = false;
  let rows = new Map(), risks = [], revision = 0, rendering = 0;
  let playing = false, looping = false, timer, refreshTimer, loading = false;
  const pathSet = path => typeof path === 'string' && path.trim() !== '';
  let series = {}, chartKey = '';
  function showTrend() {
    const group = series[mode];
    byId('trend').hidden = !group?.length;
    if (!group?.length) return;
    if (chartKey !== mode) {
      chartKey = mode;
      byId('trendTitle').textContent = mode === 'qwen' ? 'Qwen · a20 尾灯对齐帧间差' : 'ReCam · a20 固定车尾区域帧间差';
      const height = Math.max(60, ...group.flatMap(point=>point.slice(1)));
      for (const [name, index] of [['traceOld',1],['traceNew',2]]) {
        const line = group.map((point,k) => (k ? 'L':'M') + (point[0]-58)*8 + ' ' + (106-100*point[index]/height).toFixed(2));
        byId(name).setAttribute('d',line.join(' '));
      }
    }
    const point = group[raw-58];
    byId('edge').textContent = point ? rawName(raw-1) + ' → ' + rawName(raw) : '当前帧在统计区间外';
    byId('prior').textContent = point ? point[1].toFixed(2) : '—';
    byId('current').textContent = point ? point[2].toFixed(2) : '—';
    byId('marker').setAttribute('d',point ? 'M'+(raw-58)*8+' 0V112' : '');
  }
  byId('chart').onclick = event => {
    const box = event.currentTarget.getBoundingClientRect();
    seek(58 + 140 * (event.clientX - box.left) / box.width);
  };

  // Only the original comparison has a fixed path. Never synthesize missing candidates.
  function frameSpec(key, item) {
    const path = key === 'original' ? '../media/qwen/delete_qwen/' + rawName(raw) + '.png' : item[key];
    const recam = key === 'recam' || key === 'oldReCam';
    const title = names[key];
    if (!pathSet(path)) return {title, recam, message: complete ? '未提供此帧' : '此帧待更新'};
    const url = new URL(path, document.baseURI);
    if (key === 'qwen' || key === 'recam') url.searchParams.set('rev', revision);
    return {title, recam, path:url.href};
  }

  async function readFrame(spec) {
    if (!spec.path) return spec;
    const image = new Image();
    image.src = spec.path;
    try {
      await image.decode();
      return {...spec, image};
    } catch {
      return {...spec, message:'图像读取失败'};
    }
  }

  // ReCam uses a center crop of the resized render. Express the rear ROI in render pixels.
  function present(spec) {
    if (!spec.image) return node('span', spec.message);
    const {image, recam} = spec;
    const link = node('a', '');
    link.href = spec.path;
    link.target = '_blank';
    link.rel = 'noopener';
    link.setAttribute('aria-label', '查看' + spec.title + ' ' + rawName(raw) + '原图');
    if (view === 'full' && (mode !== 'chain' || recam)) {
      image.alt = spec.title + ' ' + rawName(raw);
      link.append(image);
    } else {
      const canvas = document.createElement('canvas');
      const x = image.naturalWidth / 480;
      const y = recam ? x : image.naturalHeight / 320;
      const offset = (image.naturalHeight - 320 * y) / 2;
      let sx, sy, sw, sh;
      if (view === 'tail') {
        sx = 175 * x;
        sy = 158 * y + offset;
        sw = 125 * x;
        sh = 98 * y;
      } else {
        sx = 0;
        sw = image.naturalWidth;
        sh = sw * 480 / 832;
        sy = (image.naturalHeight - sh) / 2;
      }
      canvas.width = Math.round(sw);
      canvas.height = Math.round(sh);
      canvas.getContext('2d').drawImage(image, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
      link.append(canvas);
    }
    return link;
  }

  const riskLabel = value => value === true ? '有风险' : value === false ? '未标记' : '待评估';
  async function render(continuous = false) {
    const current = ++rendering;
    const start = performance.now();
    clearTimeout(timer);
    const item = rows.get(raw) || {};
    const specs = modes[mode].map(key => frameSpec(key, item));
    const pending = Promise.all(specs.map(readFrame));
    // During playback keep the previous pair and its timestamps visible until both decodes finish.
    if (continuous) {
      await pending;
      if (rendering !== current) return;
    }
    byId('seek').value = raw;
    byId('raw').value = rawName(raw);
    showTrend();
    byId('prev').disabled = raw === 0;
    byId('next').disabled = raw === 198;
    byId('pair').dataset.layout = view === 'tail' ? 'tail' : mode;
    for (const button of document.querySelectorAll('[data-mode], [data-view], [data-raw]')) {
      button.setAttribute('aria-pressed', button.dataset.mode === mode ||
        button.dataset.view === view || button.dataset.raw === String(raw));
    }
    byId('kind').textContent = kinds[item.kind] || (complete ? '无处理记录' : '待更新');
    byId('note').textContent = item.note || '';
    byId('flag').hidden = mode === 'recam' || [item.riskBefore, item.riskAfter].every(value => typeof value !== 'boolean');
    byId('flag').textContent = 'Qwen 单帧风险　' + riskLabel(item.riskBefore) + ' → ' + riskLabel(item.riskAfter);
    const sides = ['left','right'];
    sides.forEach((side, i) => {
      byId(side + 'Title').textContent = specs[i].title;
      byId(side + 'Meta').textContent = rawName(raw);
      if (!continuous) byId(side).replaceChildren(node('span', '载入中'));
    });
    // Commit both frames at once. Old asynchronous decodes cannot overwrite a newer seek.
    const frames = await pending;
    if (rendering !== current) return;
    sides.forEach((side, i) => {
      byId(side).replaceChildren(present(frames[i]));
    });
    if (playing) {
      if (raw === 198) pause();
      else timer = setTimeout(() => {
        raw = looping && raw >= 112 ? 97 : raw + 1;
        render(true);
      }, Math.max(0, 1000 / Number(byId('speed').value) - (performance.now() - start)));
    }
  }

  function pause() {
    clearTimeout(timer);
    playing = false;
    looping = false;
    byId('loop').setAttribute('aria-pressed', 'false');
    byId('play').textContent = '播放';
  }
  function seek(n) {
    pause();
    raw = clamp(n);
    render();
  }
  function toggle() {
    if (playing) return pause();
    if (raw === 198) raw = 0;
    playing = true;
    byId('play').textContent = '暂停';
    render();
  }

  for (const n of [1,57,97,98,99,102,103,104,112,119,172,173,198]) {
    const button = node('button', rawName(n).slice(3));
    button.dataset.raw = n;
    button.onclick = () => seek(n);
    byId('keyframes').append(button);
  }
  for (const button of document.querySelectorAll('[data-mode]')) {
    button.onclick = () => { mode = button.dataset.mode; render(); };
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.onclick = () => { view = button.dataset.view; render(); };
  }
  byId('play').onclick = toggle;
  byId('loop').onclick = () => {
    if (looping) return pause();
    pause();
    looping = true;
    byId('loop').setAttribute('aria-pressed', 'true');
    raw = 97;
    toggle();
  };
  byId('seek').oninput = event => seek(Number(event.target.value));
  byId('prev').onclick = () => seek(raw - 1);
  byId('next').onclick = () => seek(raw + 1);
  byId('riskNext').onclick = () => seek(risks.find(n => n > raw) ?? risks[0]);
  document.addEventListener('keydown', event => {
    if (event.target.matches('input, select') || event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.key === 'ArrowLeft') seek(raw - 1);
    else if (event.key === 'ArrowRight') seek(raw + 1);
    else if (event.code === 'Space' && !event.target.matches('button')) toggle();
    else return;
    event.preventDefault();
  });

  async function showSequence() {
    byId('reel').hidden = !complete;
    if (!complete || byId('sequence').childElementCount) return;
    const labels = node('div','');
    labels.append(node('span',''),node('span','原版'),node('strong','本轮'));
    const cells = await Promise.all([98,99,100,101,102,103,104,172,173,174].map(async n=>{
      const button = node('button','');
      button.append(node('span',rawName(n)));
      button.onclick = () => {
        mode = 'recam';
        view = 'tail';
        seek(n);
        byId('mode').scrollIntoView({block:'start'});
      };
      for (const key of ['oldReCam','recam']) {
        const img = new Image();
        img.src = rows.get(n)[key];
        await img.decode();
        const canvas = document.createElement('canvas');
        canvas.width=217; canvas.height=170;
        canvas.getContext('2d').drawImage(img,303,236,217,170,0,0,217,170);
        const thumb = new Image();
        thumb.alt=names[key]+' · a20 车尾 '+rawName(n);
        try {
          thumb.src=canvas.toDataURL();
          button.append(thumb);
        } catch (error) {
          // Local file previews can draw the crop but Chrome may block canvas readback.
          if (location.protocol !== 'file:' || error.name !== 'SecurityError') throw error;
          canvas.setAttribute('role', 'img');
          canvas.setAttribute('aria-label', thumb.alt);
          canvas.style.cssText='display:block;width:100%;height:auto;aspect-ratio:217/170';
          button.append(canvas);
        }
      }
      return button;
    }));
    byId('sequence').replaceChildren(labels,...cells);
  }
  function showStudy(study) {
    series = study.series || {};
    chartKey = '';
    rows = new Map();
    for (const item of study.rows) {
      if (Number.isInteger(item?.raw) && item.raw >= 0 && item.raw <= 198) rows.set(item.raw, item);
    }
    const list = Array.from(rows.values());
    revision++;
    complete = study.status === 'complete';
    byId('outputs').hidden = !complete;
    showSequence();
    byId('updated').textContent = study.updated || '';
    byId('status').textContent = complete ? '已完成' : '进行中';
    byId('stage').textContent = study.stage || '';
    byId('qCount').textContent = list.filter(row => pathSet(row.qwen)).length + '/199';
    byId('rCount').textContent = list.filter(row => pathSet(row.recam)).length + '/199';
    risks = list.filter(row => row.riskBefore === true).map(row => row.raw).sort((a,b) => a-b);
    byId('riskNext').disabled = !risks.length;
    byId('risk').replaceChildren(...risks.map(n => {
      const tick = document.createElement('i');
      tick.style.left = n * 100 / 198 + '%';
      return tick;
    }));
    byId('probe').textContent = study.probe || '待更新';
    byId('method').textContent = study.method || '待更新';
    const metrics = Array.isArray(study.metrics) ? study.metrics : [];
    byId('metricSection').hidden = !metrics.length;
    byId('metrics').replaceChildren(...metrics.map(entry => {
      const tr = document.createElement('tr');
      const label = entry.name + (entry.unit ? '（' + entry.unit + '）' : '');
      tr.append(node('th', label), node('td', entry.before ?? '—'), node('td', entry.after ?? '—'));
      return tr;
    }));
    const rounds = Array.isArray(study.rounds) ? study.rounds : [];
    byId('roundSection').hidden = !rounds.length;
    byId('rounds').replaceChildren(...rounds.map(entry => {
      const line = document.createElement('li');
      line.append(node('b', entry.name), node('strong', entry.result), node('p', entry.detail));
      return line;
    }));
    byId('error').hidden = true;
    render();
  }

  // A regular script works for file:// previews, where fetch() is often blocked.
  function reload() {
    if (loading) return;
    loading = true;
    clearTimeout(refreshTimer);
    byId('refresh').disabled = true;
    window.autoStudy = undefined;
    const script = document.createElement('script');
    script.src = 'data.js?t=' + Date.now();
    script.onload = script.onerror = () => {
      script.remove();
      loading = false;
      byId('refresh').disabled = false;
      if (Array.isArray(window.autoStudy?.rows)) {
        showStudy(window.autoStudy);
      } else {
        byId('error').hidden = false;
        byId('error').textContent = revision ? '更新失败，当前仍显示上次记录。' : '尚未读取到本地实验清单。';
      }
      if (!complete) refreshTimer = setTimeout(reload, 30000);
    };
    document.head.append(script);
  }
  byId('refresh').onclick = reload;
  byId('metricSection').hidden = byId('roundSection').hidden = true;
  render();
  reload();
})();
