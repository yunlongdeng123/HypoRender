'use strict';
(() => {
  const el = id => document.getElementById(id);
  const node = (tag, text = '') => {
    const n = document.createElement(tag);
    n.textContent = text;
    return n;
  };
  const fail = message => {
    el('error').textContent = message;
    el('error').hidden = false;
    el('gallery').setAttribute('aria-busy', 'false');
  };
  const rows = window.results?.rows;
  if (!Array.isArray(rows) || !rows.length) return fail('未能读取 CPU 抽帧清单。');
  const byKey = new Map(rows.map(row => [row.key, row]));
  if (!byKey.has('base') || !byKey.has('a9_3')) return fail('基准状态或 a9 前移状态缺失。');
  const groups = {
    E2: 'a9 前移',
    E4: '双车起步',
    E5: '闭环轨迹回放',
    a3: 'a3 运动',
    E3: 'a3 删除',
    rig: '自车新视角',
    E1: 'a9 删除'
  };
  const cameras = {front_left:'左前视', front:'正前视', front_right:'右前视'};
  const stages = {native:'35K 原生编辑', control:'可见表面重投影', candidate:'补全后', mask:'区域标记'};
  const names = {
    base:['原位', '原位 · raw070', '三路相机与车辆均保持锚点状态。'],
    a9_1:['前移 1 m', 'a9 前移 1 米'],
    a9_3:['前移 3 m', 'a9 前移 3 米'],
    a9_5:['前移 5 m', 'a9 前移 5 米', '穿透压力测试，已从正式序列排除。'],
    both_5:['双车前移 5 m', 'a9 与 a20 各前移 5 米', '两辆车分别沿自身纵轴移动。'],
    a20_2:['a20 前移 2 m', 'a20 单独前移 2 米', 'a9 与自车保持原位。此项为独立位移测试。'],
    delete_a9:['删除 a9', '移除 a9 · 保留 a20', '检查白色 Mazda 下方路面与黑色皮卡车尾。'],
    delete_a3:['删除 a3', '移除右侧黑色轿车 a3', '检查原车位附近的暗斑与道路纹理。'],
    a3_forward:['前移 2 m', 'a3 前移 2 米'],
    a3_lateral:['左移 0.8 m', 'a3 左移 0.8 米'],
    a3_yaw:['偏航 8°', 'a3 绕车身中心偏航 8°'],
    a3_joint:['联合运动', 'a3 前移 2 米、左移 0.8 米并偏航 8°'],
    ego_yaw:['偏航 4°', '自车偏航 4°'],
    ego_side:['左移 0.5 m', '自车左移 0.5 米'],
    ego_a9:['自车与 a9', '自车前移 1 米并偏航 2°，a9 前移 1 米']
  };
  const labels = row => {
    if (names[row.key]) {
      const [short, long, desc] = names[row.key];
      const note = {
        E2:'a20 保持原位，检查 a9 原位的路面与前方皮卡的遮挡变化。',
        a3:'右侧黑色轿车独立运动，其余车辆与自车保持原位。',
        rig:'三路相机共用同一个自车刚体变换。'
      };
      return [short, long, desc || note[row.group] || ''];
    }
    const t = Number(row.t ?? Number(row.key.split('_')[1]) / 10).toFixed(1) + ' s';
    return [t, groups[row.group] + ' · ' + t, row.group === 'E4'
      ? '仅使用 a20 先起步、a9 随后起步的轨迹，自车与其余车辆固定。'
      : '使用已有闭环中自车与周车的实际仿真位姿，重新渲染三个视角。'];
  };
  const number = x => Number.isFinite(x) ? x.toLocaleString('en-US') : '—';
  const query = new URLSearchParams(location.search);
  const start = byKey.get(query.get('key')) || byKey.get('a9_3');
  let group = start.group in groups ? start.group : 'E2';
  let current = start;
  let camera = ['all', ...Object.keys(cameras)].includes(query.get('camera')) ? query.get('camera') : 'front';
  let mask = query.get('mask') === '1';
  let playing = false, timer = null, revision = 0;
  const groupRows = name => rows.filter(r => r.group === name && r.key !== 'base');
  const samples = () => groupRows(group).filter(r => /^E[45]_\d+$/.test(r.key));
  const press = (button, active) => button.setAttribute('aria-pressed', String(active));
  function button(title, action) {
    const b = node('button', title);
    b.type = 'button';
    b.onclick = action;
    return b;
  }
  function pause() {
    clearTimeout(timer);
    playing = false;
    press(el('play'), false);
    el('play').textContent = '播放抽帧';
  }
  function select(row) {
    pause();
    current = row;
    render();
  }
  function setGroup(name) {
    group = name;
    const choices = groupRows(group);
    const list = [byKey.get('base'), ...choices];
    el('states').replaceChildren(...list.map(row => {
      const overlap = row.contacts?.length > 0;
      const b = button(labels(row)[0] + (overlap ? ' · 重叠' : ''), () => select(row));
      b.dataset.key = row.key;
      b.classList.toggle('warning', overlap);
      return b;
    }));
    for (const b of el('groups').children) press(b, b.dataset.group === group);
    el('transport').hidden = !samples().length;
  }
  for (const [name, title] of Object.entries(groups)) {
    const b = button(title, () => {
      if (name === group) return;
      const paired = byKey.get(current.key.replace(/^E[45]_/, name + '_'));
      setGroup(name);
      const next = paired?.group === name ? paired :
        name === 'E2' ? byKey.get('a9_3') : samples()[0] || groupRows(name)[0];
      select(next);
    });
    b.dataset.group = name;
    b.disabled = groupRows(name).length === 0;
    el('groups').append(b);
  }

  const gallery = el('gallery');
  async function figure(row, cam, stage) {
    const fig = node('figure');
    fig.classList.toggle('selected', stage === 'candidate');
    const caption = node('figcaption');
    caption.append(node('strong', stages[stage]), node('small', cameras[cam]));
    const img = new Image();
    img.src = 'media/' + row.key + '/' + cam + '_' + stage + '.png';
    img.alt = [labels(row)[1], cameras[cam], stages[stage]].join(' · ');
    img.dataset.camera = cam;
    img.dataset.stage = stage;
    const link = node('a');
    link.href = img.src;
    link.target = '_blank';
    link.rel = 'noopener';
    link.append(img);
    fig.append(caption, link);
    await img.decode();
    if (img.naturalWidth !== 480 || img.naturalHeight !== 320) throw Error('画面尺寸不符');
    return fig;
  }
  function showMetrics(row) {
    const cols = [...document.querySelectorAll('thead th')].slice(1).map(x => x.textContent);
    el('metrics').replaceChildren(...Object.entries(cameras).map(([cam, title]) => {
      const {owner_pixels:o, stats:s} = row.views[cam];
      const tr = node('tr');
      tr.dataset.camera = cam;
      tr.classList.toggle('current', camera === cam || camera === 'all');
      const label = node('th', title);
      label.scope = 'row';
      tr.append(label);
      [o.a9, o.a20, o.a3, s.prior_pixels, s.exposed_pixels, s.repair_in_exposure, s.unresolved_pixels, s.shoulder_pixels, s.outside_support_changes]
        .forEach((v, i) => {
          const td = node('td', number(v));
          td.dataset.label = cols[i];
          if (i === 5) {
            td.className = 'repaired';
            td.title = '含周边修复 · Qwen ' + number(s.qwen_pixels) + '　实测路面 ' + number(s.road_pixels);
          }
          if (i === 8 && v > 0) td.className = 'warning';
          tr.append(td);
        });
      return tr;
    }));
  }
  function showState(row) {
    const [, title, note] = labels(row);
    el('state-title').textContent = title;
    el('note').textContent = note;
    if (/^E[45]_/.test(row.key)) {
      const actors = row.group === 'E4' ? ['a20','a9'] : ['自车','a20','a9','a3'];
      const moves = actors.map(a => a + ' ' + row[a==='自车'?'ego':a][0].toFixed(2) + ' m');
      el('note').textContent += '　纵向位移　' + moves.join('　');
    }
    const gap = row.gap_m;
    el('gap').textContent = Number.isFinite(gap) ? gap.toFixed(2) + ' m' : '—';
    el('gap').classList.toggle('warning', Number.isFinite(gap) && gap < 0);
    const pairs = row.contacts || [];
    el('contacts').hidden = pairs.length === 0;
    el('contacts').textContent = pairs.length ? '包围盒重叠 · ' + pairs.map(pair =>
      pair.slice(0, 2).map(v => v === 'ego' ? '自车' : v).join(' 与 ')).join('、') : '';
    for (const b of el('states').children) press(b, b.dataset.key === row.key);
    for (const b of el('cameras').children) press(b, b.dataset.camera === camera);
    press(el('mask'), mask);
    el('legend').hidden = !mask;
    const seq = samples();
    const i = seq.indexOf(row);
    el('prev').disabled = i <= 0;
    el('next').disabled = i === seq.length - 1;
    showMetrics(row);
  }
  async function render() {
    const id = ++revision;
    const row = current;
    const cams = camera === 'all' ? Object.keys(cameras) : [camera];
    const types = Object.keys(stages).filter(v => v !== 'mask' || mask);
    gallery.setAttribute('aria-busy', 'true');
    try {
      const images = await Promise.all(types.flatMap(type => cams.map(c => figure(row, c, type))));
      if (id !== revision) return;
      el('error').hidden = true;
      showState(row);
      gallery.dataset.key = row.key;
      gallery.dataset.camera = camera;
      gallery.classList.toggle('with-mask', mask);
      gallery.replaceChildren(...images);
      gallery.setAttribute('aria-busy', 'false');
    } catch (error) {
      if (id !== revision) return;
      pause();
      gallery.replaceChildren();
      fail(row.key + ' 未能显示，' + error.message);
      return;
    }
    if (playing) {
      const seq = samples();
      const i = seq.indexOf(row);
      if (i < 0 || i === seq.length - 1) return pause();
      const next = seq[i+1];
      timer = setTimeout(() => {
        current = next;
        render();
      }, Math.max(200, (next.t - row.t) * 1000 || 600));
    }
  }
  for (const b of el('cameras').children) {
    b.onclick = () => { camera = b.dataset.camera; select(current); };
  }
  el('mask').onclick = () => { mask = !mask; select(current); };
  el('prev').onclick = () => {
    const seq = samples();
    if (seq.indexOf(current) > 0) select(seq[seq.indexOf(current)-1]);
  };
  el('next').onclick = () => {
    const seq = samples();
    const next = seq[seq.indexOf(current)+1];
    if (next) select(next);
  };
  el('play').onclick = () => {
    if (playing) return pause();
    const seq = samples();
    if (!seq.length) return;
    if (!seq.includes(current) || seq.indexOf(current) === seq.length-1) current = seq[0];
    playing = true;
    press(el('play'), true);
    el('play').textContent = '暂停';
    render();
  };
  el('count').textContent = 'CPU 抽帧 · ' + rows.length + ' 个状态 × 3 路';
  const video = el('movie');
  const clipNames = {queue:'3.0–8.0 秒 · 51 帧 · 左为原生编辑，右为补全后',
    queue_rig:'3.0–4.8 秒 · 19 帧 · 上为原生编辑，下为补全后',
    ego_rig:'3.0–4.8 秒 · 19 帧 · 上为原生编辑，下为补全后'};
  function chooseClip(name) {
    video.pause();
    video.src = 'media/' + name + '.mp4';
    for (const b of el('clips').children) press(b, b.dataset.clip === name);
    el('clip-note').textContent = clipNames[name];
    const values = window.results.deltas[name];
    el('diff').textContent = '正前视固定车尾区域平均相邻帧色差　原生 ' + values[0] + '　补全后 ' + values[1] + '　·　0–255，含实际运动';
  }
  for (const b of el('clips').children) b.onclick = () => chooseClip(b.dataset.clip);
  chooseClip(query.get('clip') in clipNames ? query.get('clip') : 'queue');
  setGroup(group);
  render();
})();
