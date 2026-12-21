/* Native 35K a17 distance sweep. Reference geometry from diag/range_probe.json. */
(function () {
  'use strict';
  const times = [60, 70, 75, 85];
  const base = [9.883489, 6.979433, 5.606012, 3.016177];
  const labels = {uniad: 'UniAD', vad: 'VAD', sd: 'SparseDrive'};
  const gaps = ['gap15','gap12','gap08','gap06','gap04','gap02','gap01'];
  const fmt = (x, n = 3) => Number.isFinite(x) ? x.toFixed(n) : '—';
  const signed = (v, n) => (v > 0 ? '+' : '') + fmt(v, n);
  const gap = k => Number(k.slice(3));
  const raw = n => 'raw' + String(n).padStart(3, '0');
  const css = `
  .range-study {min-width:0;max-width:100%;font-variant-numeric:tabular-nums}
  .range-study .rg-head {display:flex;align-items:center;flex-wrap:wrap;gap:6px 18px;justify-content:space-between;margin:10px 0}
  .range-study .rg-choice {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:10px 0}
  .range-study .rg-choice button {text-align:left;display:grid;grid-template-columns:1fr auto;gap:3px 8px;align-items:center;padding:9px 12px;font-weight:600}
  .range-study .rg-choice strong {font-size:17px;font-variant-numeric:tabular-nums}
  .range-study .rg-choice small {grid-column:1/-1;font-weight:400}
  .range-study .rg-view {overflow-x:auto;max-width:100%}
  .range-study table {width:100%;table-layout:fixed;min-width:478px;white-space:nowrap;border-collapse:collapse}
  .range-study th,.range-study td {text-align:right;padding:6px 10px;vertical-align:middle}
  .range-study th:first-child,.range-study td:first-child {text-align:left}
  .range-study .rg-hit {color:var(--mint,#6ce2c0)}
  .range-study .rg-miss {color:var(--warn,#ffbc86)}
  .range-study .rg-soft {color:var(--sub,#aabfd2);font-size:13px;display:block}
  .range-study .rg-count {font-size:15px;font-weight:600}
  .range-study .rg-bar {display:inline-flex;gap:3px;width:52px;margin-right:8px;vertical-align:middle}
  .range-study .rg-bar i {display:block;flex:1;background:#354e61;border-radius:2px;height:7px}
  .range-study .rg-bar i.on {background:#6ce2c0}
  .range-study .rg-compare {background:rgba(84,166,222,.07)}
  .range-study tr.rg-origin {border-top:2px solid #416789}
  .range-study td.rg-focus,.range-study th.rg-focus {background:rgba(134,185,231,.055)}
  .range-study .rg-legend {font-size:13px;margin:7px 0 0}
  .range-study .rg-tip {margin:5px 0 10px}
  @media(max-width:820px) {
    .range-study .rg-choice button {display:block;font-size:13px;padding:7px}
    .range-study .rg-choice strong,.range-study .rg-choice small {display:block;font-size:13px}
    .range-study .rg-choice strong {font-size:15px}
    .range-study .rg-choice small {font-size:12px}
    .range-study .rg-bar {display:none}
    .range-study th,.range-study td {padding:6px 5px}
  }
  @media(max-width:570px) {
    .range-study .rg-choice {gap:5px}
    .range-study .rg-choice small {font-size:11px}
    .range-study .rg-choice button {padding:7px 4px;text-align:center;font-size:12px}
    .range-study table {font-size:12px;min-width:300px}
    .range-study .rg-count,.range-study th {font-size:12px}
    .range-study .rg-soft {font-size:11px}
    .range-study th,.range-study td {padding:6px 2px}
    .range-study .rg-head small {font-size:12px}
  }`;

  window.renderGpuRange = function (root, data, helpers) {
    const models = (data.summary || data).models || data;
    const names = Object.keys(labels).filter(k => models[k]?.range?.cold && models[k].range.warm);
    if (!names.length) {
      root.textContent = '距离回放尚无可核验数据。';
      return;
    }
    const panel = document.createElement('div');
    panel.className = 'range-study';
    root.replaceChildren(panel);
    panel.innerHTML = `<style>${css}</style>
      <div class="rg-head"><div class="seg" role="group" aria-label="距离对照的历史条件">
        <button type="button" data-rg-mode="cold">冷启动</button>
        <button type="button" data-rg-mode="warm">保留历史</button></div>
        <small>三目 35K 原生 · 仅移动 a17 · 4 个时刻</small></div>
      <p class="rg-tip"></p>
      <div class="rg-head"><h3>净距从 12 米缩至 6 米</h3><small>匹配次数 / 4　·　选择模型查看各档</small></div>
      <div class="rg-choice" role="group" aria-label="距离对照模型"></div>
      <div aria-live="polite" class="rg-body"></div>`;
    let mode = 'cold', model = names[0];
    const get = selector => panel.querySelector(selector);
    for (const key of names) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.dataset.rgModel = key;
      get('.rg-choice').append(btn);
    }
    function draw() {
      const warm = mode === 'warm';
      get('.rg-tip').textContent = warm
        ? '每次都恢复加塞原轨迹的历史，仅替换当前帧。下排为相对原位的纵向移动，正号表示前移。位置突变也会影响跟踪。'
        : '逐帧清空模型历史。下排为正前视中车身三维框的投影入画率。6 至 15 米均完整入画，4 米及以内出现底部裁切。';
      panel.querySelectorAll('[data-rg-mode]').forEach(b =>
        b.setAttribute('aria-pressed', String(b.dataset.rgMode === mode)));
      panel.querySelectorAll('[data-rg-model]').forEach(b => {
        const k = b.dataset.rgModel;
        const r = models[k].range[mode];
        b.setAttribute('aria-pressed', String(k === model));
        const delta = r.full_hull_12_to_6m?.mean_delta_local;
        b.innerHTML = `<span>${labels[k]}</span>
          <strong>${r.by_gap.gap12.hits}/4 → ${r.by_gap.gap06.hits}/4</strong>
          <small>分数均差 ${Number.isFinite(delta) ? signed(delta,3) : '—'}</small>`;
      });
      const by = models[model].range[mode].by_gap;
      const obs = Array.isArray(data.range?.[model]) ? data.range[model].filter(r => r.mode === mode) : [];
      const records = new Map(obs.map(r => [r.name+'-'+r.raw, r.a17]));
      const hasOrigin = times.every(t => records.has('origin-'+t)) || by.origin;
      const groups = hasOrigin ? [...gaps,'origin'] : gaps;
      const detailed = records.size > 0 || !!by.gap06.hit;
      const rows = groups.map(k => {
        const original = k === 'origin';
        const points = times.map(t => records.get(k+'-'+t));
        const n = by[k]?.hits ?? points.filter(p => p?.hit).length;
        const bar = [0,1,2,3].map(i => '<i class="'+(i<n?'on':'')+'"></i>').join('');
        const cells = points.map((p,i) => {
          const match = p?.hit ?? by[k]?.hit?.[i];
          const cls = match == null ? '' : match ? 'rg-hit' : 'rg-miss';
          const v = model === 'uniad' && p?.query ? p.query : p;
          const score = v?.within === false ? '—' : fmt(p?.local ?? by[k]?.local?.[i]);
          const second = original ? fmt(base[i],2)+' m' : warm
            ? signed(gap(k)-base[i],2)+' m' : fmt(100*by[k].fraction[i], gap(k)<6?1:0)+'%';
          const extra = p ? (p.hit?'已匹配':'未匹配') + (v?.within ? ' · 中心误差 '+fmt(v.error_m,2)+' 米' : ' · 2.5 米内无候选') : '';
          return `<td class="${i===2?'rg-focus':''}" title="${extra}"><span class="${cls}">${score}</span><span class="rg-soft">${second}</span></td>`;
        }).join('');
        const marker = original ? 'rg-origin' : k==='gap12'||k==='gap06' ? 'rg-compare' : '';
        return `<tr class="${marker}"><td>${original?'原位':gap(k)+' m'}</td>
          <td class="rg-count"><span class="rg-bar" aria-hidden="true">${bar}</span>${n}/4</td>${cells}</tr>`;
      }).join('');
      const legend = detailed
        ? '<span class="rg-hit">绿色已匹配</span>，<span class="rg-miss">橙色未匹配</span>。' : '';
      const metric = model==='uniad' ? 'UniAD 展示过滤前候选分数，按最终输出判定匹配。' : labels[model]+' 展示解码候选分数。';
      get('.rg-body').innerHTML = `<div class="rg-view"><table aria-label="${labels[model]} 各净距局部分数与匹配次数">
        <thead><tr><th>净距</th><th>匹配</th>${times.map(t => '<th class="'+(t===75?'rg-focus':'')+'">'+raw(t)+'</th>').join('')}</tr></thead>
        <tbody>${rows}</tbody></table></div>
        <p class="rg-legend">${legend}${metric}${records.size?'横线表示 2.5 米内无对应候选，均差按零计。':'无对应候选时分数按零计。'}${hasOrigin?'原位行下排为当帧净距。':''}</p>`;
    }
    panel.addEventListener('click', event => {
      const b = event.target.closest('button');
      if (!b || !panel.contains(b)) return;
      if (b.dataset.rgMode) mode = b.dataset.rgMode;
      else if (b.dataset.rgModel) model = b.dataset.rgModel;
      else return;
      draw();
    });
    draw();
  };
})();
