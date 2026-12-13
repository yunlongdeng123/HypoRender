(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const fail = message => { $('error').hidden = false; $('error').textContent = message; };
  const data = window.scene065;
  if (!data?.media?.stills) return fail('未载入数据，请检查同目录的 data.js。');
  const {media, audit, probe, smoke, complete} = data;
  const {stills, videos = {}} = media;
  if (media.checkpoint !== probe?.checkpoint || media.checkpoint !== audit?.checkpoint || audit.run !== media.run)
    return fail('媒体与核验记录来源不同，请检查本次发布数据。');
  const cams = {front_left:'左前视', front:'正前视', front_right:'右前视'};
  const cameraKeys = Object.keys(cams);
  const methods = {compare:'并排对照', anchor:'编辑前', native:'S1 原生', candidate:'外观修复', recam:'ReCam', static:'静态层'};
  const names = {
    a9_1:'a9 前移 1 米', a9_3:'a9 前移 3 米', both_5:'双车各前移 5 米', a20_2:'a20 前移 2 米',
    delete_a9:'删除 a9', delete_a3:'删除 a3', a3_forward:'a3 前移 2 米', a3_lateral:'a3 左移 0.8 米',
    a3_yaw:'a3 偏航 8°', a3_joint:'a3 平移与偏航', ego_yaw:'自车偏航 4°', ego_side:'自车左移 0.5 米',
    ego_a9:'自车与 a9 联动', base:'初始场景', base_restore:'恢复原位',
    E4:'双车起停', E5:'自车联动'
  };
  const notes = {
    a9:'观察白色 Mazda 原车位的路面、车道线与车尾下缘。',
    both_5:'a9 与 a20 同时沿各自车身纵轴前移 5 米。单独前移 a9 会与 a20 重叠。',
    a20_2:'黑色皮卡前移，白色 Mazda 保持原位。',
    E4:'a20 先起步，a9 随后跟进。自车机位固定。',
    E5:'自车与周围车辆同时运动，三路相机随自车保持刚性同步。',
    delete_a3:'观察右侧黑色轿车原车位的路面纹理与残留暗斑。',
    delete_a9:'删除白色 Mazda，保留前方黑色皮卡 a20。',
    a3:'观察右侧黑色轿车、车影和新显露路面。',
    ego:'三路相机同步移动。观察前车投影及遮挡边缘。',
    ego_a9:'自车前移 1 米并偏航 2°，a9 前移 1 米。',
    base:'对照编辑前和恢复原位后的渲染结果。'
  };
  const pad = n => String(n).padStart(3, '0');
  const keyAt = (c, i) => c + '_' + pad(i);
  const format = n => Number(n).toLocaleString('en-US');
  const windows = ['E4', 'E5'];
  const hasVideo = c => !!videos[c]?.candidate;
  const published = c => cameraKeys.filter(cam => videos[c]?.recam?.[cam]);
  const count = windows.reduce((n,c) => n+published(c).length, 0);
  const formal = !!media.stages?.s1_formal;
  const routes = {
    a9:[formal?'前车位移':'a9 前移', ['a9_3', 'a9_1', 'both_5', 'a20_2']],
    E4:[names.E4, []], E5:[names.E5, []],
    remove:['单车删除', ['delete_a3','delete_a9']],
    a3:['a3 运动', ['a3_forward','a3_lateral','a3_yaw','a3_joint']],
    ego:['自车姿态', ['ego_a9','ego_yaw','ego_side']],
    base:['原位恢复', ['base','base_restore']]
  };
  for (const c of windows) routes[c][1] = Object.keys(stills).filter(k => k.startsWith(c+'_')).sort();
  for (const r of Object.values(routes)) r[1] = r[1].filter(k => !!stills[k]);
  const groups = Object.keys(routes).filter(g => hasVideo(g) || routes[g][1].length);
  const groupFor = key => groups.find(g => routes[g][1].includes(key) ||
    (hasVideo(g) && new RegExp('^'+g+'_[0-9]{3}$').test(key) && Number(key.slice(3))<=120));
  const params = new URLSearchParams(location.search);
  const initial = params.get('key');
  const latest = windows.filter(c => published(c).length).pop();
  let group = groupFor(initial) || latest || windows.find(hasVideo) || groups[0];
  if (!group) return fail('当前没有已发布的画面。');
  let key = groupFor(initial) ? initial : routes[group][1][0];
  let t = initial === key && windows.includes(group) ? Number(key.slice(-3)) : group==='E5' ? 42 : 48;
  let camera = params.get('camera') || '';
  if (camera === 'all') camera = 'triple';
  if (![...cameraKeys, 'triple'].includes(camera)) {
    const ready = published(group);
    camera = ready.length === 3 ? 'triple' : ready.includes('front') ? 'front' : ready[0] || 'front';
  }
  let method = params.get('method') || (camera === 'triple' ? 'recam' : 'compare');
  let playing = false, timer, controller, png = false, session;
  const clip = () => hasVideo(group);
  const triple = () => camera === 'triple';
  const activeKey = () => clip() ? keyAt(group, t) : key;
  const visibleCams = () => triple() ? cameraKeys : [camera];
  const screen = $('screen');

  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function option(text, fn, selected) {
    const n = el('button', text);
    n.type = 'button';
    if (typeof selected === 'boolean') n.setAttribute('aria-pressed', String(selected));
    n.onclick = fn;
    return n;
  }
  function options(id, map, active, fn) {
    $(id).replaceChildren(...Object.entries(map).map(([k, label]) => {
      const n = option(label, () => fn(k), active===k);
      n.dataset.value = k;
      return n;
    }));
  }
  function metric(parent, label, value) {
    const span = el('span', label+' ');
    span.append(el('strong', value));
    parent.append(span);
  }
  function source(m, c) {
    if (m === 'anchor') return stills.base?.native?.[c];
    return stills[activeKey()]?.[m]?.[c];
  }
  const stillReady = m => visibleCams().every(c => source(m,c));
  const ready = m => clip() ? !!videos[group]?.[m]?.[camera] : stillReady(m);
  function layers() {
    const main = ['native','candidate','recam'].filter(ready);
    return method === 'compare' ? main : [method];
  }
  function jump(k, c='front', m='compare') {
    const dest = groupFor(k);
    if (!dest) return;
    group = dest; key = k; camera = c; method = m; png = false;
    if (clip()) t = Number(k.slice(-3));
    render();
    $('groups').scrollIntoView({block:'start'});
  }
  function selectGroup(g) {
    const oldClip = clip();
    group = g;
    if (!oldClip) t = g==='E5' ? 42 : 48;
    key = routes[group][1][0];
    png = false;
    if (['static','anchor'].includes(method)) method='compare';
    render();
  }
  function navigation() {
    const keyNow = activeKey();
    options('groups', Object.fromEntries(groups.map(g => [g,routes[g][0]])), group, selectGroup);
    const choices = routes[group][1];
    $('states').hidden = clip() || choices.length < 2;
    if (!$('states').hidden) options('states', Object.fromEntries(choices.map(k => [k,names[k] || k])),
      key, k => { key = k; render(); });
    $('title').textContent = names[keyNow] || names[group];
    const demo = !clip() && stills[keyNow]?.native?.front?.stages?.includes('probe');
    $('type').textContent = clip() ? group+' · 正式序列' :
      (demo ? '工程探针' : '正式静帧') + (windows.includes(group) ? ' · '+Number(keyNow.slice(-3))/10+' 秒' : '');
    $('description').textContent = notes[keyNow] || notes[group] || '';
    options('camera', {...cams, triple:clip()?'三目同步':'三目并排'}, camera, c => {
      camera = c;
      if (triple() && method === 'compare') method = ready('recam') ? 'recam' : 'candidate';
      else if (!triple() && !['static','anchor'].includes(method)) method = 'compare';
      render();
    });
    const available = ['compare'];
    if (!clip() && keyNow !== 'base' && stillReady('anchor')) available.push('anchor');
    available.push(...['native','candidate','recam'].filter(ready));
    if ((!clip() || png) && stillReady('static')) available.push('static');
    if (!available.includes(method)) method = triple() ? 'candidate' : 'compare';
    options('method', Object.fromEntries(available.map(m => [m,methods[m]])), method, m => {
      method = m; render();
    });
    $('transport').hidden = !clip();
    $('time').value = String(t);
    if (clip()) {
      const marks = new Map([0,42,48,80,120].map(n=>[n, (n/10).toFixed(1)+' 秒']));
      const views = triple() ? cameraKeys : [camera];
      const peaks = views.flatMap(cam => {
        const route = group+'_'+cam;
        const summary = audit.stages?.[ready('recam') ? route : 's1_formal']?.windows?.[route];
        return summary?.peaks || [];
      }).filter(p => p.value>0).sort((a,b)=>b.value-a.value);
      const signals = new Map();
      for (const p of peaks) {
        const n = Number(p.key.slice(-3));
        if (signals.has(n)) continue;
        const part = {road:'路面',context:'背景'}[p.region] || p.region;
        marks.set(n, part+' · '+(n/10).toFixed(1)+' 秒');
        signals.set(n, part+' 区域运动补偿后的帧间 RGB 变化增量峰值 '+p.value.toFixed(2));
        if (signals.size===3) break;
      }
      $('jumps').replaceChildren(...[...marks].sort((a,b)=>a[0]-b[0]).map(([n,label]) => {
        const b = option(label, ()=>seek(n), n===t);
        b.dataset.step = String(n);
        if (signals.has(n)) { b.title = signals.get(n); b.className = 'signal'; }
        return b;
      }));
    }
  }
  function updateLabels() {
    const k = activeKey();
    if (clip()) {
      $('clock').textContent = pad(t)+' 步 · '+(t/10).toFixed(1)+' 秒';
      $('time').value = t;
      for (const b of $('jumps').children) b.setAttribute('aria-pressed', String(+b.dataset.step===t));
    }
    $('png').hidden = !clip() || !layers().every(stillReady);
    $('png').textContent = png ? '返回视频' : '查看同帧原图';
    $('caption').textContent = method==='static' ? '独立静态层 · 含当前车辆投影的阴影' :
      method==='anchor' ? 'raw070 · 初始机位与原有车辆' :
      (clip() && !png ? '视频' : 'PNG')+'　·　每摄 832 × 480'+
      (clip() && !ready('recam') ? '　·　当前机位的 ReCam 待发布' : '');
    const snap = probe?.snapshots?.[k]?.[camera];
    const obs = $('observations');
    obs.replaceChildren();
    obs.hidden = !snap || method==='anchor' || method==='static';
    if (!obs.hidden) {
      metric(obs,'S1 归属像素 · 480 × 320', ['a9','a20','a3'].map(n => n+' '+format(snap.owner_pixels[n])).join('　'));
      if (snap.gap_m != null) metric(obs,'a9 与 a20 净距',snap.gap_m.toFixed(2)+' m');
      if (snap.road?.pixels) {
        metric(obs,'新显露路面',format(snap.road.pixels)+' px');
        metric(obs,'路面暗像素 · 修复前后',snap.road.src_dark+' → '+snap.road.out_dark);
      }
    }
  }
  function mediaPromise(node, event, signal) {
    return new Promise((resolve,reject) => {
      const finish = (fn, value) => {
        node.removeEventListener(event, success);
        node.removeEventListener('error', failure);
        signal.removeEventListener('abort', cancel);
        fn(value);
      };
      const success = () => finish(resolve);
      const failure = () => finish(reject, new Error('媒体加载失败，请核对本地文件和 H.264 支持。'));
      const cancel = () => finish(reject, new Error('cancelled'));
      if (signal.aborted) return cancel();
      node.addEventListener(event, success);
      node.addEventListener('error', failure);
      signal.addEventListener('abort', cancel);
    });
  }
  function tile(m, c, useVideo, ctx) {
    const entry = useVideo ? videos[group][m][c] : source(m,c);
    const name = methods[m] + (m==='static' && formal ? ' · 工程探针' : '');
    const tile = el('figure', undefined, c==='triple'?'triple':'');
    tile.dataset.layer = m;
    const head = el('figcaption', name);
    const link = el('a', (cams[c] || '三目')+' ↗');
    link.href = 'media/'+entry.path;
    link.target = '_blank';
    link.rel = 'noopener';
    link.title = '新窗口打开'+name;
    head.append(link);
    tile.append(head);
    if (c==='triple') {
      const labels = el('div', undefined, 'labels');
      labels.append(...Object.values(cams).map(n => el('span',n)));
      tile.append(labels);
    }
    const pane = el('div', undefined, 'surface');
    const node = el(useVideo?'video':'img');
    if (useVideo) {
      node.muted = node.playsInline = true;
      node.preload = 'auto';
      node.setAttribute('aria-label', name+' '+(cams[c] || '三目同步'));
      ctx.videos.push(node);
    } else node.alt = name+' '+cams[c];
    ctx.pending.push(mediaPromise(node, useVideo?'loadeddata':'load', ctx.signal));
    node.src = link.href;
    pane.addEventListener('pointermove', event => {
      if (!screen.classList.contains('zoom')) return;
      const r = pane.getBoundingClientRect();
      screen.style.setProperty('--x',100*(event.clientX-r.left)/r.width+'%');
      screen.style.setProperty('--y',100*(event.clientY-r.top)/r.height+'%');
    });
    pane.append(node); tile.append(pane);
    return tile;
  }
  function stop() {
    clearTimeout(timer);
    playing = false;
    $('play').textContent = '播放';
    $('play').setAttribute('aria-pressed','false');
  }
  function report(ctx, err) {
    if (!ctx.signal.aborted) { stop(); fail(err.message); screen.setAttribute('aria-busy','false'); }
  }
  async function sync(ctx) {
    if (!ctx.ready || ctx.busy || ctx.signal.aborted) return;
    clearTimeout(timer);
    ctx.busy = true;
    screen.setAttribute('aria-busy','true');
    try {
      let started;
      do {
        started = performance.now();
        const step = t, target = (step+.35)/10;
        await Promise.all(ctx.videos.map(v => {
          if (!v.seeking && Math.abs(v.currentTime-target)<.001) return;
          const done = mediaPromise(v,'seeked',ctx.signal);
          v.currentTime = target;
          return done;
        }));
        if (ctx.signal.aborted) return;
        ctx.step = step;
      } while (t!==ctx.step);
      ctx.busy = false;
      screen.setAttribute('aria-busy','false');
      screen.dataset.step = String(t);
      if (playing) timer = setTimeout(() => seek((t+1)%121,true), Math.max(0,100-performance.now()+started));
    } catch(err) {report(ctx,err);}
  }
  function seek(n, auto=false) {
    if (!clip()) return;
    if (!auto) stop();
    t = Math.max(0,Math.min(120,n));
    if (png) { png = false; render(); return; }
    updateLabels();
    sync(session);
  }
  async function render() {
    stop();
    controller?.abort();
    controller = new AbortController();
    const ctx = session = {signal:controller.signal, videos:[], pending:[], busy:false, ready:false};
    $('error').hidden = true;
    for (const v of screen.querySelectorAll('video')) { v.removeAttribute('src'); v.load(); }
    navigation();
    const modes = layers();
    if (!clip() || !modes.every(stillReady)) png = false;
    const movie = clip() && !png;
    const wide = movie && triple();
    const columns = wide ? 1 : triple() ? 3 : modes.length;
    screen.classList.toggle('wide',wide);
    screen.classList.toggle('single',columns===1 && !wide);
    screen.classList.toggle('three',columns===3);
    screen.style.setProperty('--cols',columns);
    screen.setAttribute('aria-busy','true');
    screen.replaceChildren(...modes.flatMap(m =>
      (movie?[camera]:visibleCams()).map(c => tile(m,c,movie,ctx))));
    updateLabels();
    try {
      await Promise.all(ctx.pending);
      if (ctx.signal.aborted) return;
      ctx.ready=true;
      if (movie) sync(ctx);
      else screen.setAttribute('aria-busy','false');
    } catch(err) {report(ctx,err);}
  }
  $('time').oninput = e => seek(+e.target.value);
  $('play').onclick = () => {
    if (playing) return stop();
    if (png) { png=false; render(); }
    playing=true;
    $('play').textContent='暂停';
    $('play').setAttribute('aria-pressed','true');
    seek((t+1)%121,true);
  };
  $('back').onclick=()=>seek(t-1);
  $('next').onclick=()=>seek(t+1);
  $('png').onclick=()=>{ png=!png; render(); };
  $('zoom').onclick=()=> {
    const on=screen.classList.toggle('zoom');
    $('zoom').setAttribute('aria-pressed',String(on));
    $('zoom').textContent=on?'恢复大小':'同步放大';
  };
  document.addEventListener('keydown', e => {
    if (!clip() || e.altKey || e.ctrlKey || e.metaKey || e.target.tagName==='INPUT') return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault(); seek(t+(e.key==='ArrowLeft'?-1:1));
    } else if (e.code==='Space' && e.target===document.body) {
      e.preventDefault(); $('play').click();
    }
  });
  document.addEventListener('visibilitychange',()=>{ if(document.hidden) stop(); });

  function overview() {
    for (const [label,value] of [
      ['工程探针',probe?.frames && probe.frames+' 张'],
      ['正式 S1',formal && '768 张'],
      ['正式 ReCam',count && count+' / 6 路']
    ]) {
      const part=el('div');
      part.append(el('small',label),el('strong',value||'待发布',value?'':'pending'));
      $('stages').append(part);
    }
    $('coverage').textContent='ReCam '+(count*121)+' / 726 帧';
    for (const c of windows) {
      const row=el('tr'); row.append(el('th', c+' · '+names[c]));
      for(const cam of ['triple',...cameraKeys]) {
        const s1=cam==='triple';
        const td=el('td');
        if (videos[c]?.[s1?'candidate':'recam']?.[cam]) {
          td.append(option(s1?'121 × 3 ↗':'121 帧 ↗',()=>jump(keyAt(c,c==='E5'?42:48),cam,s1?'candidate':'compare')));
        } else td.textContent='待发布';
        row.append(td);
      }
      $('routes').append(row);
    }
    $('hint').textContent = 'S1 正式'+(formal?'':'计划')+'覆盖 256 个世界状态、768 张图。ReCam 对两条 12 秒轨迹逐摄处理，每路 121 帧。'
      +(formal?' 时间轴下方的区域名标出运动补偿后帧间变化增量的峰值。':'')
      +(complete?.status==='SCENE065_GPU_COMPLETE'?' 队列已完成。':'');
    $('probe').hidden=!probe?.pickup;
    if (!probe?.pickup) return;
    const p=probe.pickup;
    $('finding').textContent='删除 a9 后，a20 的可见面积从 '+format(p.base.visible_pixels)+' 增至 '+
      format(p.delete_a9.visible_pixels)+' 像素，多露出 '+format(probe.a20_uncovered_pixels)+' 像素。';
    const keys=['base','a9_3','both_5','delete_a9'];
    const max=Math.max(...keys.map(k=>p[k].independent_pixels));
    for (const k of keys) {
      const bar=el('div',undefined,'bar'), total=el('i'), part=el('b');
      const {visible_pixels:v,independent_pixels:n}=p[k];
      total.style.width=n/max*100+'%';
      part.style.width=v/n*100+'%';
      total.append(part);
      bar.append(option(names[k],()=>jump(k)),total,el('span',format(v)+' / '+format(n)));
      $('chart').append(bar);
    }
    metric($('tests'),'独立图层',probe.layer_count);
    metric($('tests'),'最大合成误差',probe.closure_max.toExponential(2));
    metric($('tests'),'恢复原位',probe.restored?'一致':'待核验');
    metric($('tests'),'冷重放',probe.cold_replay_equal?'一致':'待核验');
    const sec=smoke?.requirements?.paired_cuda_seconds || complete?.summary?.engineering?.paired_cuda_seconds;
    metric($('tests'),'ReCam 工程采样与重放',sec?sec.toFixed(1)+' 秒':'待核验');
  }
  overview();
  render();
})();
