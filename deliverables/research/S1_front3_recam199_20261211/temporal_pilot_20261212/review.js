'use strict';

const pilot = window.pilot;
const canvasTest = window.canonical;
const scaleControl = window.matched;
const byId = id => document.getElementById(id);
const pad = raw => String(raw).padStart(3,'0');
const num = value => value.toFixed(2);
const mean = values => values.reduce((a,b) => a+b,0) / values.length;
const media = '../media/temporal_pilot_20261212/';
const rawSlide = byId('raw');
const registered = new Map();
const soft = new Map(pilot.soft.outputs.filter(r => !r.rejected).map(r => [r.raw,r]));
const canonical = new Map(canvasTest.outputs.filter(r => !r.rejected).map(r => [r.raw,r]));
const matched = new Map(scaleControl.outputs.filter(r => !r.rejected).map(r => [r.raw,r]));
const display = byId('comparison');
const plans = [
  {stage:'hard',segments:pilot.hard.segments},
  {stage:'extended',segments:pilot.extension.segments}
];
for (const {stage,segments} of plans) {
  for (const seg of segments) {
    if (seg.selected === null) continue;
    for (const raw of seg.raws) registered.set(raw, {stage,seg});
  }
}

function cellRow(table, values, selected = false) {
  const tr = document.createElement('tr');
  if (selected) tr.classList.add('focus');
  for (const value of values) {
    const cell = document.createElement('td');
    cell.textContent = String(value);
    tr.appendChild(cell);
  }
  byId(table).appendChild(tr);
}

const basePairs = pilot.hard.before;
const nearbyPairs = pilot.hard.after;
const extraPairs = pilot.extension.after;
for (const [name, n, pairs] of [
  ['逐帧固定参考',0,basePairs],
  ['双侧参考',pilot.hard.outputs.length,nearbyPairs],
  ['双侧＋近静止长程参考',registered.size,extraPairs]
]) {
  const values = pairs.map(p => p.aligned).sort((x,y) => x-y);
  const peak = pairs.reduce((a,b) => a.aligned > b.aligned ? a : b);
  cellRow('broad',[name,n,num(mean(values)),num(values[Math.ceil(.95*values.length)-1]),
    num(peak.aligned),pad(peak.raw-1)+' → '+pad(peak.raw)],n===registered.size);
}
byId('exception').textContent = '剩余峰值在 raw071 → 072。raw057–071 车辆快速变大，近邻中缺少可靠的双侧参考，长程检索也没有通过尺度检查。';

const runs = [
  {pairs:basePairs},
  {pairs:nearbyPairs},
  {pairs:pilot.soft.after,done:soft},
  {pairs:scaleControl.pairs,done:matched},
  {pairs:canvasTest.pairs,done:canonical}
];
for (const raw of [97,101,102,103,112,113]) {
  const cells = runs.map(({pairs,done}) => {
    const row = pairs.find(p => p.raw === raw);
    if (!row || (done && (!done.has(raw) || !done.has(raw-1)))) return '—';
    return num(row.fixed);
  });
  cellRow('paired',[pad(raw-1)+' → '+pad(raw),...cells],raw===102);
}

for (const length of ['1','6']) {
  const trials = pilot.holdout[length];
  const metrics = (method,key) => mean(trials.flatMap(t => t.scores[method].map(row => row[key])));
  cellRow('holdout',[
    length==='1' ? trials.length+' 个单帧' : trials.length+' 段 × 6 帧',
    num(metrics('nearest','rgba_mae')),num(metrics('medoid','rgba_mae')),
    metrics('nearest','alpha_iou').toFixed(3),metrics('medoid','alpha_iou').toFixed(3)
  ]);
}

const flagged = values => values.filter(r => r.residual_risk).length;
const allSoft = [...soft.values()];
const softBefore = allSoft.filter(r => pilot.screen[r.raw].risk).length;
const softAfter = flagged(allSoft);
const softAdded = allSoft.filter(r => !pilot.screen[r.raw].risk && r.residual_risk).map(r => pad(r.raw));
const softCleared = allSoft.filter(r => pilot.screen[r.raw].risk && !r.residual_risk).map(r => pad(r.raw));
byId('soft-finding').textContent = '对 '+allSoft.length+' 帧实际重跑。触发风险规则的帧从 '+softBefore+' 帧变成 '+softAfter+
  ' 帧。'+(softAdded.length ? '新触发的帧为 '+softAdded.join('、')+'。' : '')+
  (softCleared.length ? '解除标记的帧为 '+softCleared.join('、')+'。' : '')+
  '在 raw096–103 中，车尾亮带持续存在，单看帧间差会高估效果。';
const tested = [...canonical.values()];
const countBad = flagged(tested);
const skipped = canvasTest.outputs.filter(o => o.rejected);
const recovered = tested.filter(r => !r.residual_risk && pilot.screen[r.raw].risk).map(r => pad(r.raw)).sort();
byId('canvas-finding').textContent = '统一画布把本帧尾灯中点和间距对齐到 raw056 的局部画布。等倍率对照按当帧透明图的非透明包围框居中。两组都只取当帧车辆像素和固定身份图，生成后逆变换，保留当帧上半部。每组 7 次真实推理。统一画布组 '+tested.length+' 帧通过配准，'+countBad+' 帧仍触发风险规则。等倍率组 '+matched.size+' 帧通过配准，'+flagged([...matched.values()])+' 帧仍触发风险规则。'+
  (recovered.length ? '解除标记的帧为 '+recovered.join('、')+'。' : '')+
  (skipped.length ? '统一画布组配准未通过的帧为 '+skipped.map(o=>pad(o.raw)).join('、')+'。' : '');
const groups=window.tireIou.groups;
const shared=groups.canonical.pairs.filter(r=>groups.matched.pairs.some(p=>p.raw===r.raw)).map(p=>p.raw);
const compareRaws=[100,101,102,103];
const hardFlags=new Map(pilot.hard.outputs.map(r=>[r.raw,r.residual_risk]));
for (const [label,key,series,check] of [
  ['逐帧固定参考','baseline',basePairs,i=>pilot.screen[i].risk],
  ['双侧硬约束','hard',nearbyPairs,i=>hardFlags.get(i)??pilot.screen[i].risk],
  ['25% 低频提示','soft_evaluation',pilot.soft.after,i=>soft.get(i)?.residual_risk],
  ['等倍率居中','matched',scaleControl.pairs,i=>matched.get(i)?.residual_risk],
  ['统一车体画布','canonical',canvasTest.pairs,i=>canonical.get(i)?.residual_risk]
]) {
  const common=groups[key].pairs.filter(p=>shared.includes(p.raw));
  const complete=compareRaws.filter(i=>typeof check(i)==='boolean');
  const rgb=common.map(p=>series.find(r=>r.raw===p.raw).aligned);
  cellRow('shape',[label,rgb.length?num(mean(rgb)):'—',
    common.length?mean(common.map(p=>p.iou)).toFixed(3):'—',
    complete.filter(check).length+' / '+complete.length]);
}
byId('canvas-pairs').textContent='车体坐标下共 '+shared.length+' 个相邻帧对。取下半区 alpha 大于 0.5 的像素，比较相邻帧的轮廓交并比。持续遮住轮间空隙也会使 IoU 偏高，需结合亮带与轮间风险一起读。';
const seconds = mean(pilot.soft.gpu.calls.map(c => c.seconds))*pilot.soft.gpu.calls.length;
const canvasSeconds = canvasTest.outputs.reduce((s,r) => s+r.seconds,0);
const matchedSeconds = scaleControl.outputs.reduce((s,r)=>s+r.seconds,0);
byId('receipt').textContent='固定参考身份图 SHA-256 前缀 '+pilot.sampling.fixed_appearance_sha256.slice(0,12)+
  '。35K 权重前缀 '+pilot.checkpoint.slice(0,12)+'。低频提示 '+pilot.soft.gpu.calls.length+' 次，共 '+num(seconds)+
  ' 秒，画布对齐 '+canvasTest.outputs.length+' 次，共 '+num(canvasSeconds)+' 秒，等倍率居中 '+scaleControl.outputs.length+' 次，共 '+num(matchedSeconds)+' 秒。所有重新合成的帧先复算基线，逐像素一致。两版车辆与原生 a20 的覆盖并集外变化像素数均为 0。';

const timeline = byId('timeline');
for (let i=57; i<=198; i++) {
  const span=document.createElement('span');
  const stage = registered.get(i)?.stage;
  span.className = stage==='hard' ? 'local' : stage==='extended' ? 'extra' : pilot.screen[i].risk ? 'skip' : 'plain';
  span.title='raw'+pad(i);
  timeline.appendChild(span);
}

async function figure(src, label, sub, kind, full = false) {
  const holder = document.createElement('figure');
  holder.className = kind;
  const caption = document.createElement('figcaption');
  const meta = document.createElement('small');
  meta.textContent = sub;
  caption.append(label,meta);
  const crop = document.createElement('div');
  crop.className = 'crop';
  const img = new Image();
  img.alt = label+' '+sub;
  img.src = src;
  if (full) img.className = 'full';
  await img.decode();
  crop.append(img);
  holder.append(caption,crop);
  return holder;
}

function original(raw,label) {
  return figure('../media/qwen/delete_qwen/raw'+pad(raw)+'.png',label,'raw'+pad(raw),'',true);
}

let canvasRequest = 0;
let canvasTimer=null;
const replayCanvas=byId('replay-canvas');
function stopCanvas() {
  clearInterval(canvasTimer);
  canvasTimer=null;
  replayCanvas.textContent='循环 100–103';
}
const consecutive=[100,101,102,103];
replayCanvas.hidden=!consecutive.every(i=>canonical.has(i)&&matched.has(i));
replayCanvas.addEventListener('click',()=>{
  if (canvasTimer!==null) return stopCanvas();
  pause();
  let index=0;
  drawStrip(consecutive[index]);
  replayCanvas.textContent='暂停';
  canvasTimer=setInterval(()=>{
    index=(index+1)%consecutive.length;
    drawStrip(consecutive[index]);
  },400);
});
async function drawStrip(i) {
  const ticket = ++canvasRequest;
  const result = canonical.get(i);
  if (!result) return;
  const samples = [original(i,'固定参考')];
  if (matched.has(i)) {
    const control=matched.get(i);
    samples.push(figure(media+control.preview.name,'等倍率居中',control.residual_risk?'触发风险':'通过筛选','blue'));
  }
  samples.push(figure(media+result.preview.name,'统一画布',result.residual_risk?'触发风险':'通过筛选','good'));
  const images = await Promise.all(samples);
  if (ticket!==canvasRequest) return;
  byId('canvas-examples').replaceChildren(...images);
  byId('canvas-presets').querySelectorAll('button').forEach(b=>b.classList.toggle('active',Number(b.dataset.frame)===i));
}
for (const i of [...canonical.keys()].sort((a,b)=>a-b)) {
  const button=document.createElement('button');
  button.dataset.frame=i;
  button.textContent='raw'+pad(i);
  button.addEventListener('click',()=>{
    stopCanvas();
    drawStrip(i);
  });
  byId('canvas-presets').appendChild(button);
}
drawStrip(canonical.has(101)?101:canonical.keys().next().value);

let timer=null;
let current=101;
let requestId=0;
let activeRange=[96,103];
function segmentFor(raw) {
  if (raw>=96 && raw<=103) return [96,103];
  if (raw>=111 && raw<=113) return [111,113];
  return [Math.max(57,raw-4),Math.min(198,raw+5)];
}

async function show(raw) {
  const token=++requestId;
  rawSlide.value=raw;
  const base=pilot.screen[raw];
  const planned=registered.get(raw);
  const images=[original(raw,'固定参考')];
  if (planned) {
    const name = planned.stage==='hard' ? '双侧硬约束' : '长程硬约束';
    images.push(figure(media+planned.stage+'_'+pad(raw)+'.png',name,'参考 '+pad(planned.seg.selected),'good'));
  } else {
    images.push(figure('../media/qwen/delete_qwen/raw'+pad(raw)+'.png','硬约束','沿用原图','good',true));
  }
  if (soft.has(raw)) {
    const detail=soft.get(raw);
    images.push(figure(media+'soft_evaluation_'+pad(raw)+'.png','低频软提示',detail.residual_risk?'触发风险':'通过筛选','warn'));
  } else {
    images.push(figure('../media/qwen/delete_native/raw'+pad(raw)+'.png','35K 原生移除 a9','raw'+pad(raw),'',true));
  }
  let figures;
  try {
    figures=await Promise.all(images);
  } catch (error) {
    if (token===requestId) {
      pause();
      byId('selection').textContent='图像读取失败，请检查媒体目录。';
    }
    throw error;
  }
  if (token!==requestId) return;
  display.replaceChildren(...figures);
  current=raw;
  byId('frame').textContent='raw'+pad(raw);
  document.querySelectorAll('#presets button').forEach(b=>b.classList.toggle('active',Number(b.dataset.frame)===raw));
  timeline.querySelector('.chosen')?.classList.remove('chosen');
  timeline.children[raw-57].classList.add('chosen');
  byId('selection').textContent=planned ?
    '异常段 '+pad(planned.seg.raws[0])+'–'+pad(planned.seg.raws.at(-1))+'　·　'+
    (planned.seg.two_sided===false ? '单侧长程' : '双侧')+'参考　·　'+planned.seg.valid.length+' 张候选' :
    base.risk ? '缺少匹配，硬约束沿用原图' : '原图通过筛选';
  byId('appearance').textContent='原图亮带 '+(100*base.bright).toFixed(1)+'%　·　轮间不透明度 '+num(base.gap);
}

function pause() {
  clearInterval(timer);
  timer=null;
  byId('play').textContent='播放';
}
function select(raw) {
  pause();
  const bounded=Math.max(57,Math.min(198,raw));
  activeRange=segmentFor(bounded);
  show(bounded);
}
function play() {
  if (timer!==null) return pause();
  stopCanvas();
  byId('play').textContent='暂停';
  timer=setInterval(()=>show(current>=activeRange[1] ? activeRange[0] : current+1),250);
}
timeline.addEventListener('click',e=>{
  const rect=timeline.getBoundingClientRect();
  select(57+Math.floor((e.clientX-rect.left)*142 / rect.width));
});
byId('play').addEventListener('click',play);
byId('back').addEventListener('click',()=>select(Number(rawSlide.value)-1));
byId('forward').addEventListener('click',()=>select(Number(rawSlide.value)+1));
byId('presets').addEventListener('click',e=>{
  if (e.target.dataset.frame) select(Number(e.target.dataset.frame));
});
rawSlide.addEventListener('input',()=>select(Number(rawSlide.value)));
document.addEventListener('keydown',e=>{
  if (e.key===' ' && (timer!==null || canvasTimer!==null)) {
    e.preventDefault();
    pause();
    stopCanvas();
  } else if (e.target!==rawSlide && ['ArrowLeft','ArrowRight'].includes(e.key)) {
    e.preventDefault();
    select(Number(rawSlide.value)+(e.key==='ArrowRight'?1:-1));
  }
});
show(current);
