"""Build an offline planning page from the two CPU receipts."""
import json
from pathlib import Path

d=Path(__file__).resolve().parent
p=json.loads((d/'design.json').read_text())
q=json.loads((d/'window_check.json').read_text())
view={k:p[k] for k in ('arms','incremental_to_target','projected_first_overflow_only')}
view['window']=q['counter_examples']
for arm,item in p['arms'].items():
    assert view['window'][arm]['instant_fill'][0][2]==item['completed_960_before_600']+(item['first_960']<=600)
html="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene-065 · 车辆增密实验设计</title>
<style>
:root{color-scheme:dark;--bg:#0d1219;--box:#141d28;--ink:#edf4fa;--grey:#a9bac9;--edge:#2b3949;--mint:#61dec8;--blue:#87aafa;--warn:#f7c178}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1150px;margin:auto;padding:36px 25px 60px}nav,.row,.flow,.legend,.group{display:flex;align-items:center;gap:10px;flex-wrap:wrap}nav,.row{justify-content:space-between}nav{border-bottom:1px solid var(--edge);padding-bottom:14px;font-size:13px}a{color:var(--mint);text-underline-offset:5px}nav b,.tag{letter-spacing:.12em;font-size:12px;color:var(--mint)}h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,4vw,38px);margin:25px 0 6px;line-height:1.35}h2{font-size:21px}h3{font-size:16px;margin-bottom:10px}p,small,footer,.legend{color:var(--grey)}small{font-size:13px}section{margin-top:30px}.flow{margin-top:24px}.flow>div{flex:1;text-align:center;border:1px solid var(--edge);background:var(--box);padding:10px 6px;border-radius:8px}.flow span,.flow b{display:block}.flow span{color:var(--grey);font-size:13px}.flow i{font-style:normal;color:var(--mint);font-size:20px}.frame{border:1px solid var(--edge);background:var(--box);padding:18px;border-radius:12px;margin-top:13px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}.matrix{display:grid;grid-template-columns:.84fr 1fr 1fr;gap:7px;align-items:center;text-align:center;font-size:13px;color:var(--grey);margin:6px 0 12px}.matrix strong{border:1px solid #42546e;padding:12px;background:#1b283b;color:var(--blue);font-size:17px;border-radius:6px}.matrix strong:nth-child(3n){color:var(--mint);background:#153031;border-color:#2b5552}.formula{font-family:Consolas,monospace;font-size:14px;color:var(--ink)}.accent{color:var(--mint)}.risk{color:var(--warn)}.sub{margin-top:11px;font-size:14px}.legend{font-size:13px}.legend i{display:inline-block;height:10px;width:10px;border-radius:2px}.lo{background:var(--blue)}.hi{background:var(--mint)}
.window{display:grid;grid-template-columns:120px 1fr 116px;align-items:center;column-gap:15px;row-gap:11px;font:15px/1.5 Consolas,monospace;margin:16px 0 8px}.bar{height:14px;display:flex;border-radius:3px;overflow:hidden}.window span{text-align:right}.note{border-left:3px solid var(--warn);padding-left:14px;margin-top:17px;font-size:14px}.note b{color:var(--warn)}
button{font:inherit;cursor:pointer;padding:6px 16px;border:1px solid var(--edge);border-radius:7px;background:var(--box);color:var(--grey)}button[aria-pressed=true]{background:var(--mint);color:var(--bg);border-color:var(--mint);font-weight:700}button:focus-visible,a:focus-visible{outline:2px solid white;outline-offset:3px}.stats{display:grid;grid-template-columns:1.25fr 1fr 1fr 1fr;gap:13px;margin:0 0 18px}.stats b{display:block;font-size:23px}.stats span{font-size:13px;color:var(--grey)}table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}th,td{border-top:1px solid var(--edge);padding:9px 4px}th{color:var(--grey);font-weight:500}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:bold}td:last-child{color:var(--mint)}ol{padding-left:1.5em;margin:10px 0}li{margin:6px 0}footer{margin-top:26px;padding-top:16px;border-top:1px solid var(--edge);font-size:13px}
@media(max-width:800px){.cols{grid-template-columns:1fr;gap:0}.stats{grid-template-columns:1fr 1fr}.flow{gap:5px}.flow span{font-size:11px}.flow b{font-size:13px}.flow i{font-size:13px}main{padding:22px 15px 35px}}
@media(max-width:580px){.flow{flex-direction:column;gap:3px}.flow>div{width:100%;display:flex;align-items:center;justify-content:center;gap:12px;padding:7px}.flow i{transform:rotate(90deg);line-height:1}.frame{padding:13px}.window{grid-template-columns:79px 1fr 77px;column-gap:6px;font-size:12px}.group{gap:6px}button{padding:5px 12px}.matrix{font-size:12px}.matrix strong{font-size:15px;padding:10px 4px}.stats b{font-size:19px}table{font-size:12px}th,td{padding:8px 2px}.large{display:none}h2{font-size:19px}.formula{font-size:13px}.legend{font-size:12px}body{font-size:14px}}
</style></head><body><main>
<nav><b>HYPORENDER　/　SCENE-065</b><div class="group"><a href="../s1_vehicle_knn_20261229/index.html">上一轮实测</a>　<a href="protocol.md">实验协议</a>　<a href="design.json">配置</a></div></nav>
<h1>高分辨率何时参与车辆增密？</h1>
<p>下一轮设计 · 两个矩阵共用 B0、B2，另用 B7 检查短预热。原版 Z 固定参照，低学习率 B0 为工作基线。</p>
<div class="flow"><div><b>三目图像与激光</b><span>标定、车辆轨迹</span></div><i>→</i><div><b>共享三维状态</b><span>原始 / 逐车初始尺度</span></div><i>→</i><div><b>物理相机渲染</b><span>RGB 可变，几何固定 480</span></div><i>→</i><div><b>增密与剪枝</b><span>全量 / 分阶段</span></div><i>→</i><div><b>20K 和 25K</b><span>画质、共视、可编辑性</span></div></div>
<section><h2>01　单独检验两种交互</h2><div class="cols">
<div class="frame"><h3>升分辨率时机 × 动态容量</h3><div class="matrix"><div>960 首步</div><div>全量</div><div>分阶段</div><div>10,001</div><strong>B0</strong><strong>B2</strong><div>500</div><strong>B5</strong><strong>B6</strong><div>1</div><div>—</div><strong>B7</strong></div><p class="formula">(B6 − B2) − (B5 − B0)</p><p class="sub">B7 − B6 检验分阶段预算下从第一步开始用 960 的收益。</p></div>
<div class="frame"><h3>初始尺度 × 动态容量</h3><div class="matrix"><div>第 10,001 步升 960</div><div>全量</div><div>分阶段</div><div>原始尺度</div><strong>B0</strong><strong>B2</strong><div>逐车三近邻</div><strong>B1</strong><strong>B1＋B2</strong></div><p class="formula">[(B1＋B2) − B2] − (B1 − B0)</p><p class="sub">每项按收益方向计算交互，再单独检验组合能否同时超过基线和两个单项。</p></div></div>
<p class="sub">动态总上限 997,952。分阶段在第 1、5,001、10,001、12,501 步累计开放新增名额的 50%、75%、87.5%、100%。</p></section>
<section><div class="row"><h2>02　第 600 步首次增密</h2><div class="legend"><i class="lo"></i>480 × 320 <i class="hi"></i>960 × 640</div></div>
<div class="frame"><b>RGB 梯度可记录次数</b><div id="windows" class="window"></div>
<p class="sub">第 500 步升分辨率会保留前 499 步的累计记录。第 600 步在裁减前先记录本步梯度。逐车实际统计还取决于可见性和置信度。</p>
<div class="note"><b>首段名额可能提前用完</b><p id="pressure"></p></div></div></section>
<section><div class="row"><h2>03　累计增量预算</h2><div class="group" id="controls" aria-label="累计训练目标"></div></div>
<div class="frame" aria-live="polite"><div class="stats"><div><span>正式 CUDA 小时</span><b class="accent" id="hours"></b></div><div><span>较慢情景 / 小时</span><b id="slow"></b></div><div><span>本轮新增步数</span><b id="updates"></b></div><div><span>其中 960 步数</span><b id="high"></b></div></div>
<table><thead><tr><th>分组</th><th class="large">960 首步</th><th>新增步数</th><th class="large">新增 960</th><th>正式小时</th></tr></thead><tbody id="budget"></tbody></table><p id="goal" class="sub"></p></div>
<p class="sub">B0、B1 已有 10K 完整状态。其余五组按从头训练估算。基于 RTX 4090 已完成各段的 CUDA 计时。</p></section>
<section><h2>04　验证顺序</h2><ol><li>先跑 B2 和 B1＋B2，检查第 600 步起的逐车存活和第 5,100 步名额重开。</li><li>验证前 2,000 步双网格路径，再跑 B5、B6、B7。保持第 2,001 步的原有训练阶段切换。</li><li>20K 和 25K 分别复核 15 车画质、48 组配准、6,359 束双目深度，追踪 a3 的背景混入、删车路面和 a17、a18 的可编辑性。</li></ol></section>
<footer><b>免责声明</b>　当前为设计与 CPU 计数核查，新增组尚无训练结果。预算不含工程短跑、重放、评价、读写、独立 B3 和后续组合，实际计费以实例记录为准。</footer>
</main><script>
const D=__DATA__,by=id=>document.getElementById(id),n=x=>x.toLocaleString('en-US'),hours=c=>c.fast.toFixed(2)+'–'+c.typical_slow.toFixed(2)
for (const [arm,label] of [['B0','10,001 步'],['B5','500 步'],['B7','第 1 步']]){
const [,lo,hi]=D.window[arm].always_open_first_two[0]
by('windows').insertAdjacentHTML('beforeend','<div>'+label+'</div><div class="bar"><i class="lo" style="width:'+lo/6+'%"></i><i class="hi" style="width:'+hi/6+'%"></i></div><span>'+lo+' / '+hi+'</span>')}
by('pressure').textContent='按历史记录推至首次分叉，'+Object.entries(D.projected_first_overflow_only).map(([k,r])=>k+' 第 '+r.step+' 步超出 '+n(r.excess)+' 个').join('，')+'。优先核对全局裁减后 a18 是否仍能独立成像。'
function draw(k){const t=D.incremental_to_target[k]
by('hours').textContent=hours(t.cuda_h);by('slow').textContent=t.cuda_h.sensitivity.toFixed(2)
for(const f of ['updates','high']) by(f).textContent=n(t[f])
for (const b of by('controls').children) b.setAttribute('aria-pressed',String(b.dataset.key===k))
by('budget').innerHTML=Object.entries(D.arms).map(([key,a])=>{const v=a.checkpoints[k];return '<tr><td>'+key+'</td><td class="large">'+n(a.first_960)+'</td><td>'+n(v.updates)+'</td><td class="large">'+n(v.high)+'</td><td>'+(v.updates?hours(v.cuda_h):'已完成')+'</td></tr>'}).join('')
by('goal').textContent=({5000:'5K　检查初始化、首次增密、裁减与漂移。',10000:'10K　检查名额重开和初步收敛，晚升组尚未切换 960。',20000:'20K　完成增密后的首次正式对照。',25000:'25K　与 20K 同步判断方向，单列交互和单项净收益。'})[k]}
for(const k of Object.keys(D.incremental_to_target)){const b=document.createElement('button');b.textContent=k/1000+'K';b.dataset.key=k;b.onclick=()=>draw(k);by('controls').append(b)}draw('25000')
</script></body></html>
"""
(d/'index.html').write_text(html.replace('__DATA__',json.dumps(view,separators=(',',':'))), encoding='utf-8')
