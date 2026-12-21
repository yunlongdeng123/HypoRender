"""Build gpu.html from compact 692 receipts. Omit --media for the Git copy.

python gpu_review.py RUN --uniad .../paired_gpu.json --out gpu.html
To select the five 3x3 panels on the server, pass --export DEST instead of --out.
For a local review pass --media PATH pointing to those panels and selected.json.
No model, dataset, trace, checkpoint or network access.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


GROUPS = dict(four=[70, 80, 90, 96], clip=list(range(80, 97)),
              handoff=[115, 120, 125, 130], validation=list(range(4, 198, 5)))
REVIEWED = '3def6e339ac322efd266c76c90fa5d39ee73e7a529844cfa0c07e06b31c7bff3'


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def load(path):
    require(path.suffix == '.json' and path.stat().st_size < 1_000_000, path)
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(root, dest):
    """Concatenate original strips with no resize. Check all 9 decoded tiles."""
    from PIL import Image
    original = collect(root, None, [], [])
    dest.mkdir(parents=True, exist_ok=False)
    report = dict(checkpoint=original['checkpoint'], layout='rows FL F FR, columns GT render hide', images=[])
    for stage, ids in [('four', GROUPS['four']), ('handoff', [120])]:
        if stage not in original['groups']:
            continue
        folder = root / (load(root / 'formal.json')['run'] if stage == 'four' else 'clip')
        for n in ids:
            panel = Image.new('RGB', (1440, 960))
            sources = {}
            for j, c in enumerate([1, 0, 2]):
                src = folder / f'{stage}_{n:03d}_{c}.png'
                with Image.open(src) as im:
                    require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (1440, 320), src)
                    panel.paste(im, (0, 320*j))
                sources[src.name] = sha(src)
            file = dest / f'raw{n:03d}.webp'
            panel.save(file, lossless=True, method=2)
            with Image.open(file) as check:
                require(check.convert('RGB').tobytes() == panel.tobytes(), file)
            report['images'].append(dict(raw=n, sha256=sha(file), sources=sources, bytes=file.stat().st_size))
    (dest / 'selected.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('Verified', len(report['images']), 'panels,', sum(f['bytes'] for f in report['images']), 'bytes')


def validate(rows, stage):
    require([(r['raw'], r['camera']) for r in rows] ==
            [(n, c) for n in GROUPS[stage] for c in range(3)], stage)
    for r in rows:
        n, c = r['raw'], r['camera']
        require(r['split'] == ('val' if n % 5 == 4 else 'train'), r)
        require(math.isfinite(r['psnr']) and r['pixels'] >= 0 and r['mae'] >= 0, r)
        if stage != 'validation':
            require(r['comparison'] == f'{stage}_{n:03d}_{c}.png', r)
        require(('restore_max' in r) == (r['pixels'] > 0), r)
        if r['pixels']:
            require(0 <= r['restore_max'] <= 1e-5, r)
            for k in ('person_mae', 'visible', 'delete_change', 'spill'):
                require(0 <= r[k] <= 1.00001, k)


def policy(path):
    d = load(path)
    require(d['source'] == '91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8', path)
    out = []
    for name, result in d['stages'].items():
        mode, stage = name.split('_')
        require(stage in ('pilot', 'short') and mode in ('rgb', 'bgr'), path)
        ids = GROUPS['four'] if stage == 'pilot' else list(range(50, 121, 5))
        require([r['raw'] for r in result['rows']] == ids, path)
        score = path.parent / 'gpu1' / mode / (stage + '.json')
        require(sha(score) == result['score_sha256'], score)
        trials = load(score)['trials']
        require([r['raw'] for r in trials] == ids, score)
        for k in ('pre', 'native', 'float'):
            g = result['groups'][k]
            a = [r['arms'][k] for r in trials]
            require(g['first_fails'] == [n for n,x in zip(ids,a) if x['first_error_m'] > .5], score)
            require(g['mean_fails'] == [n for n,x in zip(ids,a) if x['mean_error_m'] > 1], score)
            require(g['contact'] == [n for n,x in zip(ids,a) if x['contact_s'] is not None], score)
        out.append(dict(mode=mode, stage=stage, trials=trials, sha=sha(score)))
    return out


def collect(root, media, uniad, findings):
    data = dict(groups={}, media={}, uniad=policy(uniad) if uniad else [], findings=findings,
                files={}, photos={})
    if uniad:
        data['files']['paired_gpu.json'] = sha(uniad)

    def read(rel):
        result = load(root / rel)
        data['files'][rel] = sha(root / rel)
        return result

    if (root / 'passed.json').exists():
        gate = read('passed.json')
        require(gate['smoke']['seconds'] >= 600 and gate['cold_updates'] == 12 and
                gate['eval_error'] < .0001 and gate['max_error'] < .002, 'smoke')
        data['gate'] = {k: gate[k] for k in ('smoke', 'cold_updates', 'eval_error', 'max_error')}
    if not (root / 'formal.json').exists():
        require(media is None, 'formal.json missing')
        return data
    formal = read('formal.json')
    name = formal['run']
    require(re.fullmatch(r'formal_\d+', name) and formal['stats']['steps'] == 5000, name)
    finished = read(name + '/finished.json')
    state = read(name + '/final.json')
    require('gate' in data and gate['binding'] == formal['binding'] == state['binding'] == finished['binding'],
            'inconsistent training manifest')
    require(finished['phase'] == state['phase'] == 'formal' and finished['final'] == state['step'] == 5000,
            'stage mismatch')
    data.update(stats=formal['stats'], checkpoint=state['sha'], binding=state['binding'])
    for key, sub in [('four', name), ('clip', 'clip'), ('handoff', 'clip'), ('validation', 'validation')]:
        rel = f'{sub}/{key}.json'
        if key != 'four' and not (root / rel).exists():
            continue
        rows = read(rel)
        validate(rows, key)
        data['groups'][key] = rows
    if media:
        from PIL import Image
        selected = load(media / 'selected.json')
        require(selected['checkpoint'] == data['checkpoint'], 'media version')
        ids = GROUPS['four'] + ([120] if 'handoff' in data['groups'] else [])
        require([r['raw'] for r in selected['images']] == ids, 'media samples')
        for r in selected['images']:
            n = r['raw']
            file = media / f'raw{n:03d}.webp'
            require(file.stat().st_size == r['bytes'] and sha(file) == r['sha256'], file)
            with Image.open(file) as im:
                require(im.format == 'WEBP' and im.mode == 'RGB' and im.size == (1440, 960), file)
                im.load()
            data['photos'][file.name] = r['sha256']
            data['media'][n] = file.resolve().as_uri()
    if data['checkpoint'] == REVIEWED and not findings:
        data['findings'] = [
            '四个时刻中，行人从正前视右侧移向画面中央。隐藏后斑马线露出，原位未见完整人形。raw070 左前近车和右前建筑上部仍有明显模糊色块。']
        if 'clip' in data['groups']:
            data['findings'].append('raw080–096 可辨迈步过程，raw085、095 双脚轮廓粘连。连续段的目标采样点只出现在正前视。')
        if 'handoff' in data['groups']:
            data['findings'].append('raw120 行人横跨左前右缘和正前左缘，两路隐藏后均露出路面。raw125 正前视仅剩 8 个目标采样点，见下方跨摄指标。')
    return data


def build(args):
    data = collect(args.root, args.media, args.uniad, args.finding)
    if args.contact:
        require(args.media and data['checkpoint'] == REVIEWED and 'clip' in data['groups'], args.contact)
        require(sha(args.contact) == '330c65e8ee517e8e4c6b0753e785a1494d7d38cfd43780dce98050ab2b82a373', args.contact)
        data['contact'] = args.contact.resolve().as_uri()
        data['photos'][args.contact.name] = sha(args.contact)
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(HTML.replace('DATA_HERE', blob).encode('utf-8'))
    print(out.name, len(data['photos']), list(data['groups']), sha(out))


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waymo 692 · 过街行人重建与编辑</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#091019;color:#e7f1fa;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;--teal:#6ce7ca;--blue:#86bdff;--muted:#a3b7cb;--line:#28394c;--card:#101c29;font-variant-numeric:tabular-nums}
main{width:min(1460px,94%);margin:26px auto 52px}h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3vw,34px)}h2{font-size:20px}h3{font-size:16px}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
small,p,footer{color:var(--muted);font-size:14px}header,.row,nav,.flow{display:flex;flex-wrap:wrap;align-items:center;gap:10px}header,.row{justify-content:space-between}header{border-bottom:1px solid var(--line);padding-bottom:17px}
.tag{font:600 14px Consolas,monospace;letter-spacing:1.5px;color:var(--teal)}section{margin-top:24px}nav{gap:7px}.cards,.grid,.three{display:grid;gap:12px}.cards{grid-template-columns:repeat(4,minmax(0,1fr));margin-top:18px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.box,details{border:1px solid var(--line);border-radius:11px;background:var(--card);overflow:hidden}.pad,summary{padding:12px 16px}summary{cursor:pointer;font-weight:600}.cards b{font-size:26px;display:block}.green{color:var(--teal)}.blue{color:var(--blue)}.orange{color:#ffb570}.label{margin:8px 0 10px}
button{font:inherit;color:#d7e4f5;background:#142335;border:1px solid #354861;border-radius:7px;padding:6px 12px;cursor:pointer}button.on,button:hover{border-color:var(--teal);background:#153332;color:var(--teal)}:focus-visible{outline:2px solid white}#modes button{font-size:14px}
#compare{margin-top:10px}#compare article .row{padding:8px 12px}.photo{display:block;aspect-ratio:3/2;background:#091019;overflow:hidden;position:relative;width:100%;padding:0;border:0;border-radius:0;cursor:zoom-in;isolation:isolate}
.photo img{display:block;position:absolute;top:0;width:300%;height:100%;max-width:none}.photo img+img{mix-blend-mode:difference}.diff{filter:brightness(3)}.photo:hover{outline:1px solid var(--teal);outline-offset:-1px}.bar{margin-top:12px}
dialog{width:min(1480px,97vw);margin:auto;background:var(--card);color:inherit;border-radius:12px;border:1px solid var(--line);padding:12px;max-height:94vh}dialog::backdrop{background:#03070de8}dialog img{display:block;width:100%}.titles{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;color:var(--teal);padding:12px 0 6px}
.scroll{overflow:auto}table{font-size:14px;text-align:right;white-space:nowrap;border-collapse:collapse;width:100%}td,th{padding:10px 14px;border-top:1px solid var(--line)}th{font-weight:500;color:var(--muted);background:#122031}td:first-child,th:first-child{text-align:left}
.note{margin-top:12px;border-left:3px solid var(--teal);padding:10px 14px;background:#112634}.note p{color:#d3ebe6}.flow{gap:8px;margin:12px 0}.flow div{flex:1;border:1px solid var(--line);text-align:center;padding:12px 4px;border-radius:8px;background:#132131}.flow b{color:var(--teal)}
details{margin-top:12px}code{font-size:13px;overflow-wrap:anywhere;color:var(--blue)}footer{margin-top:24px;border-top:1px solid var(--line);padding-top:14px}.time{height:72px;display:flex;align-items:end;gap:4px;margin:12px 0 6px}.time button{flex:1;min-width:0;position:relative;padding:0;background:transparent;border:0}
.time button i{height:100%;width:100%;background:#49b7a4;display:block;border-radius:3px 3px 0 0}.time button.test i{background:var(--blue)}.time button.on i,.time button:hover i{outline:2px solid white}
[hidden]{display:none!important}
@media(max-width:940px){.cards{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.three{gap:6px}#compare article .row{padding:6px 7px;gap:4px}small,p,footer,.tag,nav{font-size:13px}button{padding:6px 8px}.pad{padding:11px 12px}.cards b{font-size:22px}.cards{gap:8px}.flow{flex-direction:column;gap:2px}.flow div{width:100%;padding:6px}.flow b{transform:rotate(90deg);line-height:1.2}}
@media(max-width:680px){main{margin-top:17px}.three{grid-template-columns:1fr}.scroll table{font-size:13px}td,th{padding:8px 11px}.time{gap:2px}.grid{gap:10px}dialog .scroll>div{min-width:1000px}.row h2{font-size:18px}.cards small{font-size:12px}.cards b{font-size:21px}.titles{position:sticky;top:0}section{margin-top:20px}}
.photo img{height:300%}.crop{aspect-ratio:9/2;overflow:hidden}#source{overflow-wrap:anywhere}
select{font:inherit;background:#142335;color:#d7e4f5;border:1px solid #354861;padding:7px;border-radius:7px}
@media(max-width:680px){.cards article{min-width:0}.time button{padding:0}.photo{padding:0}#timesummary{font-size:12px}}
</style></head>
<body>
<main>
<header><div><div class="tag">WAYMO　/　TRAIN 692　　 GPU</div><h1>过街行人 · 三目重建与独立编辑</h1>
<p>从正前到左前，跟踪同一名行人的可见范围与删除效果。</p></div>
<nav><a href="index.html">CPU 初始化 ↗</a>　<a href="../ego692_e2e_20261220/index.html">四模型规划 ↗</a>　<a href="../../../_remote/scene692_rebuild/README.md">方法与复现 ↗</a></nav></header>
<div class="cards" id="cards"></div>
<section id="viewer" hidden>
<div class="row"><h2>三目同帧对照</h2><nav id="modes" aria-label="切换比较方式"></nav></div>
<div class="row bar"><nav id="frames" aria-label="选择三目时刻"></nav><small id="info"></small></div>
<div id="compare"></div><p class="label" id="caption"></p>
</section>
<div id="findings" class="note" hidden></div>
<section id="measurements" hidden>
<div class="row"><h2>同一权重 · 分阶段核验</h2><small>左前 / 正前 / 右前　每视图 480 × 320</small></div>
<p class="label">PSNR 按有效视图等权。行人指标取人体框内的激光投影点，只统计有采样点的视图。</p>
<div class="box scroll" id="stages"></div>
<p class="label">颜色误差为重建与实拍的 RGB 绝对差，删除变化为重建与隐藏后的 RGB 绝对差。取值按 0–1 计。恢复差为重新启用行人后与原重建的最大通道差。</p>
<div class="grid">
<article class="box" id="handoff" hidden><h3 class="pad">跨摄交接 · 同帧行人可见贡献</h3><div class="scroll" id="cross"></div><p class="pad">每格显示目标采样点数与点上平均贡献。横线表示该相机未采到目标点。</p><p id="edge" class="pad"></p></article>
<article class="box" id="validation" hidden><h3 class="pad">独立留出 · 逐路画质</h3><div id="val" class="scroll"></div><p class="pad">每五帧留出一帧。留出时刻不参与训练，人物姿态由训练时刻推算。</p></article>
</div>
<article id="short" class="box pad bar" hidden><div class="row"><h3>连续 17 帧 · 正前视行人颜色误差</h3><small><span class="green">■ 训练时刻</span>　<span class="blue">■ 留出时刻</span></small></div>
<div class="time" id="timeline"></div><div class="row"><small>080</small><span id="timesummary" aria-live="polite"></span><small>096</small></div>
<p class="bar"><a id="contact" target="_blank" hidden>查看连续 17 帧行人局部 · 实拍 / 重建 / 隐藏 ↗</a></p></article>
<details><summary>逐帧查看三路指标</summary><div class="row pad"><nav id="groups"></nav><select id="camera" aria-label="选择相机"><option value="1">左前</option><option value="0" selected>正前</option><option value="2">右前</option></select></div><div id="details" class="scroll"></div></details>
</section>
<section><div class="row"><h2>从传感器到可编辑场景</h2><small>198 个时刻 · 159 训练 / 39 留出</small></div>
<div class="flow"><div>三目实拍 + 激光</div><b>→</b><div>曝光校正与实例划分</div><b>→</b><div>背景与运动实例<br>24 关节可变形人体</div><b>→</b><div>三维高斯联合训练</div><b>→</b><div>三目渲染<br>隐藏与恢复核验</div></div>
<div id="train" class="box pad"></div>
</section>
<section id="planning"><div class="row"><h2>UniAD · 占用栅格坐标对照</h2><nav><a href="../../../_remote/ego692_e2e_20261220/uniad_check/GPU.md">方法与结果 ↗</a>　<a href="../../../_remote/ego692_e2e_20261220/uniad_check/paired_gpu.json">配对记录 ↗</a></nav></div>
<p class="label">独立实拍输入 → 同一组网络预测 → 原生整数与浮点栅格中心 → 相同车辆约束。首点跟踪误差超过 0.50 米计一次超限。</p>
<div id="policy"></div><p class="label" id="policySummary"></p></section>
<details><summary>运行与校验摘要</summary><div id="source" class="pad"></div></details>
<footer><b>免责声明</b>　画质指标对应原机位。两路出现同一目标和隐藏后可恢复，仍需结合图像判断跨视角外观、人体形体与背景残影。UniAD 使用原实拍三前视、三路后视补黑，保持原生分支驱动历史。占用标签只覆盖车辆，开环结果无法单独证明因行人而停车。</footer>
</main>
<dialog id="zoom"><div class="row"><b id="zoomtitle"></b><button id="close" type="button">关闭 ×</button></div>
<div class="scroll"><div><div class="titles"><b>实拍</b><b>原生重建</b><b>隐藏行人</b></div><div class="crop"><img id="full" alt="实拍、重建与隐藏行人三联画面"></div></div></div></dialog>
<script>
const D=DATA_HERE;
const el=id=>document.getElementById(id), fmt=(x,n=3)=>x==null?'—':x.toFixed(n);
const avg=(rows,key)=>rows.length?rows.reduce((s,r)=>s+r[key],0)/rows.length:null;
const raw=n=>'raw'+String(n).padStart(3,'0'), cams=['正前','左前','右前'], order=[1,0,2];
const names={four:'独立四帧',clip:'连续短段',handoff:'跨摄交接',validation:'独立留出'}, G=D.groups;
const text=(id,msg)=>el(id).textContent=msg;
const add=(id,tag,value)=>{const node=document.createElement(tag);node.textContent=value;el(id).append(node);return node};
const pos=rows=>rows.filter(r=>r.pixels>0), pct=v=>v==null?'—':fmt(v*100,1)+'%', err=v=>v===0?'0':v.toExponential(2);
function button(parent,label,fn) {
  const b=add(parent,'button',label);b.onclick=fn;return b
}
function select(id,idx) {
  Array.from(el(id).children).forEach((b,i)=>{b.classList.toggle('on',i===idx);b.setAttribute('aria-pressed',i===idx)})
}
function table(head,rows){
  const tr=(r,t)=>'<tr>'+r.map(v=>'<'+t+'>'+v+'</'+t+'>').join('')+'</tr>';
  return '<table><thead>'+tr(head,'th')+'</thead><tbody>'+rows.map(r=>tr(r,'td')).join('')+'</tbody></table>'
}
const card=(name,value,label,cls='')=>'<article class="box pad">'+name+'<b class="'+cls+'">'+value+'</b><small>'+label+'</small></article>';
const S=D.stats,V=G.validation,T=G.four&&pos(G.four),A=V?pos(V):T,H=G.handoff;
el('cards').innerHTML=card('正式训练',S?S.steps.toLocaleString('en-US')+' 步':'待核验',S?'行人更新 '+S.person_updates+' 次':'目标 5,000 步',S?'green':'orange')+
  card('三目独立留出',V?'39 × 3':'待评估',V?'有效区 '+fmt(avg(V,'psnr'),2)+' dB':'每路 39 帧',V?'blue':'')+
  card('行人颜色误差',A?fmt(avg(A,'person_mae')):'—',A?(V?'留出':'独立四帧')+' · '+A.length+' 个含采样点视图':'按目标采样点核验')+
  card('恢复最大差',A?.length?err(Math.max(...A.map(r=>r.restore_max))):'—',A?(V?'留出':'独立四帧')+' · 删除后重新启用':'等待删除与恢复','green');
if(D.findings.length){el('findings').hidden=false;D.findings.forEach(f=>add('findings','p',f))}
const gate=D.gate;
if(gate){
  add('train','h3','工程短跑 · '+fmt(gate.smoke.seconds,1)+' 秒 CUDA 更新');
  add('train','p',gate.smoke.steps+' 次工程更新，另从第 200 步冷恢复 '+gate.cold_updates+' 步。损失最大差 '+err(gate.max_error)+'，重新加载后四帧评价最大归一化差 '+err(gate.eval_error)+'。')
}else add('train','p','工程短跑与冷恢复待核验。');
if(S)add('train','p','正式训练从零初始化。CUDA 更新 '+fmt(S.seconds,1)+' 秒，PyTorch 峰值分配 '+fmt(S.peak_mib/1024,2)+' GiB。');
const keys=Object.keys(G);
if(keys.length){
  el('measurements').hidden=false;
  el('stages').innerHTML=table(['阶段','时刻 × 相机','PSNR / dB','含目标采样点','行人颜色误差','平均可见贡献','删除变化','恢复最大差'],
    keys.map(k=>{
      const rows=G[k],p=pos(rows);
      return [names[k],rows.length/3+' × 3',fmt(avg(rows,'psnr'),2),p.length,fmt(avg(p,'person_mae')),pct(avg(p,'visible')),fmt(avg(p,'delete_change')),p.length?err(Math.max(...p.map(r=>r.restore_max))):'—']
    }));
  let key=keys.at(-1);
  function detail(){
    select('groups',keys.indexOf(key));const cam=+el('camera').value;
    el('details').innerHTML=table(['时刻','划分','PSNR / dB','采样点','行人颜色误差','可见贡献','删除变化','恢复最大差'],
      G[key].filter(r=>r.camera===cam).map(r=>[raw(r.raw),r.split==='val'?'留出':'训练',fmt(r.psnr,2),r.pixels,fmt(r.person_mae),pct(r.visible),fmt(r.delete_change),r.pixels?err(r.restore_max):'—']))
  }
  keys.forEach(k=>button('groups',names[k],()=>{key=k;detail()}));
  el('camera').onchange=detail;detail()
}
if(H){
  el('handoff').hidden=false;
  el('cross').innerHTML=table(['时刻',...order.map(c=>cams[c])],H.filter(r=>!r.camera).map(r=>[raw(r.raw),...order.map(c=>{
    const a=H.find(x=>x.camera===c&&x.raw===r.raw);return a.pixels?a.pixels+' · '+pct(a.visible):'—'
  })]));
  const a=H.find(r=>r.raw===125&&r.camera===0),b=H.filter(r=>r.raw===120&&r.camera!==2);
  if(a.pixels) text('edge','raw120 左前与正前分别为 '+pct(b[1].visible)+'、'+pct(b[0].visible)+'。raw125 正前视仅 '+a.pixels+' 个采样点，平均贡献降至 '+pct(a.visible)+'，保护区外贡献占 '+pct(a.spill)+'。保护区由采样点向外扩 4 像素。')
}
if(V){
  el('validation').hidden=false;
  el('val').innerHTML=table(['相机','PSNR / dB','采样视图','行人颜色误差'],[...order,-1].map(c=>{
    const a=V.filter(r=>c<0||r.camera===c),p=pos(a);
    return [c<0?'三目合计':cams[c],fmt(avg(a,'psnr'),2),p.length+' / '+a.length,fmt(avg(p,'person_mae'))]
  }))
}
if(G.clip){
  el('short').hidden=false;
  if(D.contact){el('contact').href=D.contact;el('contact').hidden=false}
  const series=G.clip.filter(r=>!r.camera),max=Math.max(.00001,...series.map(r=>r.person_mae||0));
  series.forEach((r,i)=>{
    const label=raw(r.raw)+' · '+fmt(r.person_mae)+' · '+r.pixels+' 点';
    const b=button('timeline','',()=>{select('timeline',i);text('timesummary',label)});
    b.classList.toggle('test',r.split==='val');b.title=label;b.setAttribute('aria-label',label);
    b.style.height=Math.max(2,100*(r.person_mae||0)/max)+'%';b.innerHTML='<i></i>';
    if(i===0)b.click()
  })
}
const ids=Object.keys(D.media).map(Number);
if(ids.length){
  const labels=['实拍','重建','隐藏行人','删除差异 ×3'];
  const modes=[[1,0],[2,1],[3,1]];
  let current=ids.includes(120)?ids.indexOf(120):ids.indexOf(90),mode=0;
  el('viewer').hidden=false;
  const image=(j,k)=>'<img alt="'+cams[order[j]]+' · '+labels[k]+'" src="'+D.media[ids[current]]+'" style="left:'+(-k*100)+'%;top:'+(-j*100)+'%">';
  function enlarge(j){
    text('zoomtitle',raw(ids[current])+' · '+cams[order[j]]);
    el('full').src=D.media[ids[current]];el('full').style.marginTop=(-j*320/1440*100)+'%';
    el('zoom').showModal()
  }
  function paint(){
    select('frames',current);select('modes',mode);
    const n=ids[current],rows=(n===120?H:G.four).filter(r=>r.raw===n);
    text('info',raw(n)+' · 训练时刻 · 点击画面放大');
    el('compare').innerHTML=modes[mode].map(k=>'<div class="three bar">'+order.map((c,j)=>{
      const r=rows[c],metric=k===0?'实拍校正':k===1?fmt(r.psnr,2)+' dB':r.pixels?'变化 '+fmt(r.delete_change):'无目标采样点';
      return '<article class="box"><div class="row"><b class="'+(k===0?'blue':'green')+'">'+labels[k]+' · '+cams[c]+'</b><small>'+metric+'</small></div>'+
      '<button class="photo '+(k===3?'diff':'')+'" data-row="'+j+'" aria-label="放大'+cams[c]+'">'+(k===3?image(j,1)+image(j,2):image(j,k))+'</button></article>'
    }).join('')+'</div>').join('');
    document.querySelectorAll('.photo').forEach(b=>b.onclick=()=>enlarge(+b.dataset.row));
    text('caption','行人采样点　'+order.map(c=>cams[c]+' '+rows[c].pixels).join('　')+(mode===2?'　仅放大重建与隐藏后的显示差异。':''))
  }
  ids.forEach((n,i)=>button('frames',raw(n)+(n===120?' · 跨摄':''),()=>{current=i;paint()}));
  ['重建 / 实拍','隐藏 / 重建','差异 / 重建'].forEach((s,i)=>button('modes',s,()=>{mode=i;paint()}));
  el('close').onclick=()=>el('zoom').close();paint()
}
if(D.uniad.length){
  const rows=[];
  D.uniad.forEach(d=>{
    const title=d.mode.toUpperCase()+' · '+(d.stage==='pilot'?'四起点':'连续 15 次');
    ['pre','native','float'].forEach((k,i)=>{
      const a=d.trials.map(r=>r.arms[k]),n=a.length;
      rows.push([title,['优化前','原生整数','浮点中心'][i],a.filter(x=>x.first_error_m>.5).length+' / '+n,fmt(avg(a,'first_error_m')),
        a.filter(x=>x.mean_error_m>1).length+' / '+n,fmt(Math.min(...a.map(x=>x.min_gap_m))),a.filter(x=>x.contact_s!=null).length+' / '+n])
    })
  });
  el('policy').className='box scroll';
  el('policy').innerHTML=table(['输入和历史','分支','首点超限','平均首点误差 / m','六点均差超 1 m','最小间距 / m','与目标框相交'],rows);
  const d=D.uniad.find(x=>x.mode==='rgb'&&x.stage==='short');
  if(d){
    const n=k=>d.trials.filter(r=>r.arms[k].first_error_m>.5).length;
    text('policySummary','连续 15 次 RGB 规划中，浮点栅格把首点超限从 '+n('native')+' 次减至 '+n('float')+' 次，六点平均误差超过 1 米的次数为 '+d.trials.filter(r=>r.arms.float.mean_error_m>1).length+' 次。保留原生基线。')
  }
}else add('policy','p','实拍 GPU 对照待核验。');
if(D.binding)add('source','p','训练配置与数据　'+D.binding);
if(D.checkpoint)add('source','p','最终检查点　'+D.checkpoint);
Object.entries(D.files).forEach(([name,value])=>add('source','p',name+'　'+value));
D.uniad.forEach(d=>add('source','p','UniAD '+d.mode+' '+d.stage+'　'+d.sha));
Object.entries(D.photos).forEach(([name,value])=>add('source','p',name+'　'+value));
</script>
</body></html>
"""


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--media', type=Path)
    p.add_argument('--contact', type=Path)
    p.add_argument('--uniad', type=Path)
    p.add_argument('--finding', action='append', default=[])
    p.add_argument('--out', type=Path, default=Path(__file__).with_name('gpu.html'))
    p.add_argument('--export', type=Path)
    args = p.parse_args()
    if args.export:
        select(args.root, args.export)
    else:
        build(args)
