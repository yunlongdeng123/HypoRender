"""Compact comparison of the original 5K and completed 692 milestones.

On the instance (CPU only) run
    python -B compare_review.py --collect . --results continuation/results.json --export continuation/review
For the portable report use
    python -B compare_review.py --results compare_results.json --out compare.html
For local panels add --media DIR --base-media DIR5.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

RUN = 'runs/1797853824313258072'
ORIGINAL = '3def6e339ac322efd266c76c90fa5d39ee73e7a529844cfa0c07e06b31c7bff3'
TIMES = {'four': [70, 80, 90, 96], 'handoff': [115, 120, 125, 130],
         'clip': list(range(80, 97)), 'validation': list(range(4, 198, 5))}
SELECT = TIMES['four'] + [120]
ORDER = (1, 0, 2)


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    require(file.suffix == '.json' and file.stat().st_size < 2_000_000, file)
    return json.loads(file.read_bytes())


def encode(data):
    return json.dumps(data, separators=(',', ':'), allow_nan=False)


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def check(rows, stage):
    require([(r['raw'], r['camera']) for r in rows] ==
            [(n, c) for n in TIMES[stage] for c in range(3)], stage)
    for r in rows:
        require(r['split'] == ('val' if r['raw'] % 5 == 4 else 'train'), r)
        require(math.isfinite(r['psnr']) and r['pixels'] >= 0 and r['mae'] >= 0, r)
        require(('restore_max' in r) == bool(r['pixels']), r)
        if r['pixels']:
            require(0 <= r['restore_max'] <= 1e-5, r)
            for key in ('visible', 'person_mae', 'spill', 'delete_change'):
                require(0 <= r[key] <= 1.0001, (key,r))
        if stage != 'validation':
            require(r['comparison'] == f"{stage}_{r['raw']:03d}_{r['camera']}.png", r)
    return digest([[r[k] for k in ('raw', 'camera', 'split', 'pixels', 'supported')] for r in rows])


def aggregate(rows):
    pos = [r for r in rows if r['pixels'] > 0]
    total = sum(r['pixels'] for r in pos)
    d = dict(views=len(rows), observed=len(pos), points=total,
             psnr=mean(r['psnr'] for r in rows), mae=mean(r['mae'] for r in rows))
    for key in ('visible', 'person_mae', 'spill', 'delete_change'):
        d[key] = mean(r[key] for r in pos) if pos else None
    d['restore_max'] = max((r['restore_max'] for r in pos), default=None)
    d['visible_weighted'] = sum(r['visible']*r['pixels'] for r in pos)/total if total else None
    d['person_weighted'] = sum(r['person_mae']*r['pixels'] for r in pos)/total if total else None
    return d


def paired(current, reference):
    scores = {}
    for key, sign in [('psnr', 1), ('person_mae', -1), ('visible', 1), ('spill', -1)]:
        delta = [a[key]-b[key] for a, b in zip(current, reference) if key in a]
        worst = min(((sign*(a[key]-b[key]), a['raw'], a['camera']) for a,b in zip(current,reference)
                     if key in a), default=None)
        scores[key] = dict(n=len(delta), improved=sum(sign*x > 1e-7 for x in delta),
                           delta=mean(delta) if delta else None, worst=worst)
    return scores


def compact(row):
    return {k:row[k] for k in ('raw','camera','pixels','psnr','supported','visible',
                                'person_mae','spill','delete_change','restore_max') if k in row}


def panel(paths, n, step, export):
    from PIL import Image
    prefix = 'handoff' if n == 120 else 'four'
    packed = Image.new('RGB', (960, 960))
    source = {}
    refs = []
    for j,c in enumerate(ORDER):
        path = paths[prefix] / f'{prefix}_{n:03d}_{c}.png'
        with Image.open(path) as im:
            require(im.mode=='RGB' and im.size==(1440,320) and im.format=='PNG', path)
            source[path.name] = sha(path)
            refs.append(hashlib.sha256(im.crop((0,0,480,320)).tobytes()).hexdigest())
            packed.paste(im.crop((480,0,1440,320)), (0,j*320))
    record = dict(reference=digest(refs), sources=source, pair=hashlib.sha256(packed.tobytes()).hexdigest())
    if export and step > 5000:
        export.mkdir(parents=True,exist_ok=True)
        file = export / f'{step}_{n:03d}.webp'
        if not file.exists():
            packed.save(file, lossless=True, method=2)
        with Image.open(file) as check:
            require(check.mode=='RGB' and check.size==packed.size and check.tobytes()==packed.tobytes(),file)
        record.update(file=file.name, sha=sha(file), bytes=file.stat().st_size)
    return record


def collect(base, export):
    baseline = base / RUN
    cont = base / 'continuation'
    formal = read(baseline/'formal.json')
    require(formal['stats']['steps'] == 5000, 'baseline')
    binding = formal['binding']
    runner = sha(base/'continue35.py')
    probe = read(cont/'probe'/'passed.json')
    require((probe['source'],probe['runner'],probe['binding'])==(ORIGINAL,runner,binding),'probe')
    result = dict(binding=binding, runner=runner, steps=[], calibration={},
                  baseline_probe={k:probe[k] for k in ('eval_mae_max_delta','loss_max_delta')},
                  boundary_columns=['raw','camera','mask_pixels','mean_visible','spill','target_mass',
                                    'mass_off_guard','side_8px_mass'])
    for key in ('sensors.json','rolling.json','init_all.json','motion.json'):
        result['calibration'][key] = sha(base/key)
    reference = {}
    shapes = {}
    for step in [5000, 10000, 20000, 35000]:
        if step == 5000:
            folder = baseline/formal['run']
            paths = dict(four=folder, clip=baseline/'clip', handoff=baseline/'clip',
                         validation=baseline/'validation', boundary=cont/'baseline')
            stats = formal['stats']
            files = {}
        else:
            folder = cont/str(step)
            if not (folder/'ready.json').exists():
                break
            ready = read(folder/'ready.json')
            prev = result['steps'][-1]
            require(ready['runner'] == runner and ready['binding'] == binding, 'binding')
            require((ready['step'],ready['from_step'],ready['from_sha']) ==
                    (step,prev['step'],prev['sha']), 'lineage')
            files = ready['files']
            for filename in [k+'.json' for k in [*TIMES, 'final','training','boundary']]:
                require(files[filename]==sha(folder/filename), filename)
            paths = {k:folder for k in [*TIMES, 'boundary']}
            stats = read(folder/'training.json')
            require((stats['initial'],stats['final'])==(prev['step'],step), 'stage')
        meta = read(folder/'final.json')
        require(meta['step']==step and meta['binding']==binding and meta['phase']=='formal', 'final')
        require(meta['sha'] == (ORIGINAL if step == 5000 else ready['sha']), 'weights')
        rec = dict(step=step, sha=meta['sha'], metrics={}, cameras={}, samples={}, scores={}, images={},
                   cuda_s=stats.get('cuda_seconds',stats.get('seconds')), peak_mib=stats['peak_mib'],
                   source={k:sha(p/(k+'.json')) for k,p in paths.items()})
        if step>5000:
            rec.update(parent=ready['from_sha'], ready=sha(folder/'ready.json'))
        for key in TIMES:
            rows = read(paths[key]/(key+'.json'))
            sig = check(rows, key)
            require(shapes.setdefault(key,sig)==sig, 'different masks '+key)
            ref = reference.setdefault(key,rows)
            rec['metrics'][key] = aggregate(rows)
            rec['scores'][key] = paired(rows,ref)
            if key=='validation':
                rec['cameras'] = [aggregate([r for r in rows if r['camera']==c]) for c in range(3)]
                rec['validation'] = [compact(r) for r in rows]
            else:
                rec['samples'][key] = [compact(r) for r in rows if r['pixels'] or key!='clip']
        boundary = read(paths['boundary']/'boundary.json')
        require([(r['raw'],r['camera']) for r in boundary] ==
                [(n,c) for n in (115,120,123,124,125,126,127,129,130) for c in range(3)],'boundary')
        mask = digest([[r[k] for k in ('raw','camera','split','mask_pixels','guard_pixels')] for r in boundary])
        require(shapes.setdefault('boundary',mask)==mask,'boundary masks')
        for row in boundary:
            require(abs(row['mass_off_guard']/max(.01,row['target_mass'])-row['spill'])<1e-6,'spill')
        rec['boundary'] = [[r['raw'],r['camera'],r['mask_pixels'],r['mean_visible'],r['spill'],
                            r['target_mass'],r['mass_off_guard'],r['side_8px_mass']] for r in boundary]
        for n in SELECT:
            image = panel(paths,n,step,export)
            if step>5000:
                require(all(files[k]==v for k,v in image['sources'].items()),'comparison PNG')
                require(result['steps'][0]['images'][str(n)]['reference']==image['reference'],'reference RGB')
            rec['images'][str(n)] = image
        result['steps'].append(rec)
    result['masks'] = shapes
    return result


def with_media(data, stage_dir, baseline_dir):
    from PIL import Image
    selected = read(baseline_dir/'selected.json')
    require(selected['checkpoint']==ORIGINAL,'baseline images')
    for row in data['steps']:
        step = row['step']
        for key,item in row['images'].items():
            if step==5000:
                path = baseline_dir/f'raw{int(key):03d}.webp'
                meta, = [x for x in selected['images'] if x['raw']==int(key)]
                require(item['sources']==meta['sources'] and sha(path)==meta['sha256'],path)
            else:
                path = stage_dir/item['file']
                require(sha(path)==item['sha'],path)
            with Image.open(path) as im:
                require(im.format=='WEBP' and im.mode=='RGB' and im.height==960,path)
                require(im.width==(1440 if step==5000 else 960),path)
                rgb=im.crop((im.width-960,0,im.width,960))
                require(item['pair']==hashlib.sha256(rgb.tobytes()).hexdigest(),path)
            item['url']=path.resolve().as_uri()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--collect',type=Path)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--export',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--media',type=Path)
    ap.add_argument('--base-media',type=Path)
    opts=ap.parse_args()
    if opts.collect:
        data=collect(opts.collect,opts.export)
        encoded=(encode(data)+'\n').encode()
        opts.results.parent.mkdir(parents=True,exist_ok=True)
        opts.results.write_bytes(encoded)
        print([s['step'] for s in data['steps']],len(encoded),sha(opts.results))
    if opts.out:
        data=read(opts.results)
        if opts.media:
            with_media(data,opts.media,opts.base_media)
        opts.out.parent.mkdir(parents=True,exist_ok=True)
        for stage in data['steps']:
            for key in ('validation','samples','source'):
                stage.pop(key)
            for item in stage['images'].values():
                for key in list(item):
                    if key!='url':
                        del item[key]
        doc=HTML.replace('DATA_HERE',encode(data).replace('<',r'\u003c'))
        opts.out.write_bytes(doc.encode())
        print(opts.out.name,sha(opts.out))


HTML=r"""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waymo 692 · 过街行人重建对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#091019;color:#e7f1fa;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;--a:#6ce7ca;--b:#86bdff;--line:#28394c;--body:#a3b7cb;--card:#101c29;font-variant-numeric:tabular-nums}
main{width:min(1460px,94%);margin:24px auto 48px}h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3vw,34px)}h2{font-size:20px}h3{font-size:16px}a{color:var(--b);text-decoration:none}a:hover{text-decoration:underline}p,small,footer{font-size:14px;color:var(--body)}
header,.row,nav,.flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.row,header{justify-content:space-between}header{border-bottom:1px solid var(--line);padding-bottom:16px}.tag{font:600 14px Consolas,monospace;letter-spacing:1.6px;color:var(--a)}section{margin-top:20px}nav{gap:6px}
.cards,.three,.two{display:grid;gap:12px;margin-top:12px}.cards{grid-template-columns:repeat(4,minmax(0,1fr))}.three{grid-template-columns:repeat(3,minmax(0,1fr))}.two{grid-template-columns:repeat(2,minmax(0,1fr))}
.box,details{border:1px solid var(--line);border-radius:11px;background:var(--card);overflow:hidden}.pad,summary{padding:12px 16px}summary{cursor:pointer;font-weight:600}.cards b{font-size:26px;display:block}.green{color:var(--a)}.blue{color:var(--b)}.orange{color:#ffb570}.label{margin:7px 0}.space,details{margin-top:12px}
button{font:inherit;color:#d7e4f5;background:#142335;border:1px solid #354861;border-radius:7px;padding:6px 12px;cursor:pointer}button.on,button:hover{border-color:var(--a);background:#153332;color:var(--a)}:focus-visible{outline:2px solid white}
.three .row{padding:7px 11px}.photo{display:block;aspect-ratio:3/2;position:relative;overflow:hidden;cursor:zoom-in;width:100%;border:0;padding:0;border-radius:0;background:#091019}
.photo img{display:block;position:absolute;height:300%;max-width:none}.photo:hover{outline:1px solid var(--a);outline-offset:-1px}dialog{width:min(1320px,96vw);margin:auto;background:var(--card);color:inherit;border-radius:12px;border:1px solid var(--line);padding:12px;max-height:94vh}dialog::backdrop{background:#03070de8}dialog .photo{cursor:default}
.scroll{overflow:auto}table{border-collapse:collapse;text-align:right;width:100%;font-size:14px;white-space:nowrap}td,th{padding:9px 13px;border-top:1px solid var(--line)}th{font-weight:500;color:var(--body);background:#122031}td:first-child,th:first-child{text-align:left}tr.selected{background:#123437;color:#ccfbf1}
.note{margin-top:12px;border-left:3px solid var(--a);padding:10px 14px;background:#112634}.flow{gap:8px;margin:10px 0}.flow div{flex:1;border:1px solid var(--line);text-align:center;padding:12px 4px;border-radius:8px;background:#132131}.flow b{color:var(--a)}
footer{margin-top:24px;border-top:1px solid var(--line);padding-top:14px}#sources{overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:940px){.cards{grid-template-columns:repeat(2,1fr)}.three{gap:6px}.three .row{padding:6px 7px;gap:4px}small,p,footer,.tag,nav{font-size:13px}button{padding:6px 8px}.pad{padding:11px 12px}.cards b{font-size:22px}.cards{gap:8px}.flow{flex-direction:column;gap:2px}.flow div{width:100%;padding:6px}.flow b{transform:rotate(90deg);line-height:1.2}}
@media(max-width:680px){main{margin-top:17px}.three,.two{grid-template-columns:1fr}.scroll table{font-size:13px}td,th{padding:8px 11px}.cards article{min-width:0}.row h2{font-size:18px}.cards small{font-size:12px}.cards b{font-size:21px}section{margin-top:16px}}
</style></head><body><main>
<header><div><div class="tag">WAYMO　/　TRAIN 692　　 CHECKPOINTS</div><h1>过街行人 · 三目续训对照</h1><p>同一段轨迹与三目标定，固定 5K 权重作基准。</p></div><nav><a href="gpu.html">5K 评审 ↗</a>　<a href="index.html">初始化 ↗</a>　<a href="compare_results.json">逐帧记录 ↗</a></nav></header>
<section><div class="row"><nav id="steps"></nav><small>独立留出 · 39 个时刻 × 3 路 · 相对 5K</small></div>
<div class="cards" id="cards"></div></section>
<section id="gallery" hidden>
<div class="row"><nav id="frames"></nav><nav id="mode"></nav></div>
<div id="photos"></div><p class="label" id="legend"></p></section>
<section><h2>独立留出 · 相同视图逐一比较</h2>
<p class="label">PSNR 取 117 个有效视图的均值。行人指标先在每张图的目标激光采样点上计算，再对有采样点的视图等权平均。</p>
<div class="box scroll" id="summary"></div><p class="label">颜色误差为 0–1 范围的 RGB 平均绝对差。保护区由采样点向外扩 4 像素，外溢为保护区外贡献占行人总贡献的比例。</p>
<div id="effects" class="note"></div><p class="label" id="review"></p>
<div class="two">
<article class="box"><h3 class="pad">按相机比较 · 独立留出</h3><div id="cameras" class="scroll"></div></article>
<article class="box"><h3 class="pad">同帧行人 · 隐藏与恢复</h3><div id="edits" class="scroll"></div><p class="pad">删除变化为目标采样点上，原生重建与隐藏行人后的 RGB 绝对差均值。</p></article>
</div>
</section>
<section><div class="row"><h2>行人跨摄交接</h2><nav id="edges"></nav></div>
<p class="label">同一行人从正前视左缘移入左前视右缘。两侧各取 8 像素，统计其中的行人贡献占比。外溢量是保护区外的贡献之和，单位为等效不透明像素。无采样点时只报绝对量。</p>
<div id="edge" class="box scroll"></div><p id="caution" class="note"></p>
</section>
<section><h2>从检查点到同帧核验</h2>
<div class="flow"><div>5K 完整状态<br>网络与优化器</div><b>→</b><div>按原日程续训<br>10K · 20K · 35K</div><b>→</b><div>同一标定与姿态<br>三目联合渲染</div><b>→</b><div>留出图像与激光点<br>一一配对</div><b>→</b><div>画质 · 行人边缘<br>删除与恢复</div></div>
<details><summary>训练与核验记录</summary><div class="pad" id="sources"></div></details></section>
<footer><b>免责声明</b>　画质指标来自原机位。行人采样点位于三维框内，覆盖度随可见范围变化。外溢也可能来自未采到激光点的真实人体区域。删除后恢复差只检验开关可逆性。所选画面为训练时刻，跨视角外观和遮挡后的背景仍需结合画面复核。</footer>
</main>
<dialog id="zoom"><div class="row"><b id="zoomtitle"></b><button id="close">关闭 ×</button></div><div class="two" id="big"></div></dialog>
<script>
const D=DATA_HERE;

const el=id=>document.getElementById(id), F=(x,n=3)=>x==null?'—':x.toFixed(n),raw=n=>'raw'+String(n).padStart(3,'0');
const pct=x=>x==null?'—':F(x*100,1)+'%',version=s=>s.step/1000+'K',V=D.steps,B=V[0],ids=[70,80,90,96,120],cam=['正前','左前','右前'],order=[1,0,2];
const images=!!B.images['70'].url;
let stage=V.length-1,frame=4,mode=0,edge=0;
function buttons(id,labels,on){
 labels.forEach((label,i)=>{const b=document.createElement('button');b.textContent=label;b.onclick=()=>{on(i);update()};el(id).append(b)})
}
function active(id,n){Array.from(el(id).children).forEach((b,i)=>{b.classList.toggle('on',n===i);b.setAttribute('aria-pressed',n===i)})}
function table(head,rows,sel=-1){
 const row=(r,k,mark)=>'<tr class="'+(mark?'selected':'')+'">'+r.map(x=>'<'+k+'>'+x+'</'+k+'>').join('')+'</tr>';
 return '<table><thead>'+row(head,'th')+'</thead><tbody>'+rows.map((r,i)=>row(r,'td',sel===i)).join('')+'</tbody></table>'
}
function card(label,value,diff,units,digits,sign){
 const color=diff*sign>1e-7?'green':diff*sign< -1e-7?'orange':'';
 return '<article class="box pad">'+label+'<b>'+value+'</b><small class="'+color+'">'+(diff>0?'+':'')+F(diff,digits)+' '+units+'</small></article>'
}
function renderPhotos(s){
 const n=ids[frame],target=version(s),cut=k=>k.step===5000?1:0;
 const rows=mode===0&&stage!==0?[[s,0,target+' 重建'],[B,0,'5K 重建']]:mode===2?
 [[s,1,target+' 隐藏行人'],[s,0,target+' 重建']]:[[s,0,target+' 重建'],[B,-1,'实拍']];
 const tile=([v,k,label],j)=>{
   const asset=v.images[n],w=cut(v)+2,x=cut(v)+k;
   return '<article class="box"><div class="row"><b class="'+(v===s&&k>=0?'green':'blue')+'">'+label+'</b><small>'+cam[order[j]]+'视</small></div>'+
    '<button class="photo" aria-label="放大'+label+' · '+cam[order[j]]+'" data-j="'+j+'"><img alt="'+label+'" src="'+asset.url+'" style="width:'+w*100+'%;left:'+(-x*100)+'%;top:'+(-j*100)+'%"></button></article>'
 };
 el('mode').children[0].hidden=stage===0;active('mode',mode===0&&stage===0?1:mode);
 el('photos').innerHTML=rows.map(r=>'<div class="three">'+order.map((_,j)=>tile(r,j)).join('')+'</div>').join('');
 el('legend').textContent=raw(n)+' · 训练时刻 · 480 × 320 · 点击画面放大';
 el('photos').querySelectorAll('button').forEach(b=>b.onclick=()=>{
   const j=+b.dataset.j;el('zoomtitle').textContent=raw(n)+' · '+cam[order[j]]+'视';
   el('big').innerHTML=rows.map(r=>tile(r,j)).join('');el('zoom').showModal()
 })
}
function edgeRows(s){
 const selected=s.boundary.filter(r=>r[1]===edge),ref=B.boundary.filter(r=>r[1]===edge);
 const rate=x=>x[2]&&x[5]>.01?pct(x[4]):'—',mass=x=>x[2]&&x[5]>.01?pct(x[7]/x[5]):'—';
 el('edge').innerHTML=table(['时刻','有效采样点','5K 点上贡献','当前点上贡献','5K 外溢','当前外溢','5K 外溢量','当前外溢量','边缘占比'],
 selected.map((r,i)=>[raw(r[0])+(r[0]%5===4?' · 留出':''),r[2],pct(ref[i][3]),pct(r[3]),rate(ref[i]),rate(r),F(ref[i][6],2),F(r[6],2),mass(r)]),4);
 const f=s.boundary.find(x=>x[0]===125&&!x[1]),a=s.boundary.find(x=>x[0]===125&&x[1]===1);
 el('caution').textContent=version(s)+' · raw125 正前视只剩 '+f[2]+' 个采样点，行人贡献中有 '+mass(f)+' 落在图像边缘。左前视同时有 '+a[2]+' 个点，平均贡献 '+pct(a[3])+'。'
}
function update(){
 const s=V[stage],r=s.metrics.validation,b=B.metrics.validation,p=s.scores.validation;
 active('steps',stage);active('frames',frame);active('edges',edge);
 el('cards').innerHTML=card('有效区 PSNR ↑',F(r.psnr,2)+' dB',r.psnr-b.psnr,'dB',3,1)+
  card('行人颜色误差 ↓',F(r.person_mae,4),r.person_mae-b.person_mae,'',4,-1)+
  card('点上可见贡献 ↑',pct(r.visible),(r.visible-b.visible)*100,'个百分点',2,1)+
  card('保护区外溢 ↓',F(100*r.spill,2)+'%',(r.spill-b.spill)*100,'个百分点',2,-1);
 if(images)renderPhotos(s);
 el('summary').innerHTML=table(['权重','PSNR / dB','全图 MAE','行人 MAE','点上贡献','外溢','恢复最大差'],V.map(v=>{
   const d=v.metrics.validation;return [version(v),F(d.psnr,3),F(d.mae,4),F(d.person_mae,4),pct(d.visible),F(100*d.spill,2)+'%',d.restore_max]
 }),stage);
 el('effects').textContent=(stage?version(s)+' 相对 5K，'+p.psnr.improved+' / '+p.psnr.n+' 个视图的 PSNR 上升，'+p.person_mae.improved+' / '+p.person_mae.n+' 个含目标的视图行人误差下降。':'5K 为配对参考。')+
  '若按 '+r.points.toLocaleString('en-US')+' 个采样点加权，当前行人误差为 '+F(r.person_weighted,4)+'，可见贡献为 '+pct(r.visible_weighted)+'。';
 el('review').textContent=({
   5000:'raw070 左前近车与右前高处出现大块模糊。raw120 行人在正前视左缘和左前视右缘同时出现。',
   10000:'raw070 左前近车偏紫，右前高处仍模糊。raw090、096 行人的双脚轮廓发虚，隐藏后能看到斑马线。',
   20000:'raw070 左前近车车顶的彩色拖影仍在。raw090 正前行人腿部细节仍模糊。raw120 隐藏后，左前和正前同时露出路面。',
   35000:'对照 5K，raw080 左前银色 SUV 的轮辋和车窗更清晰。raw070 左前近车仍有彩色拖影，右前建筑上部和正前天际线仍有大块模糊。raw090、096 行人双脚和手提袋边缘发虚。raw120 在两路隐藏后，斑马线连续可见。'
 })[s.step]||'';
 el('cameras').innerHTML=table(['相机','5K / dB','当前 / dB','含目标视图','行人 MAE'],order.map(c=>{
   const d=s.cameras[c];return [cam[c],F(B.cameras[c].psnr,2),F(d.psnr,2),d.observed+' / '+d.views,F(d.person_mae,4)]
 }));
 el('edits').innerHTML=table(['阶段','目标视图','删除变化','恢复最大差'],['four','clip','handoff','validation'].map((label,i)=>{
   const d=s.metrics[label];return [['离散四帧','连续 17 帧','跨摄交接','独立留出'][i],d.observed+' / '+d.views,F(d.delete_change,4),d.restore_max]
 }));
 edgeRows(s);
}
buttons('steps',V.map(version),i=>stage=i);buttons('frames',ids.map(n=>raw(n)+(n===120?' · 跨摄':'')),i=>frame=i);
buttons('mode',['与 5K 比较','与实拍比较','隐藏 / 保留'],i=>mode=i);buttons('edges',['正前视','左前视'],i=>edge=i);
el('gallery').hidden=!images;
el('close').onclick=()=>el('zoom').close();
el('sources').innerHTML='<p>数据与模型绑定　'+D.binding+'</p>'+V.map(v=>'<p>'+version(v)+'　阶段 CUDA 更新 '+F(v.cuda_s,1)+' 秒　检查点 '+v.sha+'</p>').join('');
update()
</script></body></html>
"""


if __name__=='__main__':
    main()
