"""Standalone 692 comparison. Needs compare_review.py in this directory.

On the instance with native 960 x 640 observations:
python -B hires_review.py --root hires --export hires/review --results hires/review/hires_results.json
Build portable HTML offline:
python -B hires_review.py --results hires_results.json --out hires.html
For selected images available locally: also add --media DIR.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from compare_review import (ORDER, TIMES, aggregate, digest, encode, paired, read,
                            require, sha)

GROUPS = ('base', 'low', 'high', 'dense')
SOURCE = '82228025d8edbe05f5903fa4293ca11967e80c1387a63bafb6b019121a482c87'
STAGES = dict(**TIMES, boundary=[115, 120, 123, 124, 125, 126, 127, 129, 130])
SELECT = (90, 120, 125)


def validate(rows, stage, hits):
    require([(r['raw'], r['camera']) for r in rows] ==
            [(n,c) for n in STAGES[stage] for c in range(3)], stage)
    common = []
    for r in rows:
        n,c = r['raw'], r['camera']
        require(r['split'] == ('val' if n % 5 == 4 else 'train'), r)
        require(r['pixels'] == r['mask_pixels'] == hits[n][c], r)
        require(0 < r['psnr'] < 100 and 0 < r['upper_psnr'] < 100, r)
        require(-1 <= r['ssim'] <= 1 and 0 <= r['mae'] <= 1.001, r)
        require(abs(r['spill'] - r['mass_off_guard']/max(r['target_mass'],.01)) < 1e-6, r)
        require(('restore_max' in r) == bool(r['pixels']), r)
        if r['pixels']:
            require(0 <= r['restore_max'] <= 1e-5 and r['mean_visible'] == r['visible'], r)
            for k in ('visible','person_mae','delete_change','spill'):
                require(0 <= r[k] <= 1.001,r)
        if stage in ('four','handoff'):
            require(r['comparison'] == f'{stage}_{n:03d}_{c}.png',r)
        common.append([n,c,r['pixels'],r['supported'],r['split'],r['guard_pixels']])
    return digest(common)


def summary(rows):
    r = aggregate(rows)
    total = sum(x['target_mass'] for x in rows)
    outside = sum(x['mass_off_guard'] for x in rows)
    r.update(spill_pooled=outside/total if total else None, target_mass=total,
             outside=outside, unsupported_mass=sum(x['target_mass'] for x in rows if not x['pixels']))
    r.update(ssim=mean(x['ssim'] for x in rows), upper_psnr=mean(x['upper_psnr'] for x in rows))
    return r


def compare(rows, ref):
    result = paired(rows,ref)
    # New evaluator emits spill even for frames without a projected person.
    # Use the same 42 observed views as the aggregate in the main table.
    observed = [[r for r in view if r['pixels']] for view in (rows,ref)]
    result['spill'] = paired(*observed)['spill']
    for k in ('ssim','upper_psnr'):
        a = [r[k]-q[k] for r,q in zip(rows,ref)]
        result[k] = dict(n=len(a), delta=mean(a), improved=sum(x>1e-7 for x in a))
    return result


def select_panel(folder, label, raw, rows, out):
    """Keep the reference only once. Compare exact source bytes before sharing."""
    from PIL import Image
    base = label=='base'
    panel = Image.new('RGB',(2880 if base else 1920,1920))
    inputs, refs = {}, []
    for j,c in enumerate(ORDER):
        r, = (x for x in rows if x['raw']==raw and x['camera']==c)
        path = folder / r['comparison']
        require(sha(path)==r['sha256'],path)
        inputs[path.name] = r['sha256']
        with Image.open(path) as im:
            require(im.mode=='RGB' and im.size==(2880,640) and im.format=='PNG',path)
            refs.append(hashlib.sha256(im.crop((0,0,960,640)).tobytes()).hexdigest())
            tile = im if base else im.crop((960,0,2880,640))
            panel.paste(tile,(0,j*640))
    meta = dict(reference=digest(refs), sources=inputs,
                pixels=hashlib.sha256(panel.tobytes()).hexdigest())
    if out:
        out.mkdir(exist_ok=True,parents=True)
        dest = out / f'{label}_{raw:03d}.webp'
        if not dest.exists():
            panel.save(dest,lossless=True,method=2)
        with Image.open(dest) as im:
            require(im.mode=='RGB' and im.size==panel.size and im.tobytes()==panel.tobytes(),dest)
        meta.update(filename=dest.name, sha256=sha(dest), bytes=dest.stat().st_size)
    return meta


def collect(root, export):
    data = read(root/'data.json')
    plan = read(root/'output/plan.json')
    gate = read(root/'output/passed.json')
    binding = hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k!='binding'},
                                        sort_keys=True).encode()).hexdigest()
    require(plan['source']['sha']==gate['source']==SOURCE and
            gate['binding']==plan['binding']==binding, 'source')
    require(gate['seconds']>=600 and gate['replay_updates']==12 and gate['control_probes']==2,'smoke')
    require(plan['budget']==5000 and all(sha(root/f)==s for f,s in plan['files'].items()),'implementation')
    require(data['dimensions']==[960,640] and data['guard_px']==8 and
            data['cameras']==['FRONT','FRONT_LEFT','FRONT_RIGHT'], 'sensor contract')
    require((data['train'],data['validation'])==(159,39) and len(data['samples'])==198, 'split')
    hits = {r['n']:r['hits'] for r in data['samples']}
    require(set(hits)==set(range(198)), 'frame list')
    results = dict(groups={}, pair={}, source=SOURCE, data=sha(root/'data.json'), checks={},
                   binding=plan['binding'], smoke={k:gate[k] for k in ('seconds','steps','replay_updates')})
    stages = {}
    for label in GROUPS:
        path = root/'output'/label
        if not (path/'ready.json').is_file():
            continue
        ready = read(path/'ready.json')
        require(ready['group']==label and ready['source']==SOURCE,'35K reference')
        require(ready['binding']==plan['binding'],'unexpected run')
        updates = 0 if label=='base' else 5000
        require(ready['step']==35000+updates and ready['updates']==updates,'budget')
        files=ready['files']
        expected = {stage+'.json' for stage in STAGES}
        expected.update(f'{stage}_{n:03d}_{c}.png' for stage in ('four','handoff')
                        for n in STAGES[stage] for c in range(3))
        if updates:
            expected.update(['training.json','final.json','final.pt'])
        require(set(files)==expected,'unexpected evaluation contents')
        for filename,checksum in files.items():
            if filename.endswith(('.json','.png')):
                require(Path(filename).name==filename and sha(path/filename)==checksum, filename)
        group = {k:ready[k] for k in ('step','static','rigid','actor','sha')}
        group.update(receipt=sha(path/'ready.json'), images={}, stages={}, hashes={})
        if updates:
            final=read(path/'final.json')
            train=read(path/'training.json')
            require(final['step']==train['steps']==5000 and final['sha']==group['sha']==files['final.pt'],
                    'final')
            require(final['binding']==plan['binding'] and final['group']==label and
                    final['source']==SOURCE and final['bytes']==(path/'final.pt').stat().st_size,'checkpoint')
            require(group['actor']==results['groups']['base']['actor'] and
                    group['rigid']==results['groups']['base']['rigid'],'dynamic bank')
            added=group['static']-results['groups']['base']['static']
            require(added==sum(e['added'] for e in train['growth']) and
                    (added>0)==(label=='dense'),'growth')
            splits = sum(e['split'] for e in train['growth'])
            clones = sum(e['clone'] for e in train['growth'])
            require(splits+clones==added,'density event counts')
            group.update(growth=added, splits=splits, clones=clones,
                         seconds=train['cuda_seconds'], peak_mib=train['peak_mib'],
                         actor_steps=train['person_steps'])
        else:
            require(group['sha']==SOURCE,'base')
        rawdata = {}
        for stage in STAGES:
            file = path/(stage+'.json')
            require(file.name in files, file)
            rows = rawdata[stage] = read(file)
            sig = validate(rows,stage,hits)
            require(results['checks'].setdefault(stage,sig)==sig,'mask and split')
            group['hashes'][stage] = sha(file)
            group['stages'][stage] = summary(rows)
            if stage=='validation':
                group['cameras'] = [summary([r for r in rows if r['camera']==c]) for c in range(3)]
                group['validation'] = [{k:r[k] for k in ('raw','camera','pixels','psnr','upper_psnr',
                    'ssim','mae','person_mae','visible','spill','restore_max') if k in r} for r in rows]
            if stage in ('four','handoff'):
                require(all(files[r['comparison']]==r['sha256'] for r in rows),'PNG digest')
            if stage=='clip':
                group['clip']=[{k:r[k] for k in ('raw','pixels','visible','person_mae','spill',
                              'delete_change','restore_max')} for r in rows if r['camera']==0]
            if stage=='boundary':
                group['boundary'] = [{k:r[k] for k in ('raw','camera','pixels','visible','target_mass',
                    'spill','mass_off_guard','person_mae') if k in r} for r in rows]
            for n in SELECT:
                if stage != ('four' if n==90 else 'handoff'):
                    continue
                p = select_panel(path,label,n,rows,export)
                key=str(n)
                if label!='base':
                    require(p['reference']==results['groups']['base']['images'][key]['reference'],'RGB mismatch')
                group['images'][key] = p
        stages[label] = rawdata
        results['groups'][label] = group
    require('base' in stages,'baseline not ready')
    for a in stages:
        for b in stages:
            if a!=b:
                results['pair'][a+'_'+b] = compare(stages[a]['validation'],stages[b]['validation'])
    return results


def build(results, media, out):
    data = read(results)
    for label,g in data['groups'].items():
        for item in g['images'].values():
            if media:
                from PIL import Image
                path=media/item['filename']
                require(path.parent==media and path.stat().st_size==item['bytes'] and
                        sha(path)==item['sha256'],path)
                with Image.open(path) as im:
                    require(im.mode=='RGB' and im.size==(2880 if label=='base' else 1920,1920),path)
                    require(hashlib.sha256(im.tobytes()).hexdigest()==item['pixels'],path)
                item.clear()
                item['url']=path.resolve().as_uri()
            else:
                item.clear()
        g.pop('validation')
    html = HTML.replace('DATA_HERE',encode(data).replace('<',r'\u003c'))
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(html.encode('utf-8'))
    print(out.name,sha(out))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--export',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--media',type=Path)
    args=p.parse_args()
    if args.root:
        report=collect(args.root,args.export)
        args.results.parent.mkdir(parents=True,exist_ok=True)
        args.results.write_bytes((encode(report)+'\n').encode())
        print(list(report['groups']),args.results.stat().st_size,sha(args.results))
    if args.out:
        build(args.results,args.media,args.out)


from compare_review import HTML as THEME

STYLE = THEME.split('<style>', 1)[1].split('</style>', 1)[0]
HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waymo 692 · 分辨率与静态高斯增密</title>
<style>""" + STYLE + r"""
select{font:inherit;background:#142335;color:#d7e4f5;border:1px solid #354861;border-radius:7px;padding:7px}
label{display:flex;align-items:center;gap:7px}h2{margin:0}article p+div{margin-top:8px}.controls{padding:12px 14px}.light{font-weight:500;color:var(--body)}
.photo img{user-select:none;pointer-events:none}#loupe{max-width:1540px;width:98vw}#loupe .photo{cursor:crosshair}
#loupe input{max-width:180px;accent-color:var(--a);min-width:72px}#coords{font:14px Consolas,monospace;color:var(--a)}
#panelZoom .row{padding:7px 12px}#panelZoom small,#photos small{white-space:nowrap}#delta,#review{margin-top:10px}
#metric th:first-child,#metric td:first-child{position:sticky;left:0;background:var(--card)}#metric .selected td:first-child{background:#123437}
#metric tr.ref td:first-child{color:var(--b)}#metric tr.selected td:first-child{color:var(--a)}
#detailTitle{margin:10px 0}#steps table td{font-size:13px}#directions{padding:0 5px}
@media(max-width:1050px){#panelZoom{gap:6px}#loupe input{max-width:105px}}
@media(max-width:680px){select{font-size:13px}.controls{padding:10px}.flow{gap:3px}.three .row{padding:7px 10px}#panelZoom .photo{aspect-ratio:3/2}#loupe input{width:110px;max-width:32vw}#sliders{position:sticky;top:0;z-index:1;background:var(--card);padding:6px 0}#loupe .row{gap:7px}}
</style></head><body>
<main>
<header><div><div class="tag">WAYMO　/　TRAIN 692　　 960 × 640</div>
<h1>分辨率与静态高斯增密</h1><p>从同一 35K 检查点出发，固定 39 个留出时刻、三路相机和评价分辨率。</p></div>
<nav><a href="repair.html">三目逐帧修复对照 ↗</a>　<a href="compare.html">5K–35K 对照 ↗</a>　<a href="gpu.html">行人编辑 ↗</a>　<a href="hires_results.json">核验记录 ↗</a></nav></header>
<section class="box controls">
<div class="row"><nav id="keys" aria-label="配对实验"></nav><nav id="sides"><label class="green">A<select id="a" aria-label="实验组"></select></label><label class="blue">B<select id="b" aria-label="对照组"></select></label></nav></div>
<p class="space" id="purpose"></p></section>
<div class="cards" id="cards"></div>
<section id="gallery" hidden>
<div class="row"><nav id="frames"></nav><nav id="mode"></nav><nav id="presets"><button id="walker">放大行人</button><button id="building">放大楼面</button></nav></div>
<div id="photos"></div><p class="label" id="legend"></p></section>
<section>
<div class="row"><h2>同分辨率留出评价</h2><small>有效图像区域 · 117 个视图等权</small></div>
<p class="label">三条续训分支各更新 5,000 步，均使用原相机位姿。上半幅取前 320 行，结构相似性按有效亮度窗口计算。</p>
<div id="metric" class="box scroll"></div><div class="note" id="delta"></div><p id="review"></p>
<div class="two"><article class="box"><h3 class="pad">逐摄像头 · A 相对 B</h3><div id="cams" class="scroll"></div></article>
<article class="box"><h3 class="pad">行人 · 同帧隐藏与恢复</h3><div class="scroll" id="edits"></div>
<p class="pad">只统计有行人激光采样点的相机视图。颜色误差和删除变化为 0–1 范围内的 RGB 平均绝对差。</p></article></div>
</section>
<section>
<div class="row"><h2>从正前视进入左前视</h2><nav id="switch"></nav></div>
<p class="label">点上贡献为行人高斯在激光采样点上的平均可见贡献。外溢统计位于保护区外的贡献总量，保护区由采样点向外扩 8 像素。</p>
<div id="edge" class="box scroll"></div><p id="caution" class="note"></p>
<details><summary>查看连续 17 帧正前视 · raw080–096</summary><div class="scroll" id="clip"></div></details>
</section>
<section><h2>实验设计</h2>
<div class="flow"><div>35K 场景<br>同一完整状态</div><b>→</b>
<div>直接渲染<br>或续训 5K</div><b>→</b><div>480 × 320<br>或 960 × 640</div><b>→</b>
<div>固定点数<br>或静态分裂与复制</div><b>→</b><div>统一 960 × 640<br>留出与删除复核</div></div>
<p>低分辨率续训保留原训练输入。高分辨率分支直接从原始数据生成监督，并重新投影激光点。增密只作用于静态高斯。</p><p id="growth"></p>
<details><summary>查看训练规模与校验摘要</summary><div id="steps" class="scroll"></div><div class="pad" id="sources"></div></details>
</section>
<footer><b>免责声明</b>　四组对照限于 Waymo 692 的原相机轨迹。放大窗口展示所选训练时刻，留出指标单独计算。目标采样点稀疏时，保护区外仍可能包含人体。恢复差为零仅说明编辑开关可逆，仍需观察新显露区域及轮廓。</footer>
</main>
<dialog id="loupe">
<div class="row"><h2 id="zoomTitle">同步局部放大</h2><button id="close">关闭 ×</button></div>
<div class="row space"><nav id="zoomCams"></nav><nav id="zoomScales"></nav><div id="coords"></div></div>
<div id="panelZoom" class="three"></div>
<div class="row space" id="sliders"><label>水平<input id="x" type="range" min="0" max="959" aria-label="裁剪中心横坐标"></label><label>垂直<input id="y" type="range" min="0" max="639" aria-label="裁剪中心纵坐标"></label>
<small id="directions">点击任意放大图定位同一像素</small></div>
</dialog>
<script>
const D=DATA_HERE;

const $=id=>document.getElementById(id), set=(id,x)=>$(id).innerHTML=x;
const G=D.groups, names={base:'35K 原始',low:'40K 低分辨率',high:'40K 高分辨率',dense:'40K 高分辨率增密'};
const groups=Object.keys(G), order=[1,0,2], cam=['正前视','左前视','右前视'];
const presets=[
 ['low','base','续训 5K','保持 480 × 320 训练输入，观察额外 5K 更新的影响。'],
 ['high','low','提高分辨率','两组都从 35K 续训 5K，将图像与投影监督从 480 × 320 提高至 960 × 640。'],
 ['dense','high','增加静态高斯','两组均在 960 × 640 续训 5K，仅 A 组引入静态高斯分裂与复制。'],
 ['dense','base','累计变化','A 组在 35K 基础上同时增加训练步数、监督分辨率和静态高斯数量。']
];
let a=groups[groups.length-1], b=groups[Math.max(0,groups.length-2)], frame=90, mode=a===b?1:0, sensor=0;
const f=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—', pct=x=>Number.isFinite(x)?f(x*100,2)+'%':'—';
const sign=(x,n=3)=>Number.isFinite(x)?(x>0?'+':'')+f(x,n):'—';
const dp=(x,y,n=3)=>Number.isFinite(x)&&Number.isFinite(y)?sign(x-y,n):'—';
const raw=x=>'raw'+String(x).padStart(3,'0');
const table=(head,rows)=>'<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>';
const row=(cells,cls='')=>'<tr class="'+cls+'">'+cells.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
function bar(id,items,index,select) {
 const node=$(id);node.replaceChildren();
 items.forEach((item,i)=>{
   const p=document.createElement('button');
   p.textContent=item;p.classList.toggle('on',i===index);p.setAttribute('aria-pressed',i===index);
   p.onclick=()=>select(i);node.appendChild(p);
 });
}
function metrics(){
 const options=presets.filter(([x,y])=>G[x]&&G[y]), chosen=options.findIndex(([x,y])=>x===a&&y===b);
 bar('keys',options.map(t=>t[2]),chosen,i=>{[a,b]=options[i];update()});
 for(const id of ['a','b']){
   const dom=$(id);dom.value=id==='a'?a:b;
   dom.disabled=groups.length===1;
 }
 $('sides').hidden=a===b;
 set('purpose',chosen>=0?options[chosen][3]:a===b?'35K 检查点直接渲染。其余组在完成评价后加入配对对照。':'对照 '+names[a]+' 与 '+names[b]+'，指标变化按 A 减 B 计算。');
 const A=G[a],B=G[b], V=A.stages.validation,W=B.stages.validation,P=D.pair[a+'_'+b];
 const cards=[['psnr','PSNR ↑',' dB',2],['ssim','亮度 SSIM ↑','',4],['upper_psnr','上半幅 PSNR ↑',' dB',2],['person_mae','行人采样点误差 ↓','',4]];
 set('cards',cards.map(([k,title,unit,n])=>{
   const d=V[k]-W[k], color=(k==='person_mae'?-1:1)*d>0?'green':'orange';
   return '<article class="box pad"><small>'+title+'</small><b>'+f(V[k],n)+'<small>'+unit+'</small></b>'+
      (P?'<small><span class="'+(Math.abs(d)>1e-7?color:'')+'">'+sign(d,n+1)+'</span>　B '+f(W[k],n)+'</small>':'<small>'+names[a]+'</small>')+'</article>';
 }).join(''));
 set('metric',table(['组别','训练尺寸','静态点数','PSNR ↑','SSIM ↑','上半幅 ↑','全图误差 ↓','行人误差 ↓','按像素 ↓','点上贡献','保护区外'],
 groups.map(k=>{
   const g=G[k],v=g.stages.validation;
   return row([(k===a?'A　':k===b?'B　':'')+names[k],['base','low'].includes(k)?'480 × 320':'960 × 640',g.static.toLocaleString('en-US'),
    f(v.psnr),f(v.ssim,4),f(v.upper_psnr),f(v.mae,4),f(v.person_mae,4),f(v.person_weighted,4),pct(v.visible),pct(v.spill_pooled)],k===a?'selected':k===b?'ref':'');
 })));
 $('delta').hidden=!P;
 if(P)set('delta',cards.map(([k,title])=>title.replace(/[↑↓]/g,'')+P[k].improved+' / '+P[k].n).join('　·　')+'　个视图改善');
 set('review','行人误差与点上贡献按 '+V.observed+' 个有采样的留出视图等权。「按像素」将行人误差按 '+V.points.toLocaleString('en-US')+' 个采样像素加权。「保护区外」以全部 '+V.views+' 个视图的区外贡献之和除以总贡献。');
 set('cams',table(['相机','PSNR','Δ dB','SSIM','Δ SSIM','上半幅','Δ dB'],order.map(c=>{
   const u=A.cameras[c],v=B.cameras[c];return row([cam[c],f(u.psnr),dp(u.psnr,v.psnr),f(u.ssim,4),dp(u.ssim,v.ssim,4),f(u.upper_psnr),dp(u.upper_psnr,v.upper_psnr)]);
 })));
 set('edits',table(['A 组','视图','行人误差','点上贡献','删除变化','恢复最大差'],['four','clip','handoff','validation'].map((s,i)=>{
   const v=A.stages[s];return row([['四时刻','连续 17 帧','跨摄 4 帧','留出集'][i],v.observed+' / '+v.views,f(v.person_mae,4),pct(v.visible),f(v.delete_change,4),v.restore_max]);
 })));
 set('clip',table(['正前视','采样像素','行人误差 A','B','点上贡献 A','B','保护区外 A','B','删除变化 A','恢复最大差 A'],
    A.clip.map((x,i)=>{const y=B.clip[i];return row([raw(x.raw),x.pixels,f(x.person_mae,4),f(y.person_mae,4),pct(x.visible),pct(y.visible),pct(x.spill),pct(y.spill),f(x.delete_change,4),x.restore_max],x.raw===90?'selected':'')})));
 set('growth',G.dense?'静态高斯从 '+G.base.static.toLocaleString('en-US')+' 个增加至 '+G.dense.static.toLocaleString('en-US')+' 个，其中分裂新增 '+G.dense.splits.toLocaleString('en-US')+' 个，复制新增 '+G.dense.clones.toLocaleString('en-US')+' 个。':'');
 set('steps',table(['组别','步数','静态点','增量','刚体点','行人点','行人更新','CUDA 秒','显存峰值 MiB','状态 SHA-256'],
    groups.map(k=>{const g=G[k];return row([names[k],g.step,g.static,g.growth||0,g.rigid,g.actor,g.actor_steps??'—',f(g.seconds,1),f(g.peak_mib,1),g.sha.slice(0,12)+'…'])})));
 set('sources','单列工程验证 '+f(D.smoke.seconds,1)+' 秒，'+D.smoke.steps+' 步，恢复重放 '+D.smoke.replay_updates+' 步。<p>输入摘要　'+D.data+'</p><p>实验配置摘要　'+D.binding+'</p><p>35K 状态摘要　'+D.source+'</p>');
 boundary();
}
function boundary(){
 bar('switch',cam,sensor,i=>{sensor=i;boundary()});
 const left=G[a].boundary.filter(r=>r.camera===sensor), right=G[b].boundary.filter(r=>r.camera===sensor);
 const ratio=r=>r.target_mass>.01?pct(r.spill):'—';
 set('edge',table([cam[sensor],'采样像素','点上贡献 A','B','保护区外 A','B','区外 α·px A','B','总量 α·px A','B'],
   left.map((x,i)=>{const y=right[i];return row([raw(x.raw),x.pixels,pct(x.visible),pct(y.visible),ratio(x),ratio(y),f(x.mass_off_guard,2),f(y.mass_off_guard,2),f(x.target_mass,2),f(y.target_mass,2)],x.raw===125?'selected':'')})));
 const t=left.find(r=>r.raw===125);
 set('caution',cam[sensor]+' raw125 有 '+t.pixels+' 个行人采样像素。α·px 表示行人可见贡献之和。采样点过少时，同时查看总量与保护区外的绝对量。');
}
let X=530,Y=463,J=1,Z=2.5;
function windowAt(x,y,z){
 const u=Math.min(Math.max(0,x/960-.5/z),1-1/z),v=Math.min(Math.max(0,y/640-.5/z),1-1/z);
 return [u,v];
}
function panes(){
 const one=[a,1,'A · '+names[a],'green'], two=[b,1,'B · '+names[b],'blue'];
 const real=['base',0,'实拍','light'],hidden=[a,2,'A · 隐藏行人','orange'];
 if(mode===2||a===b)return [one,hidden,real];
 return mode===1?[one,real,two]:[one,two,real];
}
function tile([k,col,title,color],j,zoom){
 const im=G[k].images[frame];
 const c=col-(k==='base'?0:1), cols=k==='base'?3:2;
 return '<article class="box"><div class="row"><b class="'+color+'">'+title+'</b><small>'+cam[order[j]]+'</small></div>'+
 '<button class="photo" data-camera="'+j+'" data-idx="'+c+'" data-cols="'+cols+'" aria-label="'+(zoom?'定位':'同步放大')+title+cam[order[j]]+'"><img src="'+im.url+'" alt=""></button></article>';
}
function resize(root,z){
 const [u,v]=windowAt(X,Y,z);
 for(const el of $(root).querySelectorAll('.photo')){
  const {idx,cols,camera}=el.dataset;
  Object.assign(el.firstElementChild.style,{width:+cols*100*z+'%',height:300*z+'%',left:-(+idx+u)*100*z+'%',top:-(+camera+v)*100*z+'%'});
  el.onclick=e=>{
   const r=el.getBoundingClientRect();
   const x=e.detail?(e.clientX-r.left)/r.width:.5,y=e.detail?(e.clientY-r.top)/r.height:.5;
   inspect(+camera,960*(u+x/z),640*(v+y/z),root==='photos'?2.5:z);
  };
 }
}
function move(x,y){
 X=Math.min(959,Math.max(0,Math.round(x)));Y=Math.min(639,Math.max(0,Math.round(y)));
 $('x').value=X;$('y').value=Y;
 const [u,v]=windowAt(X,Y,Z);
 set('coords','x '+Math.round(u*960)+'–'+Math.round((u+1/Z)*960-1)+'　y '+Math.round(v*640)+'–'+Math.round((v+1/Z)*640-1));
 resize('panelZoom',Z);
}
function inspect(j,x,y,z){
 J=j;Z=z;
 set('zoomTitle',raw(frame)+' · '+cam[order[J]]);
 bar('zoomCams',order.map(i=>cam[i]),J,i=>{
   const cross=frame>=120&&J<2&&i<2&&J!==i&&((J===0&&X>770)||(J===1&&X<160));
   const center=frame===125?[848,6]:[903,30];
   inspect(i,cross?center[i]:X,Y,Z);
 });
 const options=[1,2.5,4,6];
 bar('zoomScales',options.map(i=>i+'×'),options.indexOf(Z),i=>inspect(J,X,Y,options[i]));
 set('panelZoom',panes().map(p=>tile(p,J,true)).join(''));
 move(x,y);if(!$('loupe').open)$('loupe').showModal();
}
$('x').oninput=$('y').oninput=()=>move(+$('x').value,+$('y').value);
$('walker').onclick=()=>frame===90?inspect(1,540,463,2.5):inspect(0,frame===125?848:903,489,2.5);
$('building').onclick=()=>inspect(1,705,158,2.5);
$('close').onclick=()=>$('loupe').close();
function images(){
 if(!G.base.images[frame].url)return;
 $('gallery').hidden=false;
 const choices=[90,120,125];
 bar('frames',['raw090 · 过街','raw120 · 跨摄','raw125 · 出画'],choices.indexOf(frame),i=>{frame=choices[i];images()});
 const labels=['A / B','A / 实拍','A / 隐藏行人'];
 bar('mode',a===b?labels.slice(1):labels,a===b?mode-1:mode,i=>{mode=a===b?i+1:i;images()});
 const display=panes();
 if(a===b&&mode===1)display.splice(1,1);
 set('photos',display.slice(0,2).map(t=>'<div class="three">'+order.map((_,j)=>tile(t,j,false)).join('')+'</div>').join(''));
 const hits=c=>G[a].boundary.find(t=>t.raw===frame&&t.camera===c).pixels;
 const message=frame===125?'正前视剩 '+hits(0)+' 个采样像素，左前视有 '+hits(1)+' 个。点击「放大行人」后切换正前视，查看画面左缘。':'点击任意画面对照同一相机的局部细节。';
 set('legend','左前 · 正前 · 右前　/　'+raw(frame)+' 训练时刻　/　'+message);
 resize('photos',1);
}
function update(){metrics();images()}
for(const id of ['a','b']){
 set(id,groups.map(g=>'<option value="'+g+'">'+names[g]+'</option>').join(''));
 $(id).onchange=e=>{
   const k=e.target.value;
   if(id==='a'){if(k===b)b=a;a=k}
   else{if(k===a)a=b;b=k}
   update();
 };
}
update();
</script></body></html>
"""


if __name__ == '__main__':
    main()
