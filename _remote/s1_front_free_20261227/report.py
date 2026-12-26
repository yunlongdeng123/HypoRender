"""Regenerate the static dark report from the lightweight measurement records only."""
import json,html
from pathlib import Path
root=Path(__file__).resolve().parent
def load(k):return json.loads((root/'records'/'F10'/(k+'.json')).read_bytes())
r,b,c,v,e=map(load,['road','deletion','crossroad','visual','training'])
arms=['A','D','10k','F10']
labels=dict(zip(arms,['A · 5K','D · 5K','D · 10K','F · 10K']))
ids=dict(zip(arms,['A5K','D5K','D10K','F10K']))
def fmt(a,n=3):
    return '—' if a is None else f'{a:.{n}f}'
def pct(a,total):return f'{100*a/total:.1f}%'
def name(n):return labels[n]
def val(a):return fmt(a) if isinstance(a,float) else str(a)
def table(headers,rows):
    body=[]
    for row in rows:
        cls=' class="focus"' if str(row[0])=='F · 10K' else ''
        body.append('<tr'+cls+'>'+''.join('<td>'+val(x)+'</td>' for x in row)+'</tr>')
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers.split('|'))+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
def opts(first):return ''.join('<option'+(' selected' if n==first else '')+' value="'+n+'">'+labels[n]+'</option>' for n in arms)
def geom(g):
    s=r['groups'][g];d=s['by_method'];count=s['n']
    rows=[]
    for n,m in d.items():
        rows.append([name(n),pct(m['covered'],count),m['accurate'],pct(m['accurate'],count),m['all_high_mae'],
            ' – '.join(map(str,m['near_50'])),' – '.join(map(fmt,m['free'])),m['hole']])
    return f'<p class="hint">共 {count:,} 个固定回波，四组共同覆盖 {s["all_high"]:,} 个</p>'+table('组别|覆盖率 ↑|覆盖且深度准 ↑|占全部回波 ↑|共同深度 MAE m ↓|表面贡献达标数 ↑|前方平均贡献 ↓|极低覆盖数 ↓',rows)
def raw():
    rows=[]
    for reg in ['right','front','late']:
        for i,q in r['by_raw'][reg].items():
            rows.append([('正前' if reg=='front' else '右前')+' · raw'+i.zfill(3),q['n']]+[q['by_method'][n]['accurate'] for n in arms])
    return table('留出时刻|回波数|A · 5K|D · 5K|D · 10K|F · 10K',rows)
def cross(key):
    x=c[key];rows=[]
    for n,u in x['by_method'].items():
        rows.append([name(n),u['covered'],u['both_ok'],' – '.join(map(str,u['near_50'])),u['disagreement_m'],u['p95_m'],*map(lambda a:fmt(a,2),u['rgb_residual'])])
    return f'<p class="hint">固定 {x["n"]} 条同源激光回波，空间差统计限四组双目共同覆盖的 {x["intersection"]} 条</p>'+table('组别|双目覆盖 ↑|双目都准 ↑|双目表面达标 ↑|空间差均值 m ↓|P95 m ↓|原生 RGB 残差 ↓|校色后 ↓',rows)
def delete(key):
    rows=[];q=b['summary'][key]
    for n,d in q['by_method'].items():
        u=r['audit'][n];w=u['summary'][key];h=u['behind'][key]
        rows.append([name(n),d['weak'],d['weak_supported'],d['strong_supported'],f'{h["strong_ok"]} / {h["n"]}',d['largest'],w['strong'],w['other_hits'],f'{w["outside_changed"]} / {w["outside"]}'])
    return f'<p class="hint">车身核心区 {q["core"]:,} 像素，其中 {q["supported"]:,} 个像素有跨时刻路面支持</p>'+table('组别|低覆盖 ↓|支持区低覆盖 ↓|支持区达标 ↑|车后达标 ↑|最大空洞 ↓|错误前遮挡 ↓|误遮其他车 ↓|框外变化 ↓',rows)
def visual(corrected):
    rows=[];a=v['groups']['vehicle'];z=v['visual']['all']
    for k in arms[1:]+['Omni40']:
        n=(ids[k]+('+' if corrected else '')) if k in arms else k
        j=v['labels'].index(n);l=j-1
        rows.append([labels.get(k,'OmniRe 40K'),fmt(z['psnr'][l],2),fmt(z['ssim'][l],4),fmt(z['lpips'][l],4),
          fmt(v['groups']['static']['residual'][j],2),fmt(a['mae'][j],2),fmt(a['residual'][j],2),f'{a["success"][j]} / {a["eligible"]}',a['px'][j],a['p95'][j]])
    return table('组别|PSNR ↑|SSIM ↑|LPIPS ↓|静态残差 ↓|车身色差|车身残差 ↓|配准成功 ↑|偏移 px ↓|P95 px ↓',rows)
def parts():
    rows=[]
    for k,vv in v['groups'].items():
        if k not in ('vehicle','vehicle_FR','vehicle_LF','without_a19','static_FR','static_LF') and not (k.startswith('a') and k[1:].isdigit()):continue
        label={'vehicle_FR':'正前与右前 · 车辆','vehicle_LF':'左前与正前 · 车辆','static_FR':'正前与右前 · 静态','static_LF':'左前与正前 · 静态','without_a19':'剔除 a19','vehicle':'全部车辆'}.get(k,k)
        rows.append([label,vv['samples']]+[fmt(vv['residual'][v['labels'].index(n)],2) for n in ['D5K+','D10K+','F10K+','Omni40']])
    return table('共视 RGB 残差 ↓|单元数|D · 5K|D · 10K|F · 10K|OmniRe',rows)
def color():
    rows=[]
    for n in arms[1:]:
        a=v['appearance'][ids[n]]
        def change(z):return ' → '.join(fmt(x,2) for x in z['mean'][-2:])
        j=v['labels'].index(ids[n])
        rows.append([name(n),*[change(a['seam'][k]['abs_effect']) for k in ('R_to_F_sky','F_to_R_sky')],
                    change(a['sky']['mae']),change(a['sky']['residual']),
                    ' → '.join(fmt(x,2) for x in v['groups']['vehicle']['residual'][j:j+2])])
    return table('组别|右前天空接缝 ↓|正前天空接缝 ↓|天空跨机色差|天空残差 ↓|车辆残差 ↓',rows)
def flow(nodes,tint):
    return '<div class="flow">'+'<span class="arr">→</span>'.join('<div class="node'+(' special' if j in tint else '')+'">'+s+'</div>' for j,s in enumerate(nodes))+'</div>'
def same():
    rows=[]
    for a0,a1 in [('A','D'),('D','10k'),('D','F10'),('10k','F10')]:
        k=a0+a1
        a=r['groups']['right']['paired'][k];h=c['inside_both']['pairs'][k]
        rows.append([labels[a0]+' → '+labels[a1],a['n'],' → '.join(map(fmt,a['mae'])),a['gain'],a['lost'],h['n'],' → '.join(map(fmt,h['disagreement_m']))])
    return table('配对|右前共同点|Z 误差 m ↓|达标新增|达标流失|双目共同点|空间差 m ↓',rows)
def controls():
    opts1=''.join(f'<option value="front{i:03}">正前删除 · raw{i:03}</option>' for i in (79,69,84))+''.join(f'<option value="road{i:03}">右前删除 · raw{i:03}</option>' for i in [94,69,79,84,194])
    opts2=''.join(f'<option value="camera{i:03}_{k}">{c}颜色 · raw{i:03}</option>' for i in (79,94) for k,c in [(3,'右前'),(1,'正前')])
    return f"""<section id="photos"><div class="no">02　/　定点复核</div><h2>正前与右前 · 保留、删除及校色</h2>
<div class="plate" id="plate">
<div class="tools"><select id="scene" aria-label="选择画面">{opts1}{opts2}</select>
<label>上排 <select id="ref">{opts('10k')}</select></label><label>下排 <select id="test">{opts('F10')}</select></label><button id="magnify">局部放大 3×</button><a id="full" target="_blank">查看四组原图</a></div>
<div class="labels" id="columns"></div><div id="miss" class="note" hidden>本页的抽帧保存在本地媒体目录。可在优云通过 metrics/run.py 和 summarize.py 重新生成。</div>
<div class="legend"><b id="refName"></b></div><canvas width="1440" height="320" id="refImg" class="pic"></canvas>
<div class="legend"><b id="testName"></b></div><canvas width="1440" height="320" id="testImg" class="pic"></canvas>
<p class="hint" id="legend"></p></div></section>"""

def actor():
    rows=[]
    for n,k in labels.items():
        q=r['actors']['by_method'][n]
        rows.append([k,q['dual'],q['close'],q['front'],q['right'],q['residual']])
    return table('a3 车身|双目可见 ↑|双目达标 ↑|正前 MAE ↓|右前 MAE ↓|光轴误差差值 ↓',rows)
def views():
    return ''.join(f'<button data-view="g{j}" aria-pressed="{str(j==0).lower()}">{label}</button>' for j,label in enumerate(['右前早段','正前早段','右前后段','右前普通路面','正前普通路面','右前普通后段']))
def viewsbody():
    return ''.join('<div id="g'+str(j)+'"'+(' hidden' if j else '')+'>'+geom(g)+'</div>' for j,g in enumerate(('right','front','late','right_control','front_control','late_control')))

def bycam():
    rows=[]
    for k in arms[1:]+['Omni40']:
        n=ids[k]+'+' if k in arms else k
        j=v['labels'].index(n)-1
        rows.append([labels.get(k,'OmniRe 40K')]+[fmt(v['visual'][cam]['psnr'][j],2) for cam in ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')]+[fmt(v['actor_equal'][n]['residual']['mean'][-1],2)])
    return table('组别|左前 dB ↑|正前 dB ↑|右前 dB ↑|八车等权残差 ↓',rows)

def front():
    d=load('layers')['groups']['front']
    rows=[]
    for i,x in [*d['rows'].items(),('合计',d['total'])]:
        p=x['10k_to_F10']
        cols=lambda k:' → '.join(str(x[n][k]) for n in arms[-2:])
        rows.append(['raw'+i.zfill(3) if i.isnumeric() else i,x['10k']['supported'],cols('accurate'),p['gain'],p['lost'],cols('early'),cols('late'),cols('thin'),cols('strict_early')])
    return table('正前 |支持像素|达标 ↑|新增|流失|偏近 ↓|偏远 ↓|覆盖不足 ↓|严格子集偏近 ↓',rows)
def bydist():
    rows=[]
    for key,name in [('within10','≤ 10 cm'),('10to25','10–25 cm'),('25to50','25–50 cm'),('over50','> 50 cm'),('all','合计')]:
        q=load('scope')['groups'][key]
        cols=lambda k:' → '.join(map(val,q[k]))
        rows.append([name,q['n'],cols('accurate'),cols('too_near'),q['valid_common'],cols('mae'),cols('signed'),cols('p95')])
    return table('距新增训练位置|位置数|达标 ↑|偏近 ↓|共同覆盖|MAE m ↓|有符号偏差 m|P95 m ↓',rows)
def cirows():
    rows=[]
    for label,d,metric in [('三目 PSNR',diff['visual'],'psnr'),('三目 LPIPS',diff['visual'],'lpips')]+[(l,diff['groups'][k],a) for l,k,a in [('车辆残差','vehicle','residual'),('正前与右前车辆','vehicle_FR','residual'),('左前与正前车辆','vehicle_LF','residual'),('剔除 a19','without_a19','residual'),('静态残差','static','residual'),('车辆配准偏移 px','vehicle','px')]]:
        if metric not in d:continue
        x=d[metric]
        rows.append([label,x['n'],fmt(x['mean'][0],4),fmt(x['mean'][1],4),fmt(x['delta'],4),' 至 '.join(fmt(g,4) for g in x['ci']) if x['ci'] else '—'])
    return table('同一交集|样本|原 D 10K|F 10K|变化|95% 配对区间',rows)
def chart():
    xs=[70+104*i for i in range(9)]
    hdr=['重置前','重置后','＋1','＋10','＋50','＋100','＋250','＋500','＋999']
    def panel(key,title):
        content=''
        for p in [30,50,70,90,100]:
            y=20+(100-p)*2.8
            content+=f'<path stroke="#33414f" d="M60 {y} H920"/><text x="48" y="{y+6}" text-anchor="end">{p}%</text>'
        for x,l in zip(xs,hdr):content+=f'<text x="{x}" y="250" text-anchor="middle">{l}</text>'
        legend=[]
        for step,data in e['resets'].items():
            for j,k in enumerate(['reference','trial']):
                color=['#d49b70','#76dec3'][j]
                dash='stroke-dasharray="8 7"' if step=='6000' else ''
                values=[x[key] for x in data[k]]
                ys=[20+(100-100*x['accurate']/x['n'])*2.8 for x in values]
                line=' '.join(f'{x},{y:.1f}' for x,y in zip(xs,ys))
                content+=f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.7" {dash}/>'
                for x,y,u in zip(xs,ys,values):
                    content+=f'<circle cx="{x}" cy="{y}" r="3.3" fill="{color}"><title>{["D","F"][j]} {step} 步　{u["accurate"]} / {u["n"]}</title></circle>'
                legend.append([['D','F'][j]+' · '+str(int(step)//1000)+'K']+[x['accurate'] for x in values])
        return f'<h3>{title}</h3><div class="chart"><svg viewBox="0 0 950 270" aria-label="{title}重置前后达标率" fill="#b2c5d0">{content}</svg></div>'+table('达标点数|'+'|'.join(hdr),legend)
    return '<p><span style="color:#d49b70">● 原 D</span>　<span style="color:#76dec3">● F</span>　虚线 6K，实线 9K。横轴为观测次序。</p>'+panel('right','右前早段')+'<details><summary>正前早段与右前后段</summary>'+panel('front','正前早段')+panel('late','右前后段')+'</details>'
def links():
    return '　'.join(f'<a href="records/F10/{k}.json">{n}</a>' for k,n in [('training','训练'),('paired','相同步数对照'),('layers','删除分层'),('scope','训练位置距离'),('crossroad','同源回波'),('mass_tail','深度分箱'),('visual','三目'),('spill','右前空间复查'),('repeat','重复性'),('figures','图像校验')])
def geometry_table():
    rows=[]
    for k,name in [('front','正前早段'),('right','右前早段'),('late','右前后段'),('front_control','正前普通'),('right_control','右前普通'),('late_control','右前普通后段')]:
        x=r['groups'][k];p=x['paired']['10kF10']
        cols=lambda name:' → '.join(str(x['by_method'][j][name]) for j in arms[2:])
        rows.append([name,x['n'],cols('covered'),cols('accurate'),cols('hole'),p['n'],' → '.join(map(fmt,p['mae']))])
    return table('固定路面|回波数|覆盖 ↑|覆盖且准 ↑|极低覆盖 ↓|共同覆盖|共同深度 MAE m ↓',rows)
def audit():
    rows=[]
    for i,x in enumerate(e['blocks']):
        rows.append([f'{5001+i*1000}–{6000+i*1000}',x['active'],x['n'],fmt(x['mass'],4),fmt(x['loss'],6),x['ge50']])
    return table('训练步|命中步数|目标点次|前方平均贡献|新增项均值|前方贡献 ≥ 0.5',rows)
def summary(key):
    return load('layers')['groups'][key]['total']
def arrow(data,k):
    return ' → '.join(str(data[a][k]) for a in arms[2:])
diff=v['differences']['D10K+ to F10K+']
group=summary('front')
cr=c['inside_both']
pair=cr['pairs']['10kF10']
ma=load('mass_tail')['pairs']['10kF10']
train=e['new'];gate=e['gate']
verdict=json.loads((root/'decision.json').read_bytes())

def spill_table():
    data=load('spill')['groups']
    seq=[]
    for k,label in [('right','早段'),('late','后段')]:
        w=data[k];x=w['lost']
        seq.append([label,w['all']['n'],w['gained']['n'],x['n'],x['n']-x['visible'][1],x['too_near'][1],x['too_far'][1],x['in_front'],x['within2px'],x['dist_lt25cm']])
    return table('右前删除|支持数|新增达标|流失达标|流失中覆盖不足|偏近|偏远|直接命中|外扩命中|≤ 25 cm',seq)
def spill_frames():
    data=load('spill');seq=[]
    for k,x in data['raw'].items():
        z=data['holes'][k];p=x['accurate']
        seq.append(['raw'+k.zfill(3),x['n'],p[0],p[1],p[1]-p[0],*z['weak'],*z['supported']])
    return table('时刻|支持数|D 达标|F 达标|净变化|D 极低覆盖|F 极低覆盖|D 支持区极低覆盖|F 支持区极低覆盖',seq)

page=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene-065 · 正前静态遮挡验证</title><link rel="stylesheet" href="style.css"></head><body><main>
<header><div class="brand">HYPORENDER　/　SCENE-065　·　10K</div>
<nav><a href="#effect">车后路面</a><a href="#photos">原图</a><a href="#space">双目几何</a><a href="#road">完整性</a><a href="#rgb">三目外观</a><a href="#audit">训练记录</a></nav></header>
<h1>{verdict['title']}</h1><p>{verdict['summary']}</p>
<div class="grid">
<article><small>删除 a3 · 正前车后达标像素 ↑</small><span class="num">{arrow(group,'accurate')}</span><p>固定 4,434 个像素，偏近 {arrow(group,'early')}</p></article>
<article><small>正前与右前 · 双目都达标 ↑</small><span class="num">{arrow(cr['by_method'],'both_ok')} <small>/ 890</small></span><p>共同 {pair['n']} 束空间差 {' → '.join(map(fmt,pair['disagreement_m']))} 米</p></article>
<article><small>删除 a3 · 右前后段路面达标像素 ↑</small><span class="num" style="color:#ffb481">{arrow(b['summary']['late']['by_method'],'strong_supported')}</span><p>固定 12,163 个像素　<a href="#photos" id="lateView">查看 raw194</a></p></article></div>
<p class="hint">箭头从原 D 10K 指向新 F 10K。两组均从相同的 D 5K 完整状态继续 5,000 步，逐步核对相机、时刻、位姿时间和运动偏移。分辨率 480 × 320。</p>
{flow(['原正前相机<br>训练集激光回波','车身身份核对<br>去除真实前景','车后静态路面<br>4,486 个位置','只惩罚表面前的<br>静态可见贡献','F 组训练<br>保留全部原监督'],[2,3])}
{flow(['D 5K 完整状态','原 D 与新 F<br>分别到 10K','物理三目渲染<br>保留、删除 a3','深度、覆盖、配准<br>冻结校色与外观'],[1])}
<section id="effect"><div class="no">01　/　正前删除</div><h2>原车身区域内，哪些路面恢复了正确深度</h2>
<p>在原车身内缩区筛选有重复路面回波的像素。达标要求删除后不透明度 α ≥ 0.5，且光轴深度偏差在 ±(0.15 + 0.025Z) 米内。严格子集额外要求同帧留出激光命中 a3，且路面在车身之后。</p>
{front()}
<p>{verdict['edit']}</p>
<h3>按训练位置的三维距离分层</h3><p>将正前训练像素中心按目标路面深度反投影，计算与评测参考回波之间的最近距离。误差统计使用双方均有覆盖的像素，单位米。负偏差表示表面偏近。</p>{bydist()}
<p class="hint">训练与删除区参考都使用其他训练时刻的道路激光。以下同帧双目检验使用独立留出回波。</p></section>
{controls()}
<section id="space"><div class="no">03　/　双目几何</div><h2>同一处可见道路，两台相机是否同时准确</h2>
<p>固定 raw069、079、084、094。按同一束激光匹配正前与右前，保留两路均落在车辆框与可见静态路面冲突区的回波。每束等权。将每路的光轴深度误差沿对应像素中心射线投到世界坐标，计算两向量之差的长度。</p>
{cross('inside_both')}
<p>页首按 D 10K 和 F 10K 两组共同覆盖重算，表格的空间差和 P95 则要求四组同时有覆盖。表面贡献为真实深度容差带内累计的可见权重，达标下限取 0.5。独立评价用 384 个深度箱，按边界箱得到上下界。</p>
<p>{verdict['cross']} 同一四组交集上，D 5K 的空间差为 0.303 米，仍优于 F 10K 的 0.345 米。</p>
<details><summary>全部可见共视道路与配对交集</summary>{cross('all')}{same()}<p class="hint">新增和流失统计右前早段固定回波。两两比较的 MAE 与空间差分别限相应共同覆盖点。</p></details>
<h3>保留 a3 时的双目车身</h3>{actor()}
<p class="hint">固定 {r['actors']['n']} 条车身回波，MAE 与光轴误差差值以 {r['actors']['all_views']} 个四组双目都覆盖的点统计，单位米。</p></section>
<section id="road"><div class="no">04　/　路面与编辑完整性</div><h2>检查右前已有覆盖、其他车辆和车外变化</h2>
{geometry_table()}
<p>覆盖取 α ≥ 0.5，极低覆盖取 α &lt; 0.1。普通路面与冲突区用同一几何筛选。右前后段包含 raw119、134、154、174、194。</p>
<p>{verdict['coverage']}</p>
<h3>删除后的空洞与车后支撑</h3>
<h3>正前早段</h3>{delete('front')}<h3>右前早段</h3>{delete('right')}<h3>右前后段</h3>{delete('late')}
<p class="hint">低覆盖为删除后车身核心区域 α &lt; 0.1，最大空洞取逐帧最大连通域面积。车后达标列使用严格子集。前遮挡统计保留 a3 时遮挡贡献下界 ≥ 0.5，框外变化统计车框外扩 7 像素以外、删除前后通道平均变化超过 5 的像素。</p>
<h3>右前流失的 400 个位置在哪里</h3>
<p>用异时激光的原始三维坐标，逐点投回 58 个正前训练时刻。检查这些点是否位于新约束惩罚的路面前方，并把投影范围向四周各扩两像素复查。</p>
{spill_table()}
<p>共流失 400 个、另有 72 个新达标。流失位置中 312 个跌至 α &lt; 0.5。外扩复查命中 0 个，距新增监督目标不超过 25 厘米的有 5 个。下一步优先检查共享高斯的投影范围与增密、裁剪的影响。</p>
<details><summary>右前逐时刻对照与训练重复性</summary>{spill_frames()}
<p>正式训练的静态高斯数在第 5,050 步首次相差 1 个，10K 时 D 有 1,483,835 个，F 有 1,490,240 个。动态高斯数全程相同。将各组同方法的短跑与正式训练前 801 步配对，静态高斯数在两组中均从第 5,100 步开始出现差异。</p>
<p>下一轮从同一个 D 断点做短程配对诊断。两支共用固定点集与采样，只切换正前约束，记录右前覆盖变化与共享高斯的梯度。在此之前保留原 5K、10K 和 15K 对照，暂不提高分辨率或启动蒸馏写回。</p></details>
<details><summary>分相机、区域和时刻查看四组路面</summary><div class="tools">{views()}</div>{viewsbody()}{raw()}</details>
<details><summary>两次不透明度重置及随后的恢复</summary>{chart()}</details></section>
<section id="rgb"><div class="no">05　/　外观与二维配准</div><h2>固定几何后，单独评价三目图像</h2>
<p>校色仅用 160 个训练时刻，保留独立相机响应、共享天空方向修正和图内亮度连续性约束。39 个留出时刻共 117 张图。图像评分统一为 832 × 480，OmniRe-noSMPL 40K 的训练包含全部 199 个时刻。</p>
{visual(True)}
<p>共视残差比较预测与实拍的跨机有符号色差，以 8 位 RGB 计。按时刻、相机对和目标构成等权单元，颜色要求至少 30 条同源回波。配准成功率按各方法有效数量报告，表内偏移取实拍与全部方法都成功的 {v['groups']['vehicle']['common']} 项。</p>
{cirows()}
<p class="hint">差值为 F 减 D。按连续 10 个原始时刻分块做 5,000 次配对重采样。配准偏移为双向局部配准的像素距离，配对差异只取两组与实拍均成功的单元。</p>
<p>{verdict['rgb']}</p>
<details><summary>逐车、相机对与剔除 a19</summary>{bycam()}{parts()}</details>
<details><summary>原生结果与正前、右前的天空亮度接缝</summary>{visual(False)}{color()}<p class="hint">箭头在本表特指同一组校色前到校色后。接缝取图内跨共视边界的亮度变化相对于实拍的偏差。</p></details></section>
<section id="audit"><div class="no">06　/　单变量与复核</div><h2>只改变正前静态层收到的梯度</h2>
<p>固定 S1、物理视场、静态路面 RGB 和右前 D 组中位深度与表面覆盖监督。保持原相机内参、曝光与运动模型。从旧正前训练坐标的 7,558 个候选出发，逐步确认原始回波属于 a3 车身，排除同帧非目标前景、与旧路面矛盾的位置及其他时刻的静态前景。最终保留 58 个时刻、4,486 个训练位置。</p>
<p>将 72 个深度箱中完整落在表面容差带之前的静态可见贡献相加，按目标像素计算 0.05 × 均方值。辅助光栅使用同一静态状态，保留原屏幕梯度与增密路径。表内单独列出新增项，主损失日志沿用原口径。</p>
{audit()}
<p>同一批有效时刻分别取第一次和最后一次观测，按像素数加权，表面前贡献从 {fmt(e['first_last'][0]['mass'],4)} 变为 {fmt(e['first_last'][1]['mass'],4)}。正式 {e['active']['active']} 步生效，共 {e['active']['n']:,} 点次。分箱总贡献与原静态不透明度的最大差为 {e['active']['max_closure']:.2e}。</p>
<p>单卡 RTX 4090，正式训练 CUDA 时间 {train['cuda_s']/60:.1f} 分钟，峰值显存 {train['peak_mib']/1024:.2f} GiB。工程短跑 {gate['primary']['cuda_s']:.1f} 秒，含重放合计 {gate['updates']} 步。5,100 步冷恢复后重放 {gate['replay']['updates']} 步，主损失最大差 {gate['max_loss_difference']:.2e}，新增项最大差 {gate['max_front_difference']:.2e}。</p>
<p>{links()}　<a href="records/ssd.json">实例断点校验</a>　<a href="plan.md">试验计划</a>　<a href="README.md">复现</a></p></section>
<footer><p class="hint"><strong>免责声明</strong>　本次为单场景单种子对照。投影中心未命中仍可能存在高斯投影重叠或训练差异。极低覆盖仅表示可见贡献不足。删车后没有实拍真值，跨时刻路面支持和监督距离用于局部诊断。单帧双目与二维配准不能证明车辆全程身份稳定、三维碰撞正确或闭环驾驶收益。优云 US3 挂载失败，9K 和 10K 断点已在实例 SSD 复核，云端副本尚未核验。</p></footer>
</main><script src="viewer.js"></script></body></html>"""
(root/'index.html').write_text(page,encoding='utf-8')
