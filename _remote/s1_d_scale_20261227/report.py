"""Regenerate the static dark report from the lightweight measurement records only."""
import json,html
from pathlib import Path
root=Path(__file__).resolve().parent
def load(k):return json.loads((root/'records'/(k+'.json')).read_bytes())
r,b,c,v,e=map(load,['road','deletion','crossroad','visual','run'])
arms=['A','D','10k','15k']
labels=dict(zip(arms,['A · 5K','D · 5K','D · 10K','D · 15K']))
ids=dict(zip(arms,['A5K','D5K','D10K','D15K']))
def fmt(a,n=3):
    return '—' if a is None else f'{a:.{n}f}'
def pct(a,total):return f'{100*a/total:.1f}%'
def name(n):return labels[n]
def val(a):return fmt(a) if isinstance(a,float) else str(a)
def table(headers,rows):
    body=[]
    for row in rows:
        cls=' class="focus"' if str(row[0])=='D · 15K' else ''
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
    return table('留出时刻|回波数|A · 5K|D · 5K|D · 10K|D · 15K',rows)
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
    for k in arms+['Omni40']:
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
        rows.append([label,vv['samples']]+[fmt(vv['residual'][v['labels'].index(n)],2) for n in ['A5K+','D5K+','D10K+','D15K+','Omni40']])
    return table('共视 RGB 残差 ↓|单元数|A · 5K|D · 5K|D · 10K|D · 15K|OmniRe',rows)
def color():
    rows=[]
    for n in arms:
        a=v['appearance'][ids[n]]
        def change(z):return ' → '.join(fmt(x,2) for x in z['mean'][-2:])
        j=v['labels'].index(ids[n])
        rows.append([name(n),*[change(a['seam'][k]['abs_effect']) for k in ('R_to_F_sky','F_to_R_sky')],
                    change(a['sky']['mae']),change(a['sky']['residual']),
                    ' → '.join(fmt(x,2) for x in v['groups']['vehicle']['residual'][j:j+2])])
    return table('组别|右前天空接缝 ↓|正前天空接缝 ↓|天空跨机色差|天空残差 ↓|车辆残差 ↓',rows)
def flow(nodes,tint):
    return '<div class="flow">'+'<span class="arr">→</span>'.join('<div class="node'+(' special' if j in tint else '')+'">'+s+'</div>' for j,s in enumerate(nodes))+'</div>'
def analysis():
    rows=[]
    for key in ('D5K+ to D10K+','D10K+ to D15K+','D5K+ to D15K+','D15K to D15K+'):
        x=v['differences'][key]
        def diff(z):
            return fmt(z['delta'])+'　['+'，'.join(map(fmt,z['ci']))+']' if z['ci'] else fmt(z['delta'])
        rows.append([key.replace(' to ',' → '),diff(x['visual']['psnr']),diff(x['groups']['vehicle']['residual']),diff(x['groups']['static']['residual'])])
    return table('后者减前者|PSNR|车辆残差|静态残差',rows)
def same():
    rows=[]
    for a0,a1 in [('A','D'),('D','10k'),('D','15k'),('10k','15k')]:
        k=a0+a1
        a=r['groups']['right']['paired'][k];h=c['inside_both']['pairs'][k]
        rows.append([labels[a0]+' → '+labels[a1],a['n'],' → '.join(map(fmt,a['mae'])),a['gain'],a['lost'],h['n'],' → '.join(map(fmt,h['disagreement_m']))])
    return table('配对|右前共同点|Z 误差 m ↓|达标新增|达标流失|双目共同点|空间差 m ↓',rows)
def controls():
    opts1=''.join(f'<option value="front{i:03}">正前删除 · raw{i:03}</option>' for i in (79,69,84))+''.join(f'<option value="road{i:03}">右前删除 · raw{i:03}</option>' for i in [94,69,79,84,194])
    opts2=''.join(f'<option value="camera{i:03}_{k}">{c}颜色 · raw{i:03}</option>' for i in (69,94) for k,c in [(3,'右前'),(1,'正前')])
    return f"""<section id="photos"><div class="no">03　/　定点复核</div><h2>同一时刻，保留与删除 a3</h2>
<div class="plate" id="plate">
<div class="tools"><select id="scene" aria-label="选择画面">{opts1}{opts2}</select>
<label>上排 <select id="ref">{opts('D')}</select></label><label>下排 <select id="test">{opts('15k')}</select></label><a id="full" target="_blank">查看四组原图</a></div>
<div class="labels" id="columns"></div><div id="miss" class="note" hidden>本页的抽帧保存在本地媒体目录。可在优云通过 geometry/run.py 和 disocclusion.py 重新生成。</div>
<div class="legend"><b id="refName"></b></div><canvas width="1440" height="320" id="refImg" class="pic"></canvas>
<div class="legend"><b id="testName"></b></div><canvas width="1440" height="320" id="testImg" class="pic"></canvas>
<p class="hint" id="legend"></p></div></section>"""

def reset_chart(g):
    def val(n):return n[g]['accurate']*100/n[g]['n']
    ys=[30,50,70,90,100]
    X=[80+102*j for j in range(9)]
    Y=lambda rate:27+2.78*(100-rate)
    col=['#69e0ba','#ffb17c','#85bafa']
    rows=[];pre=[];body=''
    for val0 in ys:
        y=Y(val0)
        body+=f'<path stroke="#314352" d="M65 {y}H920"/><text x="51" y="{y+5}" text-anchor="end">{val0}%</text>'
    for j,s in enumerate(['重置前','刚重置','＋1','＋10','＋50','＋100','＋250','＋500','＋999']):
        body+=f'<text x="{X[j]}" y="268" text-anchor="middle">{s}</text>'
    for idn,(step,events) in enumerate(e['reset'].items()):
        y=[Y(val(n)) for n in events]
        color=col[idn]
        shape=' '.join(f'{p},{n:.1f}' for p,n in zip(X,y))
        body+=f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{shape}"/>'
        for x,j,h in zip(X,y,events):
            body+=f'<circle cx="{x}" cy="{j:.1f}" r="4.5" fill="{color}"><title>第 {step} 步 · {h[g]["accurate"]} / {h[g]["n"]}</title></circle>'
        rows.append([str(int(step)//1000)+'K']+[n[g]['accurate'] for n in events])
    legend='　'.join(f'<span style="color:{color}">●　第 {step} 步</span>' for step,color in zip(e['reset'],col))
    return f'<p>{legend}</p><div class="chart"><svg viewBox="0 0 952 286" role="img" aria-label="重置前后的路面达标率" fill="#aabed1">{body}</svg></div>'+table('达标点数|重置前|刚重置|+1 步|+10|+50|+100|+250|+500|+999',rows)
def actor():
    rows=[]
    for n,k in labels.items():
        q=r['actors']['by_method'][n]
        rows.append([k,q['dual'],q['close'],q['front'],q['right'],q['residual']])
    return table('a3 车身|双目可见 ↑|双目达标 ↑|正前 MAE ↓|右前 MAE ↓|光轴误差差值 ↓',rows)
def timing():
    rows=[]
    for tag,q in e['stages'].items():
        rows.append([labels[tag],q['updates'],q['unique_views'],q['active'],q['static'],q['dynamic'],fmt(q['cuda_s'],1),fmt(q['peak_mib']/1024,2)])
    return table('终点|新增步数|覆盖图数|有效路面监督步数|静态点数|车辆点数|训练秒数|峰值 GiB',rows)
def views():
    return ''.join(f'<button data-view="g{j}" aria-pressed="{str(j==0).lower()}">{label}</button>' for j,label in enumerate(['右前早段','正前早段','右前后段','右前普通路面','正前普通路面','右前普通后段']))
def viewsbody():
    return ''.join('<div id="g'+str(j)+'"'+(' hidden' if j else '')+'>'+geom(g)+'</div>' for j,g in enumerate(('right','front','late','right_control','front_control','late_control')))

def bycam():
    rows=[]
    for k in arms+['Omni40']:
        n=ids[k]+'+' if k in arms else k
        j=v['labels'].index(n)-1
        rows.append([labels.get(k,'OmniRe 40K')]+[fmt(v['visual'][cam]['psnr'][j],2) for cam in ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')]+[fmt(v['actor_equal'][n]['residual']['mean'][-1],2)])
    return table('组别|左前 dB ↑|正前 dB ↑|右前 dB ↑|八车等权残差 ↓',rows)
def front():
    data=load('layers')['groups']['front']
    rows=[]
    for i,g in list(data['rows'].items())+[('合计',data['total'])]:
        q=g['15k']; t=g['D_to_15k']
        rows.append(['raw'+i.zfill(3) if i.isnumeric() else i,q['supported'],g['D']['accurate'],g['10k']['accurate'],q['accurate'],t['lost'],t['early'],q['early'],fmt(q['early_dz_p50'])])
    return table('正前删除|固定像素|5K 达标|10K 达标|15K 达标|从 5K 流失|流失中偏近|15K 全部偏近|偏近中位误差 m',rows)
def frontmap():
    a=load('front_support')['all'];rows=[]
    for key,text in [('lost','5K 达标，15K 未达标'),('kept','持续达标'),('gained','15K 新达标'),('never','两次都未达标')]:
        p=a[key]['any'];u=a[key]['hidden'];rows.append([text,p['n'],p['p50'],u['p50'],pct(p['within_m']['0.1'],p['n']),pct(p['within_m']['0.25'],p['n']),pct(p['within_m']['0.5'],p['n'])])
    return table('删除后的路面|样本数|最近目标 m|最近遮挡目标 m|10 cm 内|25 cm 内|50 cm 内',rows)
def teaching():
    d=load('fixed_sources')['groups']; rows=[]
    for k,n in [('all','全部相邻位置'),('touch_anchor','经过锚点'),('neither_anchor','不经过锚点')]:
        g=d[k];rows.append([n,g['n'],str(g['shared_samples'])+' / '+str(g['original_samples']),*g['mae']])
    return table('A 5K · 位置对|数量|共同样本 / 原样本|原学生 ↓|原教师 ↓|原投影 ↓|每对固定来源 ↓',rows)
def links(keys):
    return '　'.join(f'<a href="records/{k}.json">{n}</a>' for k,n in keys)
page=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene-065 · D 组中程验证</title>
<link rel="stylesheet" href="style.css"></head><body><main>
<header><div class="brand">HYPORENDER　/　SCENE-065　·　2026.12.27</div><nav><a href="#pair">双目路面</a><a href="#edit">删除验证</a><a href="#photos">看原图</a><a href="#road">覆盖</a><a href="#rgb">三目</a><a href="#next">扩展决策</a><a href="#teacher">蒸馏</a></nav></header>
<h1>15K 画面更清晰，正前与右前的路面深度分歧扩大</h1>
<p>固定 480 × 320，D 组从 5K 连续训练至 15K。保留 5K 作几何对照，10K 作下一轮试验参照，15K 作画质参照。先处理正前静态层遮挡，暂缓 35K。</p>
<div class="grid">
<article><small>三目留出 · 校色后 LPIPS ↓</small><span class="num">0.2975 → 0.1907</span><p>117 图，PSNR 同时提高 2.47 dB</p></article>
<article><small>共视路面 · 双目都达标 ↑</small><span class="num warn">732 → 677 <small>/ 890</small></span><p>共同覆盖点空间差从 0.303 升至 0.438 米</p></article>
<article><small>删除 a3 · 正前支持区达标率 ↑</small><span class="num warn">85.7% → 67.9%</span><p>流失的 1,112 个像素中 1,109 个偏近</p></article></div>
{flow(['三目训练图<br>训练集激光回波','S1 物理视场<br>静态路面 RGB','右前中位深度<br>表面带覆盖','共享三维场景<br>5K → 10K → 15K','物理相机渲染<br>保留与删除 a3'],[2,3])}
{flow(['冻结场景<br>三目原生输出','静态与车辆深度<br>遮挡与覆盖'],[1])}
{flow(['冻结场景<br>颜色与透射率','共享天空方向修正','独立相机响应<br>图内亮度差约束','三目校色图<br>保真度与共视误差'],[1,2])}
<p class="hint">只改变训练步数。A 组沿用原路面 RGB 基线。D 组新增监督只作用于右前冲突区的静态路面。每个断点用相同的 160 个训练时刻拟合三项颜色处理，固定场景参数，独立评估 39 个留出时刻。</p>
<section id="pair"><div class="no">01　/　同一束激光的两次观测</div>
<h2>校色后的共视残差下降，三维误差却在增大</h2>
<p>在 raw069、079、084、094 中，选取两路都落在车辆框与静态路面冲突区的同源回波。覆盖要求静态不透明度 α ≥ 0.5，深度达标还要求光轴误差不超过 0.15 + 0.025Z 米。</p>
{cross('inside_both')}
<p class="hint">空间差为两路有符号深度误差沿各自像素中心射线换算到世界坐标后的向量距离。每束等权。表面达标依据容差带内可见贡献 ≥ 0.5，384 个深度箱给出保守上下界。RGB 残差比较同一位置的预测与实拍跨机有符号色差。</p>
<h3>从 5K 到 15K，97 束退出达标集合，42 束新达标</h3>
<p>97 束中有 90 束正前预测过近。其正前平均有符号误差从 −0.374 米移到 −0.978 米，总不透明度从 0.948 升至 0.975。69 束可确认真实表面前方的可见贡献增加，其中 48 束还同时出现表面后方贡献下降。</p>
<p>双目表面贡献下界新达到 0.5 的 127 束中，121 束的平均深度也达标。新增表面覆盖与平均深度退步主要发生在不同位置。单独对照 D 组 5K 和 15K 的 842 束共同覆盖点，空间差增加 13.85 厘米，其中 6.32 厘米来自流失点，6.20 厘米来自仍然达标的点。</p>
<details><summary>全部共视道路与两两交集</summary>{cross('all')}{same()}<p class="hint">两两交集按各自共同覆盖重算。表中新增、流失为右前早段全部固定回波上的达标状态变化。</p></details>
</section>
<section id="edit"><div class="no">02　/　静态层与车辆分离</div><h2>删除 a3 后，正前原车身位置的静态表面偏近</h2>
<p>在 a3 车身内缩区域，用相隔至少 5 帧的其他训练时刻重复路面回波作几何参照。正前共 4,434 个固定位置，5K 到 15K 流失 1,112 个，新增 323 个。流失中 1,109 个偏近，3 个偏远，0 个因 α 低于 0.5 退出。</p>
{front()}
<p>15K 全部 1,195 个偏近像素在只渲染静态层时同样偏近，其他车辆贡献均低于 0.1。其中 raw079 占 698 个。进一步要求留出激光命中 a3 且路面位于其后，695 个位置的达标数仍从 604 降到 480。右前早段同期从 3,340 增至 3,852，后段从 7,827 增至 9,722。</p>
<h3>正前训练已有路面约束，流失点离原有监督更远</h3>
<p>两段各抽到正前 1,664 次，每次都有旧静态深度及路面损失。新增的中位深度和表面带约束仅在右前分别生效 1,140 和 1,124 次。将正前车后重复回波与 160 个训练时刻实际使用的 58,282 个路面目标在世界坐标中匹配，流失点到最近目标的中位距离约为持续达标点的两倍。</p>
{frontmap()}
<p class="hint">距离取三维欧氏距离中位数。遮挡目标取至少一次标为遮挡的 8,527 个目标，右三列按全部目标计算。raw079 单独比较，流失与持续达标两组分别为 21.0、9.3 厘米。394,978 次旧目标重投影中 3 次整数像素有差异。</p>
<details><summary>两路删除、车外影响与 a3 车身深度</summary>
<h3>正前早段</h3>{delete('front')}<h3>右前早段</h3>{delete('right')}<h3>右前后段</h3>{delete('late')}
<p class="hint">低覆盖为删除后 α &lt; 0.1，最大空洞取逐帧最大连通域。车后列增加同帧 a3 激光与深度分离要求。前遮挡和误遮其他车统计保留时的贡献下界 ≥ 0.5。框外变化为原框向外扩 7 像素后，外部平均通道变化超过 5 的像素。</p>
{actor()}<p class="hint">969 条 a3 双目回波，深度误差为四组共同覆盖的 954 条统计，单位米。车身和删除后的路面分别计算。</p></details></section>
{controls()}
<section id="road"><div class="no">04　/　单视角路面完整性</div><h2>右前覆盖率提高，已有覆盖点的深度精度仍需单独检查</h2>
<p>右前早段达标由 3,928 增至 4,017，5K 和 15K 共同覆盖的 4,044 个位置深度 MAE 从 0.231 升到 0.245 米。正前早段总体达标由 1,583 增至 1,699，其中 raw069 由 584 增至 655。共视子集与删除区呈相反趋势。</p>
<div class="tools">{views()}</div>{viewsbody()}
<p class="hint">普通路面为同帧冲突区域之外、通过相同筛选的路面。后段为 raw119、134、154、174、194。前方贡献按真实表面容差带之前的可见质量计算。极低覆盖为 α &lt; 0.1。</p>
<details><summary>逐时刻达标回波</summary>{raw()}</details>
<h3>不透明度重置造成短时覆盖下降</h3><p>在同一步、相同点数下记录重置前与刚重置的右前路面。6K、9K、12K 三次重置后的达标数下降幅度逐次缩小，999 步内均接近重置前。横轴按观测次序排列。</p>
{reset_chart('right')}<details><summary>正前早段重置曲线</summary>{reset_chart('front')}</details></section>
<section id="rgb"><div class="no">05　/　三目保真度与车辆配准</div><h2>右前与正前的车辆残差改善，左前与正前仍有退步</h2>
<p>对照统一使用 39 个时刻、每个时刻 3 张图。S1 各组使用校色结果。OmniRe-noSMPL 40K 训练包含全部 199 个时刻，表中给出相同图像的拟合参照。统一图像评分在 832 × 480 画布完成，路面深度按物理 480 × 320 网格计算。</p>
{visual(True)}
<p>车身原始色差从 14.52 升至 23.91，接近实拍 25.86。相对实拍的有符号色差残差从 21.30 降到 20.17。分相机对看，正前与右前下降 1.99，左前与正前增加 1.33。按八辆车先各自求均值再等权，整体残差从 19.96 升至 20.63。</p>
{bycam()}
<p>配准成功从 17 增至 33 个，实拍为 46 / 48。15K 保留 5K 的全部成功单元。表内偏移和 P95 限实拍、OmniRe、所有原生与校色组都成功的 15 个单元。左前 a11 的 raw039、044、049、054 对均值影响大，去掉这四项后 15K 比 5K 少 0.140 像素。</p>
<details><summary>按车辆、相机对及剔除 a19 复核</summary>{parts()}</details>
<details><summary>原生结果及配对差异区间</summary>{visual(False)}{analysis()}
<p class="hint">加号表示校色。相邻相机对、时刻与目标构成等权单元，要求至少 30 条共视回波。差异区间按连续 10 个原始时刻分块，配对重采样 5,000 次，取 95% 区间。车辆共视颜色有效单元有 54 项，配准另有 48 项可评。</p></details>
<h3>相机响应、天空方向与图内亮度连续性</h3>
{color()}
<p class="hint">箭头从原生指向冻结后的校色结果。用共享天空方向场修正远景，再按相机拟合独立响应，以同图相隔 12 像素的天空差分约束亮度。接缝衡量图内跨共视边界的亮度变化相对于实拍的偏差。颜色量按 8 位计。</p></section>
<section id="next"><div class="no">06　/　分辨率与步数</div><h2>先修正正前几何，再单独验证分辨率</h2>
<div class="grid"><article><h3>第一步 · 480 的单项试验</h3><p>从 D 5K 分叉，仅在正前旧训练相机坐标下，对多时刻证实的路面增加表面前方静态可见贡献惩罚。沿用原相机、RGB、已有覆盖与深度项，避开可见前景。先对照原 10K。</p></article>
<article><h3>第二步 · 同步数 960</h3><p>先确认正前删除区、双目达标数和空间差同步改善，右前覆盖保持，再复核 15K。960 × 640 独立比较，RGB 使用高分辨率，几何监督保持原角尺度。</p></article>
<article><h3>第三步 · 25K 与 35K</h3><p>对照固定种子、训练日历与留出帧。依序检验遮挡、路面覆盖、跨机深度、车辆身份与时序。通过后再分段延长。在线蒸馏接在稳定的长程学生上。</p></article></div>
<h3>正前监督预检 · 仅使用训练数据</h3>
<p>沿用旧正前训练相机的内参与位姿，重新投影来自其他训练时刻的静态路面回波。在 78 个含 a3 车身核心区域的时刻，跨时刻最近深度与中位深度都获重复支持且相互吻合的位置共有 41,956 个。其中 39,579 个位于原遮挡路面监督像素之外。</p>
{table('位置筛选|全部训练时刻|raw065–095 训练时刻',[
['a3 车身内缩区域','141,902','107,209'],['已有遮挡路面目标','3,656','1,765'],['重复回波支持中位深度','49,672','39,548'],['最近与中位均获支持且相符','41,956','32,981'],['其中同帧有稀疏深度','7,739','5,504'],['其中路面比同帧深度远出容差带','7,558','5,332']])}
<p>优先检查最后一行的高置信候选，保持车辆层梯度隔离。计数按时刻与像素累计，同帧深度来自旧缓存，未独立确认每束的车辆归属。<a href="records/front_candidate.json">逐帧候选与来源摘要</a></p>
<h3>108 个右前训练时刻的监督密度复算</h3>
{table('处理顺序|有效格数|角域格数|覆盖率',[
['480 原监督','1,198,796','1,420,930','84.37%'],['960 逐细格','2,138,217','5,683,720','37.62%'],['960 筛选后取 2 × 2 任一有效','1,028,871','1,420,930','72.41%'],['先按 2 × 2 归组原始回波，再求中位数','1,198,796','1,420,930','84.37%']])}
<p>先归组再按来源时刻取最近点、跨时刻求中位数，逐值复现 480 的全部目标。直接按 960 筛选时，231,310 个同帧查询的命中率从 94.25% 降至 75.98%。只比较两种分辨率都命中的 175,600 个查询，深度 MAE 从 5.48 增至 5.78 厘米。</p>
<p><a href="resolution/full_support.md">分辨率核查方法</a>　<a href="resolution/full_support.json">逐时刻计数</a></p></section>
<section id="teacher"><div class="no">07　/　在线蒸馏准备</div><h2>固定投影来源减轻跳变，学生仍保持更低的重投影误差</h2>
{flow(['旧 A 5K · raw077<br>正前 16 个横移位置','已有 ViewCrafter<br>高频残差','固定来源与<br>可见性筛选','相邻位置双向复核<br>暂停写回'],[2])}
<p>沿用上轮单次教师刷新，先逐值复现投影评分。为分离锚点切换影响，每对位置从共同来源中排除自身两端。在保留的 95.09% 双向样本上，误差相对原学生由高 12.52% 收窄至高 3.28%。</p>
{teaching()}
<p>再固定两端各使用 5 个来源。10 对经过锚点的位置中，使用相同来源的误差为 0.860，错开 1 个来源的均值为 1.040。每对分别选来源只用于诊断。</p>
<p><strong>每个位置仅输出一次。</strong> 另取 10 个非锚点作为目标，统一使用 6 个锚点，避免目标自身参与生成。9 对位置的误差为学生 1.039、教师 1.414、投影修正 1.069。投影修正仍高 2.93%，0 对优于学生。实际改动占裁剪区 1.15%，这 10 张和旧方案对应输出逐像素一致。下一步需要在独立轨迹上同时评估纹理收益与三目稳定性。</p>
<p>{links([('fixed_sources','每对固定'),('equal_count','等量对照'),('unique','唯一输出')])}</p></section>
<section id="run"><div class="no">08　/　复核记录</div><h2>两个正式阶段共新增 10,000 步</h2>
{timing()}
<p>RTX 4090。短跑 858 步、635.55 秒 CUDA 时间，另从 5,100 步冷恢复重放 11 步。恢复时 126 个张量和 20 个数组逐项一致，后续损失最大差 1.64 × 10⁻⁷。两段正式训练依次从 5K 和 10K 完整状态继续，10K 与 15K 断点已在云存储校验。无新增教师推理、蒸馏更新或 960 训练。</p>
<p>{links([('run','训练与重置'),('archive','远端归档'),('road','路面'),('crossroad','同源回波'),('mass_tail','遮挡贡献'),('layers','删除分层'),('front_support','旧监督距离'),('visual','三目'),('registration','配准')])}　<a href="README.md">复现说明</a></p></section>
<footer><p class="hint"><strong>免责声明</strong>　本次为单场景单种子验证。几何诊断覆盖选定时刻，删除后没有实拍真值。重复回波、分箱和监督距离能定位偏差，无法独立确定训练因果。二维配准与单时刻横移的教师试验不能代替完整时序、三维占用或闭环驾驶验收。</p></footer>
</main><script src="viewer.js"></script></body></html>"""
(root/'index.html').write_text(page,encoding='utf-8')
