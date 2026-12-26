"""Regenerate the static dark report from the lightweight measurement records only."""
import json,html
from pathlib import Path
root=Path(__file__).resolve().parent
def load(k):return json.loads((root/'records'/(k+'.json')).read_bytes())
r,b,c,v,t,e=map(load,['road','deletion','crossroad','visual','teacher','evidence'])
arms='ABCDE'
labels=dict(A='原路面基线',B='中位数深度',C='隔离直接梯度',D='加入表面覆盖',E='再加自由空间')
def fmt(a,n=3):
    return '—' if a is None else f'{a:.{n}f}'
def pct(a,total):return f'{100*a/total:.1f}%'
def name(n):return n+'　'+labels[n]
def val(a):return fmt(a) if isinstance(a,float) else str(a)
def table(headers,rows):
    body=[]
    for row in rows:
        cls=' class="focus"' if str(row[0]).startswith('D　') else ''
        body.append('<tr'+cls+'>'+''.join('<td>'+val(x)+'</td>' for x in row)+'</tr>')
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers.split('|'))+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
def opts(first):return ''.join('<option'+(' selected' if n==first else '')+'>'+n+'</option>' for n in arms)
def geom(g):
    s=r['groups'][g];d=s['by_method'];count=s['n']
    rows=[]
    for n,m in d.items():
        rows.append([name(n),pct(m['covered'],count),m['accurate'],pct(m['accurate'],count),m['all_high_mae'],
            ' – '.join(map(str,m['near_50'])),' – '.join(map(fmt,m['free'])),m['hole']])
    return f'<p class="hint">共 {count:,} 个固定回波，五组共同覆盖 {s["all_high"]:,} 个</p>'+table('组别|覆盖率 ↑|覆盖且深度准 ↑|占全部回波 ↑|共同深度 MAE ↓|表面贡献达标数 ↑|前方平均贡献 ↓|极低覆盖数 ↓',rows)
def raw():
    rows=[]
    for reg in ['right','front','late']:
        for i,q in r['by_raw'][reg].items():
            rows.append([('正前' if reg=='front' else '右前')+' · raw'+i.zfill(3),q['n']]+[q['by_method'][n]['accurate'] for n in arms])
    return table('留出时刻|回波数|A|B|C|D|E',rows)
def cross(key):
    x=c[key];rows=[]
    for n,u in x['by_method'].items():
        rows.append([name(n),u['covered'],u['both_ok'],' – '.join(map(str,u['near_50'])),u['disagreement_m'],u['p95_m'],*map(lambda a:fmt(a,2),u['rgb_residual'])])
    return f'<p class="hint">固定 {x["n"]} 条同源激光回波，空间差统计限五组双目共同覆盖的 {x["intersection"]} 条</p>'+table('组别|双目覆盖 ↑|双目都准 ↑|双目表面达标 ↑|空间差均值 m ↓|P95 m ↓|原生 RGB 残差 ↓|校色后 ↓',rows)
def delete(key):
    rows=[];q=b['summary'][key]
    for n,d in q['by_method'].items():
        u=r['audit'][n];w=u['summary'][key];h=u['behind'][key]
        rows.append([name(n),d['weak'],d['weak_supported'],d['strong_supported'],f'{h["strong_ok"]} / {h["n"]}',d['largest'],w['strong'],w['other_hits'],f'{w["outside_changed"]} / {w["outside"]}'])
    return f'<p class="hint">车身核心区 {q["core"]:,} 像素，其中 {q["supported"]:,} 个像素有跨时刻路面支持</p>'+table('组别|低覆盖 ↓|支持区低覆盖 ↓|支持区达标 ↑|车后达标 ↑|最大空洞 ↓|错误前遮挡 ↓|误遮其他车 ↓|框外变化 ↓',rows)
def visual(corrected):
    rows=[];a=v['groups']['vehicle'];z=v['visual']['all']
    for n in [k+('+' if corrected else '') for k in arms]+['Omni40']:
        j=v['labels'].index(n);l=j-1
        rows.append([name(n[0]) if n!='Omni40' else 'OmniRe 40K',fmt(z['psnr'][l],2),fmt(z['ssim'][l],4),fmt(z['lpips'][l],4),
         fmt(v['groups']['static']['residual'][j],2),fmt(a['mae'][j],2),fmt(a['residual'][j],2),f'{a["success"][j]} / {a["eligible"]}',a['px'][j],a['p95'][j]])
    return table('组别|PSNR ↑|SSIM ↑|LPIPS ↓|静态残差 ↓|车身色差|车身残差 ↓|配准成功 ↑|偏移 px ↓|P95 px ↓',rows)
def parts():
    rows=[]
    for k,vv in v['groups'].items():
        if k not in ('vehicle','vehicle_FR','vehicle_LF','without_a19','static_FR','static_LF') and not (k.startswith('a') and k[1:].isdigit()):continue
        label={'vehicle_FR':'正前与右前 · 车辆','vehicle_LF':'左前与正前 · 车辆','static_FR':'正前与右前 · 静态','static_LF':'左前与正前 · 静态','without_a19':'剔除 a19','vehicle':'全部车辆'}.get(k,k)
        rows.append([label,vv['samples']]+[fmt(vv['residual'][v['labels'].index(n)],2) for n in ['A+','B+','C+','D+','E+','Omni40']])
    return table('共视 RGB 残差 ↓|单元数|A|B|C|D|E|OmniRe',rows)
def color():
    rows=[]
    for n in arms:
        a=v['appearance'][n]
        def change(z):return ' → '.join(fmt(x,2) for x in z['mean'][-2:])
        j=v['labels'].index(n)
        rows.append([name(n),*[change(a['seam'][k]['abs_effect']) for k in ('R_to_F_sky','F_to_R_sky')],
                    change(a['sky']['mae']),change(a['sky']['residual']),
                    ' → '.join(fmt(x,2) for x in v['groups']['vehicle']['residual'][j:j+2])])
    return table('组别|右前天空接缝 ↓|正前天空接缝 ↓|天空跨机色差|天空残差 ↓|车辆残差 ↓',rows)
def curves():
    sel=t['done']['metrics']['correspondence']['accept'];rows=[]
    for j,title in enumerate(['学生 A','原始教师','逐帧高频','投影完整残差','投影高频残差']):
        rows.append([title,sel['all']['mean'][j],f"{(sel['all']['ratio'][j]-1)*100:+.1f}%",sel['crossfit']['mean'][j],f"{(sel['crossfit']['ratio'][j]-1)*100:+.1f}%"])
    return table('单目空间位置|全 15 对 MAE ↓|相对学生|非锚点 5 对 ↓|相对学生',rows)
def flow(nodes,tint):
    return '<div class="flow">'+'<span class="arr">→</span>'.join('<div class="node'+(' special' if j in tint else '')+'">'+s+'</div>' for j,s in enumerate(nodes))+'</div>'
def analysis():
    rows=[]
    for key in ('A+ to D+','A+ to E+','D+ to E+','D to D+'):
        x=v['differences'][key]
        def diff(z):
            return fmt(z['delta'])+'　['+'，'.join(map(fmt,z['ci']))+']' if z['ci'] else fmt(z['delta'])
        rows.append([key.replace(' to ',' → '),diff(x['visual']['psnr']),diff(x['groups']['vehicle']['residual']),diff(x['groups']['static']['residual'])])
    return table('后者减前者|PSNR|车辆残差|静态残差',rows)
def same():
    rows=[]
    for k in ['AB','BC','BD','AD','DE','AE']:
        a=r['groups']['right']['paired'][k];h=c['inside_both']['pairs'][k]
        rows.append([k[0]+' → '+k[1],a['n'],' → '.join(map(fmt,a['mae'])),a['gain'],a['lost'],h['n'],' → '.join(map(fmt,h['disagreement_m']))])
    return table('配对|右前共同点|Z 误差 m ↓|达标新增|达标流失|双目共同点|空间差 m ↓',rows)
def controls():
    opts1=''.join(f'<option value="road{i:03}">右前删除 · raw{i:03}</option>' for i in [94,69,79,84,194])
    opts2=''.join(f'<option value="camera{i:03}_{k}">{c}颜色 · raw{i:03}</option>' for i in (69,94) for k,c in [(3,'右前'),(1,'正前')])
    return f"""<section id="photos"><div class="no">03　/　定点复核</div><h2>同一时刻，保留与删除 a3</h2>
<div class="plate" id="plate">
<div class="tools"><select id="scene" aria-label="选择画面">{opts1}{opts2}</select>
<label>上排 <select id="ref">{opts('A')}</select></label><label>下排 <select id="test">{opts('D')}</select></label><a id="full" target="_blank">查看五组原图</a></div>
<div class="labels" id="columns"></div><div id="miss" class="note" hidden>本页的抽帧保存在本地媒体目录。可在优云通过 package.py 重新生成。</div>
<div class="legend"><b id="refName"></b></div><canvas width="1440" height="320" id="refImg" class="pic"></canvas>
<div class="legend"><b id="testName"></b></div><canvas width="1440" height="320" id="testImg" class="pic"></canvas>
<p class="hint" id="legend"></p></div></section>"""
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene 065 · 路面几何与三目一致性</title><link rel="stylesheet" href="style.css"><script defer src="viewer.js"></script>
<body><main>
<header><div class="brand">HYPORENDER　/　SCENE 065　·　5K</div><nav><a href="#ground">路面</a><a href="#cross">双目</a><a href="#photos">看图</a><a href="#multi">三目</a><a href="#next">扩展</a><a href="#teacher">蒸馏</a></nav></header>
<h1>先验证 D 的长程路面覆盖，保留 E 作对照</h1>
<p>同一 S1 物理视场与静态路面 RGB 监督，五组各 5,000 步，原生 480 × 320。优先保护可编辑路面。D 的深度与覆盖收益最大，E 的共视空间偏差和部分画质指标更好。下一次只延长步数。</p>
<div class="grid">
<article>右前早段 · 覆盖且深度达标<b class="num">56.8% → 91.3%</b><small>A → D　同一批 4,304 个回波</small></article>
<article>正前与右前 · 双目均达标<b class="num">645 → 732</b><small>A → D　两路同在冲突区的 890 条回波</small></article>
<article>删除 a3 · 右前早段低覆盖<b class="num warn">1,472 → 2,445</b><small>原车身区域共 39,920 像素，新增缺口待查</small></article></div>
{flow(['同步三目与激光<br><small>160 个训练时刻</small>','共享三维高斯<br><small>物理 FOV · 路面 RGB</small>','分组深度监督<br><small>A / B / C / D / E</small>','冻结几何与身份<br><small>保留及删除 a3</small>','留出几何检查<br><small>覆盖 · 深度 · 共视</small>'],[2,4])}
{flow(['同一冻结场景','按物理相机渲染','共享天空方向修正','左前 / 正前 / 右前<br>独立颜色响应','三路 RGB<br><small>拟合时加入图内差分</small>'],[2,3])}
<p class="hint">原始 199 个时刻，整时刻留出 raw004–194 每五帧取一帧，共 39 × 3 张。A、B 沿用原 5K，C、D、E 各自从头训练。种子、采样顺序、学习率、增密日历及阴影切换一致。三项外观改动逐模型单独拟合，仅使用训练图，阻断到几何的梯度。</p>
<section id="ground"><div class="no">01　/　可见表面</div><h2>平均深度和真实表面贡献分开看</h2>
<p>A 是原路面基线。B 在右前冲突区加入中位数深度目标。C 保留 B 对几何的梯度，只从静态不透明度梯度中排除该深度项。D 从 B 加入表面覆盖，E 从 D 加入表面前方自由空间惩罚。C 在 1,115 次有效监督中均切断了直接梯度，早段达标点仍和 B 接近。</p>
<div class="tools">{''.join(f'<button data-view="g{j}" aria-pressed="{str(j==0).lower()}">{label}</button>' for j,label in enumerate(['右前早段','右前后段','正前早段','右前普通路面','右前普通后段','正前普通路面']))}</div>
{''.join('<div id="g'+str(j)+'"'+(' hidden' if j else '')+'>'+geom(g)+'</div>' for j,g in enumerate(('right','late','front','right_control','late_control','front_control')))}
<p class="hint">冲突区为 a3 框内经语义和可见性筛选的静态路面。以同像素最近的独立静态激光回波为参考。覆盖要求 α ≥ 0.5，深度要求 |ΔZ| ≤ 0.15 + 0.025Z 米。极低覆盖为 α &lt; 0.1。深度 MAE 单位为米。普通路面取框外同类安全区域。</p>
<p>D 在早段 4 帧和后段 5 帧的右前达标点均多于 A。早段增益中有 968 / 1,482 来自 raw094。正前达标点由 1,660 降至 1,583，raw069 是首要复核对象。</p>
<p>沿每条射线，将落在深度容差带内的高斯可见贡献相加。表面达标要求贡献至少 0.5。独立评测使用 384 个深度箱，区间两端分别排除和纳入跨界箱。前方贡献越小，视线到达目标前积累的遮挡越少。</p>
<p>D 的右前早段至少有 2,213 个点满足表面贡献要求，超过 A 的上界 130。E 的前方贡献估计更低，D 与 E 的分箱区间重叠。D 的覆盖且深度达标点比 E 多 140 个。</p>
<details><summary>逐时刻的覆盖且深度达标数</summary>{raw()}</details>
<details><summary>损失、分箱与训练核验</summary>
<p>右前 108 个训练时刻共 1,198,796 个目标。D 以 72 个光轴深度箱近似渲染贡献，只奖励整箱处于容差带内的权重。记带内贡献为 S，提前贡献为 F。覆盖损失为 0.05 × mean(max(0, 1 − S / 0.8)²)，E 另加 0.05 × mean(F²)。前 1,000 步线性增加权重。分箱选择不传梯度，B 的连续深度项负责位置调整。完全没有投影的区域没有可用的覆盖梯度。</p>
<p>共享工程短跑 2,012 次更新，含 11 步重放，主阶段 GPU 事件计时 851.53 秒。完整恢复 117 个张量与 20 个数组，最大重放损失差 0.000246，验证 18 张图和下一阶段入口。三次独立正式训练共 15,000 步，GPU 训练事件合计 {e['cuda_s']:.1f} 秒。正式训练未使用工程断点。</p></details></section>
<section id="cross"><div class="no">02　/　共视几何</div><h2>同一回波在两路相机中的位置是否一致</h2>
{cross('inside_both')}
<p>在 890 个固定回波上，D 的双目覆盖数少于 A，但双目同时满足深度与覆盖要求的数量增加 87。E 在五组共同覆盖的 716 条回波上空间差最小。D 和 E 的局部 RGB 残差均高于 A。</p>
<p class="hint">两路各以预测静态深度减该束激光的实测光轴深度，再沿各自像素中心射线变换到世界坐标。两条误差向量之差的长度记为空间差，单位为米。共视的 RGB 残差取同一像素对的预测有符号色差减实拍有符号色差，再按通道取绝对值和均值。</p>
<details><summary>逐对共享样本与所有安全共视路面</summary>{same()}<h3>扩大至两路安全路面交集</h3>{cross('all')}</details>
</section>
{controls()}
<section><div class="no">04　/　编辑保真</div><h2>车辆消失后，独立证据能支持多少路面</h2>
<h3>右前早段 · raw069、079、084、094</h3>{delete('right')}
<p>在车辆归属与实拍车辆语义交集内腐蚀两像素，固定原车身核心区。删除 a3 后，D 相对 A 新增 1,303 个低覆盖像素，恢复 330 个。新增中 3 个落在重复路面支持区。raw094 的近场仍有连续低覆盖斑块，观察到局部模糊。缺少重复回波的区域保留为未知。</p>
<p class="hint">支持区要求来自至少两个训练时刻的路面回波重投影深度一致，两时刻间隔和距目标间隔均至少 5 帧。车后子集还要求实测 a3 回波位于路面前方。最大空洞为帧内低覆盖连通域的最大像素数。错误前遮挡按路面回波前 a3 可见贡献下界 ≥ 0.5 计。框外变化以扩张 7 像素后框外删除前后 RGB 平均变化 &gt; 5 计。</p>
<details><summary>正前与后段对照</summary><h3>正前早段</h3>{delete('front')}<h3>右前后段 · raw119、134、154、174、194</h3>{delete('late')}</details>
<p>右前后段有重复路面证据的 12,163 个位置中，D 通过 7,827，A 通过 1,611。九个右前时刻中仍需关注删除区域边缘。a3 本体在 969 条共视回波中，A 和 D 双目均可见 965 条，双目深度均合格由 522 增至 536。</p></section>
<section id="multi"><div class="no">05　/　三目表现</div><h2>保留自然曝光差，减少图内亮度接缝</h2>
<p>各物理机位使用独立的 3 × 3 颜色矩阵与偏置。三路共享 1° 天空方向网格，以剩余环境透过率控制修正量。同图天空相隔 12 像素的亮度与颜色变化由训练图像的 RGB 差分约束。三项均在冻结后用 480 张训练图拟合，显示阶段只需标定和渲染数据。</p>
{color()}
<p>实拍正前与右前的同方向天空色差为 32.64。D 校色后跨机色差增大，同时相对实拍的残差从 30.63 降到 18.20，右前接缝从 8.50 降到 3.05。只追求跨机色差小会奖励把两路响应压得过近的模型。</p>
<p class="hint">接缝指标在另一机位的标定视场边界两侧各取 3–8 像素的亮度差，减去两侧相距 18 像素的对照，再扣除实拍的同一差分。仅用实拍选择平坦天空，按时刻平均绝对残差。各项亮度和 RGB 误差以 0–255 计。</p>
<h3>三项外观改动接入后</h3>{visual(True)}
<p>相对同样校色的 A，D 的车辆残差增加 0.17，配对区间跨零。静态残差增加 0.55，区间为 [0.33，0.76]。E 的车辆残差为 20.79，低于 D 的 21.30，登记成功数少 1。实拍在 48 个合格单元中配准成功 46 个。</p>
<p class="hint">三目原生图统一缩放并中心裁切到 832 × 480。每个时刻、相邻相机对、目标至少 30 个共同激光点构成一个等权单元，共 54 个车身、73 个静态单元。双向局部配准均值和 P95 是二维偏移，限实拍、十组 S1 和 OmniRe 均成功的 15 个单元。OmniRe 40K 训练覆盖全部 199 个时刻。</p>
<details><summary>查看原生图、相机对、各车与配对区间</summary>{visual(False)}<h3>校色后分组</h3>{parts()}
<h3>10 帧时间块配对重采样 · 95% 区间</h3>{analysis()}<p class="hint">加号代表三项外观修正，差值按后者减前者计算。固定种子重采样 5,000 次。</p></details>
</section>
<section id="next"><div class="no">06　/　扩展条件</div><h2>先延长训练，再单独检验分辨率</h2>
<div class="grid"><article><h3>第一步 · 480 × 320</h3><p>由 D 的 5K 完整状态接续。短跑需覆盖 5,100 步保存、重放至 5,111、评价与恢复入口。先验 10K，在 15K 增密结束前再查一次。6K、9K、12K 的静态不透明度重置前后检查路面是否变薄。</p></article>
<article><h3>第二步 · 960 × 640</h3><p>保持相同步数、场景、采样和几何损失。重投影激光点，重建语义、有效域、路面、阴影缓存，核验重复支持密度。先在 480 的共同物理画布比较，再报 960 原生。测完显存与恢复后再决定是否升级。</p></article>
<article><h3>第三步 · 长程至 35K</h3><p>仅当路面达标、车后支持和共视收益保留，正前与删除区域退化得到解释，长程趋势仍有改善，再扩至 25K、35K。动态点数在 2K 已达 997,952 上限，应先复核分配效率。</p></article></div>
<p class="hint">训练入口目前限制在 10K，队列固定 5K。普通增密截至 14,900 步，路面增密截至 14,950 步，位置学习率衰减至 30K。5K 训练峰值约 11.5 GiB。960 的置信度缓存与正前网格预计增加约 5 GiB，需先测按视图传输的等价性和真实峰值。</p>
<p class="note">D 可作为下一段实验起点。先审查 raw069 正前、raw094 和后段近场空洞，以及 17 / 48 的车身配准成功率。保留 A 的回退入口。35K 规模训练、全分辨率切换和正式蒸馏本轮均未启动。</p></section>
<section id="teacher"><div class="no">07　/　在线蒸馏探索</div><h2>ViewCrafter 首次刷新试验，未写回</h2>
{flow(['冻结 A 5K<br>raw077','16 个横移位置<br>三目共 48 图','正前单目教师<br>50 步 · 1024 × 576','共享深度投影<br>排除车辆与自身','静态缓存预演<br>检查梯度与恢复'],[3])}
{curves()}
<p>相机组从原位向右平移至 2 米。每 3 个位置取一处，共 6 个锚点。保留至少 3 个源位置支持的高频残差，在同一掩码上验证相邻位置双向重投影。投影高频残差的全体误差仍高出学生 12.9%，超过本次探索采用的 10% 容忍度，非锚点对高出 3.8%。</p>
<p>32,227 个候选像素中 19,563 个有图像梯度，车身和选区外非零梯度均为 0。从第 8 项恢复，余下 8 项逐项一致。单次教师采样耗时 {t['receipt']['sampling_seconds']:.1f} 秒，峰值已分配 {t['receipt']['peak_allocated_bytes']/2**30:.2f} GiB。未执行高斯优化器更新。下次先检验不同位置能否使用相同来源的残差，再看独立时刻与三目。</p>
</section>
<footer><nav>{'　'.join('<a href="records/'+k+'.json">'+p+'</a>' for k,p in [('road','路面'),('deletion','删除'),('crossroad','共视'),('visual','图像指标'),('teacher','蒸馏'),('evidence','运行记录'),('figures','图片校验')])}</nav>
<p class="hint">免责声明　仅覆盖 scene-065 单种子 5K 消融。重复路面回波是背景证据，删除后的真实 RGB 未知。局部几何检查覆盖 4 个早段时刻和 5 个后段时刻，未做连续编辑、驾驶闭环或下游感知验收。OmniRe 的同帧拟合仅供参照。单时刻横移探针不能验证视频时序稳定性或训练收益。</p></footer></main></body></html>"""
(root/'index.html').write_text(page.replace('登记成功数','配准成功数'),encoding='utf-8')

