"""Generate an offline report from the verified experiment receipts."""
from pathlib import Path
import json
A=Path(__file__).resolve().parent
def load(name):return json.loads((A/'records'/(name+'.json')).read_bytes())
pair=load('pair');four=load('four');res=load('result')['run'];support=load('support_pair')
def table(headers,rows):
    return '<div class="chart"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def controls(k,d):
    return '<div class="bar">'+''.join(f'<button data-item="{k}" value="{v}">{s}</button>' for v,s in d)+'</div>'
def both(x,n=3):
    return ' → '.join(f'{i:.{n}f}' for i in x[-2:])
def flow(stages):
    return '<div class="flow">'+'<i>→</i>'.join(f'<div>{s}<span>{t}</span></div>' for s,t in stages)+'</div>'
def metrics(g):
    a=pair['groups'][g]
    px=a.get('px',{})
    return [a['units'],both(a['mae']['mean']),both(a['residual']['mean']),
        ' → '.join(str(i) for i in px.get('matched',[])[1:])+' / '+str(px['eligible']) if px else '—',
        both(px['mean']) if px.get('mean') else '—']
def lines():
    out=[]
    for n,key in [('左前','CAM_FRONT_LEFT'),('正前','CAM_FRONT'),('右前','CAM_FRONT_RIGHT'),('三目','all')]:
        v=pair['visual'][key]
        out.append([n,both(v['psnr']['mean'],3),both(v['ssim']['mean'],4),both(v['lpips']['mean'],4),both(v['psnr']['ci'],3).replace(' → ',' 至 ')])
    return out
def details():
    return [[f"{a['raw']:03} · "+{1:'正前',3:'右前'}[a['k']],a['n'],a['strong'],b['strong'],both([x['road_depth']['mean'] for x in (a,b)])] for a,b in zip(four['rows']['road'],four['rows']['visibility'])]
def static_rows():
    rows=[]
    for group,name in [('four','四时刻'),('late','右前晚段')]:
        for section,kind,layer in [('confirmed','复核路面','static'),('behind','删车后方','delete')]:
            d=support['summary'][group][section]
            rows.append([name+' · '+kind,d['n']]+[both([d[layer][k][col] for k in ['road','visibility']],0) for col in ['strong_ok','early','late','weak']])
    return rows
doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene-065 · 车辆误遮挡与单卡教师</title><link rel="stylesheet" href="style.css"><main>
<header><div class="kicker">SCENE-065　/　S1　/　5,000 STEPS</div>
<h1>路面误遮挡减少，车身深度一致性退步</h1>
<p><strong>保留物理 FOV ＋静态路面 RGB 基线。</strong>本轮只增加车辆误遮挡损失。原轨右前画质提高，但删车后暴露的道路更靠前，a3 共视车身的双路测距合格率下降。暂不将此版本用于 35K。</p>
<nav><a href="#car">遮挡与车辆</a><a href="#support">静态道路</a><a href="#all">三目留出集</a><a href="#vc">单卡教师</a><a href="#record">复现</a></nav></header>
<div class="stats"><div><label>四时刻强误遮挡 ↓</label><b>145 → 33</b><small>6,295 个已测可见路面点</small></div>
<div><label>双路测距均合格 ↑</label><b>522 → 441</b><small>969 个 a3 共视激光点</small></div><div><label>右前 PSNR ↑</label><b>+0.320 dB</b><small>39 个留出时刻</small></div></div>
{flow([('两侧训练视图','路面 RGB 与激光首回波'),('可见性筛选','车框远端早于路面'),('物理 FOV 渲染','新增车辆可见权重惩罚'),('独立训练 5K','共视、删车与留出评测')])}
<p class="tiny">全页数字按“原路面基线 → 增加遮挡约束”排列。两组沿用 S1 同一套 160 个训练时刻、原始标定与已知轨迹。新增监督取 320 张侧视的 338,328 条候选射线，正前不加。两组 5,000 次相机与时刻抽样完全一致。</p>
<h2 id="car">01　a3 车身与可见路面</h2>
<p>只在实测路面深度超过对应车框最远端且留有容差时，惩罚该车的合成可见权重平方。沿用原动态不透明度权重，静态与环境的直接梯度沿用旧路径。训练中其他动态层和位姿仍参与合成。</p>
{table(['留出点指标','路面基线','增加约束'],[
['四时刻 · 车前强误遮挡','145 / 6,295','33 / 6,295'],['右前晚段 · 车前强误遮挡','2,636 / 12,881','307 / 12,881'],['两路均能看到 a3','965 / 969','964 / 969'],['两路光轴深度同时合格','522 / 969','441 / 969'],['共同 964 点 · 正前深度 MAE','0.222 m','0.183 m'],['共同 964 点 · 右前深度 MAE','0.330 m','0.326 m'],['两路有符号深度误差之差绝对值','0.157 m','0.200 m'],['四时刻 · 其他车辆实测点强误挡','0 / 9,438','9 / 9,438']])}
<p>原先合格的点中有 155 个丢失，另有 74 个新增合格。丢失点中 144 个在右前预测偏远。共同 964 点上，把深度容差放宽至 1.5 倍时，合格数变为 773 → 810。误差尾部缩短与常用容差内合格率下降同时发生。</p>
<details><summary>逐时刻查看路面误遮挡</summary>{table(['时刻 · 相机','实测点','原强误挡','新强误挡','合成深度 MAE（米）'],details())}</details>
<h3>原轨与同步删车对照</h3>
{controls('frame',[(i,f'raw{i:03}') for i in (69,79,84,94,134)])}{controls('cam',[(0,'正前'),(1,'右前')])}{controls('mode',[(1,'原轨渲染'),(3,'遮挡标记'),(5,'删除 a3')])}
<div id="road" class="cards"></div><p id="err" hidden>精选对照图位于本机报告的 figures 目录。仓库版仅含指标、代码与图片摘要。</p>
<p class="tiny">青色为实测可见路面，橙色和红色分别表示 a3 在路面前的可见权重下界达到 0.1 和 0.5。黄绿色标记共视车身。实拍只提供删车前参照。raw134 只做右前诊断。</p>
<h2 id="support">02　误遮挡消失后，路面是否回到正确深度</h2>
<p>右前晚段原有 2,636 个强误挡点中，2,334 个降到阈值以下，另有 5 个新误挡。消退的 2,334 点中，合成深度平均误差从 6.01 m 降到 1.89 m，只有 6 个进入测距容差。静态层在其中 2,147 个点仍偏近。</p>
{table(['区域','点数','深度与权重均合格','偏近','偏远','权重 < 0.1'],static_rows())}
<p class="tiny">复核路面由留出激光和两个以上训练时刻的道路回波共同确认。删车后方使用原车体实测点背后的多时刻道路估计。光轴深度容差为 0.15 m ＋ 2.5% × 参考深度。支撑合格还要求权重 ≥ 0.5。偏近和偏远仅统计权重 ≥ 0.1 的点。</p>
<p>17 个视图中删除后的 a3 贡献均为零，其他车辆的入场掩码未变。四时刻删除后目标框外有明显颜色变化的像素由 2,634 增至 2,718，共 1,082,086 个。静态路面深度偏差比全局补点更值得优先检查。</p>
<div class="notice"><p><strong>下一项只测定向分裂。</strong>右前晚段残余 307 个强误挡点中，299 个点的 a3 光学厚度有一半以上来自投影中心在车身内、最长轴标准差 ≥ 20 cm 的高斯。四时刻为 18 / 33。用训练射线定位反复越过车身轮廓的高斯，先在原路面基线上单独测试，保留车体覆盖、删车与同点深度检查。</p></div>
<h2 id="all">03　三目原轨留出集</h2>
{table(['相机','PSNR ↑','SSIM ↑','LPIPS ↓','PSNR 差值 95% 区间'],lines())}
<p>三目 LPIPS 变化为 −0.0061，配对区间为 −0.0084 至 −0.0039。三目 PSNR 差值区间包含零。右前的 PSNR 改善最明确。</p>
{table(['分组','单元','共视 RGB MAE','相对实拍色差残差','配准成功','共同配准均值 px'],[[label,*metrics(key)] for key,label in [('vehicle','车辆'),('vehicle_LF','左前与正前'),('vehicle_FR','正前与右前'),('without_a19','剔除 a19'),('a3','a3'),('static','静态')]])}
<p>车辆按观测单元平均时，相对实拍色差残差下降 0.443，95% 区间为 −0.930 至 +0.025。八辆车各占相同权重时为 22.413 → 22.683。两版共同成功的 17 个单元中，二维配准偏移 P95 为 6.230 → 6.310 px。a3 仅一个单元配准成功，优先参考上面的共视激光结果。</p>
<details><summary>八辆车分别查看</summary>{table(['车辆','单元','RGB MAE','色差残差','成功','偏移 px'],[[i,*metrics(i)] for i in pair['actor_equal']['residual']['actors']])}</details>
<p class="tiny">39 个时刻 × 3 机位。原生 480×320 缩放裁切至 832×480。每个时刻、相邻相机对和对象组成一个单元，至少 30 条共视射线。残差先扣除实拍同点的有符号色差，再对通道取绝对值均值。配对区间按连续 10 个原始时刻分块重采样 5,000 次。</p>
<h2 id="vc">04　ViewCrafter 单卡工程验证</h2>
{flow([('冻结 5K 学生','raw077 · 右移 0 至 2 m'),('正前 RGB 教师','16 帧 · 1024×576'),('静态区域筛选','侧视深度、车辆、SSIM'),('独立计算梯度','静态球谐外观 · 0 次更新')])}
<p>在单张 RTX 4090 上顺序加载学生和教师。输入为本次遮挡版的正前渲染，使用公开 <a href="https://github.com/Drexubery/ViewCrafter#-models">ViewCrafter-16</a>，无实拍输入。50 步采样 82.01 秒，含加载校验全程 126.01 秒，峰值分配 17.44 GiB、预留 19.24 GiB。</p>
{controls('vc',[(i,f'右移 {i*2/3:.2f} m') for i in range(4)])}<div id="teacher" class="cards"></div>
<p class="tiny">绿色为可用于工程测试的静态区，红色为排除的车辆及边缘。教师画面中灯杆和远处纹理更清晰，左侧横穿车辆的颜色和轮廓发生了明显变化。</p>
{table(['相邻横移位置 · 静态 RGB MAE ↓','学生','教师','改善对数'],[['所有有效静态共视点','1.235','2.913','0 / 15'],['两端均通过筛选','0.725','1.519','0 / 15']])}
<p>从 2,073,600 个像素中筛出 221,620 个有侧视深度支持的静态像素，加入师生灰度 SSIM ≥ 0.65 后剩 165,194 个，占 7.97%。第 9 个位置的 9,941 个像素用于真实梯度验证，冷启动重渲染像素差为零，静态球谐两组梯度均非零，未调用优化器。</p>
<p>参考 <a href="https://arxiv.org/html/2412.01717v2#S4.SS1">DriveX 的周期刷新思路</a>，工程接口预设完成 35K 后首次生成目标，之后每 3K 刷新。缓存已验证合成两代刷新与恢复，正式消费要求完整学生快照和三目审核。本轮 5K 输出只进入预览缓存。</p>
<h2 id="record">05　工程记录</h2>
<p>工程试跑共 {res['smoke']['updates']:,} 次更新，CUDA 训练计时 {res['smoke']['cuda']:.1f} 秒，恢复重放另计 {res['smoke']['replay_cuda']:.1f} 秒。正式 5K 训练计时 {res['formal_cuda']:.1f} 秒。完整断点保留在优云，2K 与 5K 已完成云存储回读校验。</p>
<p><a href="README.md">复现说明</a>　<a href="records/four.json">遮挡</a>　<a href="records/pair.json">三目评测</a>　<a href="records/support_pair.json">道路支撑</a>　<a href="records/width.json">尺度归因</a>　<a href="records/gradient.json">梯度</a>　<a href="records/result.json">训练回执</a></p>
<p class="foot"><b>免责声明</b>　本轮为单场景单种子实验。39 时刻留出图像，位姿和标定沿用已知轨迹。道路样本按视图内测点汇总，删车后方没有同位姿实拍真值。尺度归因基于 a3 独立投影。教师验证仅覆盖固定时刻正前空间横移，沿用学生几何，未验证三目教师一致性、连续时间稳定性或驾驶效果。35K 入口仅通过 CPU 检查，未启动扩训或真实在线蒸馏。</p>
</main><script src="viewer.js"></script></html>"""
(A/'index.html').write_text(doc,encoding='utf-8')
