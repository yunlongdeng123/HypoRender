"""Regenerate numeric tables from verified measurements, independent of the HTML presentation."""
from pathlib import Path
import json
B=Path(__file__).resolve().parent
def read(key):return json.loads((B/(key+'.json')).read_bytes())
stages=['L05','L10']
q=[read(k) for k in ['quality_lr','quality_lr_L10']]
g=[read('stage_geometry_'+k) for k in stages]
r=[read('rescue_road_'+k) for k in stages]
w=[read('whole_'+k) for k in stages]
l=[read('overlap_'+k) for k in stages]
sc=[read('scale_trace_'+str(s)) for s in [5000,10000]]
cost=read('records/L10')
u=read('usage_10000')
copy=read('text')
out=[]
def put(s):out.append(s.strip())
def show(v,k=0):
    if v is None:return '—'
    if isinstance(v,(tuple,list)):return ' → '.join(show(x,k) for x in v)
    return f'{v:,.{k}f}'
def table(head,rows):
    width=len(head)
    def line(v):
        assert len(v)==width
        return '| '+' | '.join(map(str,v))+' |'
    put('\n'.join([line(head),line(['---']+['---:']*(width-1)),*[line(row) for row in rows]]))
def sep(i):return ('5K','10K')[i]
put('# Scene-065 · 减小车辆高斯中心的学习率')
put('[逐车图像、配准明细与删车路面](index.html) · [阶段协议](../s1_vehicle_density_20261228/protocol.md) · [训练和恢复核验](records/L10.json)')
put('**'+copy['LEAD']+'**')
put(copy['NEXT'])
put('''## 只改变车辆高斯中心的学习率

```text
三目图像、激光、轨迹 ─→ 同一份初始点、相机采样与训练监督
                                    │
                      ┌─────────────┴─────────────┐
                      ▼                           ▼
             原版初始系数 0.0016           调低至 0.00016
                      │                           │
                      └─────────────┬─────────────┘
                                    ▼
                         各自训练到 5K、10K
                                    ▼
                     原生三目渲染、独立车层、删车
                         │           │          │
                         ▼           ▼          ▼
                     车辆和整图   共视与尺度   路面覆盖
```

原版为已校正世界高度的 S1，使用物理 FOV、静态路面 RGB 和原有深度、颜色与天空处理。保持车辆轨迹优化、静态学习率、训练监督、增密策略、53.05 cm 复制与分裂分界、997,952 个车辆高斯上限不变。原版用 Z 标记，降低学习率用 L 标记。沿用原始指数衰减，终值均为 0.0000016，第 30,000 步到达。变化量是初始系数，后续倍率随步数缩小。实际每步的位移还受 Adam 和约束影响。

原版复用已有轨迹，新组独立训练 10,000 步。逐步核对两组相机、原始时刻、时间扰动和位姿时间戳，无差异。训练仅用 160 时刻 480 张图，分辨率 480×320。留出 raw % 5 = 4 的 39 个时刻，三目共 117 张 960×640 物理图，全部取原生输出。OmniRe-noSMPL 40K 使用全部 597 张图训练，列为全帧拟合参照。''')
put('## 车辆和整图画质')
put('同一画面比较实拍与渲染。按相机投影身份、语义和有效区固定车身区域，480 网格至少 128 像素。裁剪四周留 12 像素，最小 96×96。LPIPS 使用 AlexNet v0.1，车身 PSNR 取 RGB，SSIM-Y 取亮度。15 辆车共 377 组观测。所有箭头均为同一阶段原版 → 调低学习率。')
rows=[]
for i,t in enumerate(q):
    for name,cn in [('actor_mean','车辆等权'),('all','观测等权'),('a17','a17'),('a3','a3'),('a7','a7'),('a9','a9')]:
        x=t['summary'][name]
        rows.append([sep(i)+' '+cn,show(x['crop_lpips']['means'][:2],4),str(x['crop_lpips']['better'])+'/'+str(x['n']),show(x['psnr']['means'][:2],2),show(x['ssim']['means'][:2],4),show(x['crop_lpips']['means'][2],4)])
table(['对象','裁剪 LPIPS ↓','改善数','车身 PSNR ↑ dB','SSIM-Y ↑','OmniRe LPIPS'],rows)
for i,t in enumerate(q):
    z=t['paired']['all']['crop_lpips']
    lo,hi=z['p95_interval']
    put(f"{sep(i)} 逐观测 LPIPS 差值 {z['mean']:+.4f}，按连续 10 个原始时刻分块、配对重采样 5,000 次的 95% 区间为 [{lo:+.4f}, {hi:+.4f}]。")
rows=[]
for i,t in enumerate(w):
    for name,cn in [('all','全部'),('CAM_FRONT_LEFT','左前'),('CAM_FRONT','正前'),('CAM_FRONT_RIGHT','右前')]:
        x=t['summary'][name]
        rows.append([sep(i)+' '+cn,show(x['psnr']['mean'],2),show(x['ssim_y']['mean'],4),show(x['lpips']['mean'],4),str(x['lpips']['lower'])+'/'+str(x['lpips']['n'])])
table(['整图','PSNR ↑ dB','SSIM-Y ↑','LPIPS ↓','LPIPS 改善数'],rows)
put('10K 整图 PSNR 的配对提升为 0.257 dB，时间分块 95% 区间为 [0.184, 0.326] dB。左前整图 LPIPS 由 0.2401 变成 0.2404，主要收益来自正前和右前。仅 a11 的平均裁剪 LPIPS 回退，0.2921 → 0.2939。')
put('## 共视配准与几何')
put('固定时刻 × 相机对 × 车辆为一个样本。54 组的共视点数达到 30，双图均保留 11 px 边界后有 48 组仍达到 30 点。960×640 线性缩放为 832×555，纵向裁至 832×480。灰度平滑后在两个方向搜索 ±8 px 的平移，计算零均值归一化互相关，峰附近以抛物线细化。任一方向搜索触边、峰值低于 0.55、峰突出度低于 0.015 或灰度标准差低于 5 都会拒绝配准。两方向偏移的模长取平均，≤2 px 是成功样本中的一档。均值和 P95 在双方共同成功组上计算。')
put('每束激光要求两个视角都满足累计 α ≥ 0.5，且各自深度误差 ≤ 0.15 m + 2.5% × 参考深度。配准失败仍计入几何分母。独立车辆层保留同一批射线，去掉其他层的遮挡。色差残差为渲染与实拍的跨相机有符号 RGB 差再取绝对误差，范围以 8 位 RGB 为准。')
rows=[]
for i,t in enumerate(g):
    for k,cn in [('all','全部'),('LF','左前和正前'),('FR','正前和右前'),('without_a19','剔除 a19'),('a17','a17'),('a3','a3'),('a7','a7')]:
        x=t['groups'][k]
        rows.append([sep(i)+' '+cn,str(x['eligible']),show(x['success']),show(x['le2']),str(x['rays']),show(x['good']),show(x['solo_good']),show(x['residual'],2)])
table(['对象','合格组','成功','≤2 px','双目束数','合成达标','独立车层达标','色差残差 ↓'],rows)
for i,t in enumerate(g):
    x=t['groups']['all']
    put(copy[stages[i]]+f" 同期共同成功 {x['common']} 组，均值 {show(x['px_mean'],2)} px，P95 {show(x['px_p95'],2)} px。")
a=cost['fourway']
if a['n']:put(f"四组均成功的 {a['n']} 个样本中，按原版 5K、调低 5K、原版 10K、调低 10K 排列，平均偏移依次为 "+'、'.join(show(x,2) for x in a['mean'])+' px。')
put('10K 单独比较的 34 个共同成功组均值下降 0.11 px，四组始终成功的 16 组里，10K 的均值反而增加 0.05 px。最明确的收益是更多样本能可靠匹配，现有证据不支持所有车辆的位置都变得更准。a17 的 raw044、049、054 配准失败涉及多峰歧义或搜索峰触边。')
put('### 10K 的深度改善来自哪一侧')
rows=[]
for actor in ('a17','a3','a7'):
    item=g[1]['groups'][actor]
    for j,cam in enumerate(item['camera']):
        rows.append([actor+(' 正前' if j==0 else ' 右前'),show(cam['n']),show(cam['good']),show(cam['early']),show(cam['late']),show([v*100 for v in cam['signed']],1)])
table(['车辆和机位','样本','单目达标','偏近超差','偏远超差','共同覆盖有符号均差 cm'],rows)
put('a17 右前偏远超差从 332 束降至 87 束，正前达标反而减少 20 束。a3 右前偏远超差减少 380 束，偏近超差增加 95 束。a7 占合成深度达标净增的 781 / 1,153 束，但独立车层达标减少 3 束。单看合成深度增量会高估 a7 自身表面的改善。')
put('## a17 的暗斑与原始点移动')
put('在上一轮固定的两个车外位置和同图车身各取 3×3 个点，间隔 4 px。独立单车 α 反映遮挡，整图 RGB 误差取相同点与实拍的平均绝对差。')
rows=[]
for i,t in enumerate(l):
    for key,cn in [('a17_044_F','正前 044'),('a17_049_R','右前 049')]:
        z=[t['anchors'][k][key] for k in t['order']]
        rows.append([sep(i)+' '+cn,*[show([v[part][field] for v in z],places) for part,field,places in [('blob','alpha',3),('blob','mae',2),('body','alpha',3),('blob','unique',0)]]])
table(['位置','暗斑处 α','完整画面 RGB 误差','同图车身 α','暗斑处贡献高斯数'],rows)
put('10K 的 26 个单车样本中，车外 4–11 px 窄带平均 α 从 0.210 降至 0.142。车身内部累计 α ≥ 0.5 的平均覆盖率也从 91.26% 降至 89.45%。a17 右前 raw049 暗斑处的累计 α 从 1.000 降至 0.007，而同图车身采样保持在 1.000。正前 raw044 车身采样从 1.000 降至 0.872，仍需查验薄弱区域。')
put(copy['MECHANISM'])
rows=[]
for k in ['a17','a3','all']:
    for step in (600,2000,5000):
        z=read('drift_'+str(step))['paired']['actors'][k]
        rows.append([k if k!='all' else '全部',step,show(z['n']),*[show([z[m][t][1] for t in ('A','L05')],2) for m in ['displacement_cm','nearest_cm']]])
table(['车辆','步数','相同原始 ID 数','相对自身种子 P50 cm','至最近同车种子 P50 cm'],rows)
put('600 步为独立工程短跑，2K 和 5K 为正式训练。只看两组仍共同保留的原始 ID。最近种子距离衡量点到初始观测支持的距离，车辆轨迹优化另行处理。')
put('## 高斯资源与初始尺度')
put('两组从 672,078 个车辆高斯出发。达到上限后，5K 到 10K 的车辆 ID 序列与新增 ID 计数保持不变。共视射线上用透射率乘不透明度计算成像贡献。单点 α 大于 5% 仅作为描述性统计。')
rows=[]
for k in ['a17','a3','a7','a9','a11','a19']:
    if k not in u['Z10']['visible']['actors']:continue
    src=[u[x] for x in ('Z10','L10')]
    rows.append([k,*[show([t['end10k']['actors'][k][v] for t in src]) for v in ('n','above5')],*[show([t['visible']['actors'][k][v] for t in src],p) for v,p in [('ever_nonzero',0),('cover90',0),('mean_terms',1),('weighted_cm',2)]]])
table(['10K','总行数','α > 5%','共视射线上有贡献','覆盖 90% 贡献','每束平均项数','最大轴 σ 加权均值 cm'],rows)
put('a17 总量减少 28,004 个，但在相同共视射线上贡献非零的高斯从 32,713 增至 44,274 个，覆盖 90% 贡献所需的高斯数约增至三倍。调低组只有 94 个高斯的单点 α 超过 5%，这些点仅占该组抽样成像贡献的 0.56%。这解释了按 5% 逐点阈值统计与实际可见质量之间的差异。a9 没有进入这组共视射线统计。')
put('沿高斯 ID 追溯到原始点。世界坐标与车体坐标都按三近邻均方根估算初始尺度。用同一批实际成像权重，计算初始世界尺度大于车体系估计两倍的种子及其后代的贡献占比。')
rows=[]
for i,t in enumerate(sc):
    for k in ['a17','a3','a7']:
        z=[t[name]['actors'][k] for name in g[i]['order']]
        rows.append([sep(i)+' '+k,show([100*v['high']['mass'] for v in z],1),*[show([v['all'][m] for v in z],2) for m in ('world_cm','same_actor_world_cm','body_cm','actual_cm')]])
table(['对象','贡献占比 %','世界初始 cm','世界同车初始 cm','车体系重算 cm','实际最大轴 cm'],rows)
put(copy['L10_scale'])
put('### 在冻结 10K 上检查高分辨率梯度')
put('用相同的 100 个训练视角和时间扰动，分别按 480 与 960 宽度计算 RGB 损失的屏幕位置梯度。仅保留置信度 ≥0.55 的高斯，按可见次数取平均，再用固定阈值 0.000085 计数。此处只测梯度，没有新增高斯。')
rows=[]
for key in ['Z10','L10']:
    t=read('screen_'+key)
    for actor in ('all','a17','a3','a7'):
        v=t['actors'][actor]['confidence']
        rows.append([key+' '+actor,show(v['common']),*map(show,v['passed']),show(v['gained']),show(v['lost'])])
table(['对象','共同可见','480 过阈值','960 过阈值','切换后新增','切换后退出'],rows)
put('调低组的 960 梯度能检出 663 个在 480 下未过阈值的高斯，也有 378 个退出。a17 的过阈值数量反而减少。保留高分辨率增密预算与修正初始尺度需要独立验证。')
put('## 删车后的路面完整性')
put('未编辑可见路面使用 890 束激光。a3 原遮挡区域使用 33,607 个固定道路投影格，来自已校正世界高度的重复训练观测。把原版到新组的达标变化拆成覆盖改变带来的净变化，以及双方都有覆盖时的深度净变化。')
rows=[]
for i,t in enumerate(r):
    for key,cn in [('all','遮挡区全部'),('front','正前'),('right','前段右前'),('late','后段右前')]:
        x=t['groups'][key]
        rows.append([sep(i)+' '+cn,show(x['n']),show(x['covered']),show(x['good']),show(x['good_net_coverage']),show(x['good_net_joint_depth']),show([v*100 for v in x['common_mae_m']],2)])
table(['原车遮挡区','投影格','覆盖','达标','覆盖项','深度项','共同覆盖 MAE cm'],rows)
for i,t in enumerate(r):
    visible=g[i]['road']['visible']
    put(f"{sep(i)} 未编辑可见路面达标 {show(visible['good'])} / 890，覆盖 {show(visible['covered'])} / 890。"+copy[stages[i]+'_road'])
put('后段右前多次观测同一处道路，raw154 和 raw194 的相机位置相差约 0.3 mm。两组删车后，丢失覆盖处的深度和 α 在原生子像素上均与独立静态层一致。静态高斯总数由 1,285,175 减至 1,212,145。下一步按相同道路区域追踪局部静态高斯的生成、剪枝和累计贡献，区分点数变化与单点尺度、不透明度变化。')
put('## 训练核验与复现')
rows=[]
for v in sorted(cost['billing'],key=lambda x:x['stage']):
    rows.append([str(v['stage'])+'K',{'formal':'正式训练','replay':'恢复重放','smoke':'工程短跑'}[v['kind']],show(v['updates']),show(v['training_cuda_s'],2)])
table(['截止阶段','用途','更新数','训练 CUDA 秒'],rows)
put(f"正式更新合计 10,000 步。两轮均独立冷恢复后重放 11 步，损失最大绝对差分别为 {read('records/test')['loss_abs']:.3g} 和 {cost['extensions']['max_loss_abs']:.3g}。冷评分别覆盖 18、9 个视图。两次正式导出各 117 张图。冻结梯度对照只测量 100 次固定采样在两种分辨率的反向信号，优化更新为零。")
put('无卡验收首次汇总遇到 Python 3.10 缺少 file_digest，以及 5K 清单没有整图 PSNR 字段。改为流式 SHA-256，并统一从逐图复算结果获取 PSNR。修复后完整核验通过，未追加训练更新。')
put('本轮在切卡前核对历史工程短跑的 23 份副本，按归档路径、文件大小、SSD 与云端 SHA-256 确认一致后，将已关闭的重复文件改为指向云端的链接。正式训练断点不受影响。清单见 [存储核验](storage.json)。')
put('''优云代码目录 `/root/HypoRender/_remote/s1_vehicle_lr_20261228`，实验目录 `/root/autodl-tmp/_wsjob/s1_vehicle_lr_20261228`。断点与归档摘要见 [5K](records/L05.json) 和 [10K](records/L10.json)。图像对照放在实验目录的 `figures/`，本机工作台通过同名目录读取所选图像。Git 只保留代码与轻量记录。

- 5K 使用 `launch.py`、`position_lr.py` 和 `queue.sh`。10K 用 `extend/driver.py low 10000` 从 5K 正式状态重载。工程短跑与重放单列。
- 无卡复核在代码目录执行。hyporender-cpu 环境使用 `stage_geometry.py`、`rescue_road.py`，drivingeditor 环境使用 `eval_lr.py`、`overlap.py`、`whole.py`，阶段参数分别为 `L05`、`L10`。尺度和贡献使用 `scale_trace.py 5000`、`scale_trace.py 10000` 及 `usage.py`。均设单线程、隐藏 CUDA。
- 对比页由 `build.py`、`page.html`、`view.js` 和 `text.json` 生成。协议和说明随代码保存。''')
put('**免责声明**　单场景、单次训练。像素配准反映二维平移，纹理不足也会导致拒绝。初始点和隐藏道路用作观测参照，缺少被遮挡区域的真实删车图像。尺度追溯是相关性分析，改用车体系初始化的实际效果需要独立实验。10K 仍在低分辨率阶段。未执行下游感知、驾驶或扩散。')
(B/'README.md').write_bytes(('\n\n'.join(out)+'\n').encode())
