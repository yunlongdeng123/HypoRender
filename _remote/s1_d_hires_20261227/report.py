"""Build the report from frozen receipts. Media are resolved only in the local review copy."""
from pathlib import Path
import json,html
A=Path(__file__).resolve().parent
def read(k):return json.loads((A/'records'/(k+'.json')).read_bytes())
def txt(x):return html.escape(str(x))
def fmt(arr,d=3):return ' → '.join(f'{x:.{d}f}' for x in arr)
def ci(q,d=3):
    a,b=q.get('ci95',q.get('ci'))
    return f'[{a:+.{d}f}, {b:+.{d}f}]'
def table(cols,rows):
    return '<div class="scroller"><table><thead><tr>'+''.join(f'<th>{txt(x)}</th>' for x in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{txt(x)}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def stat(label,q,d=3):
    a,b=q['mean']
    return [label,q['n'],f'{a:.{d}f}',f'{b:.{d}f}',f'{b-a:+.{d}f}',ci(q,d)]
headers=['指标','样本','D15','H15','H − D','95% 配对区间']
hi=read('hires_color')['summary']
native=read('native_15')['summary']
lo=read('H15/visual')
m=read('readout')
road=read('H15/paired')
t=read('H15/training')
s=read('seam960')['summary']
z=read('depth_score')
reveal=read('hires_reveal')['summary']
common=read('shared_error')
g=m['groups']
f=hi['all']
rec=read('H15/figures')
assert len(rec)==14 and t['steps_paired']==5000
assert read('archive')['archives']['15k']['checkpoint']['sha256']==t['trial']['sha256']==m['checkpoints'][1]
assert [t[k]['sha256'] for k in ('control','trial')]==m['checkpoints']==read('hires_color')['checkpoints']
assert f['psnr']['higher']==109 and g['vehicle']['success']==[47,32,31] and common['pooled']['closer_but_worse']==187
decision=dict(parent=t['trial']['parent_sha256'],candidate=t['trial']['sha256'],control=t['control']['sha256'],
 high_resolution_candidate='H15',retain_control='D15',promote_default=False,steps_added=5000,engineering_updates=t['gate']['updates'],
 training_changes=['RGB sampling at 960 x 640, including added road RGB and routed gradients','Exclude out-of-sensor subpixels'],
 gains=['paired held-out PSNR, Y-SSIM, edges and vehicle RGB residual','right camera recovery in a3 reveal'],
 open=['front camera sky seam','two-camera simultaneous depth and frontal reveal','resolution-dependent learned appearance'],
 next='Keep native 960 rendering and compare 960-only with a matched 480/960 RGB mixture on a separate D10 fork. Keep all other terms fixed.',
 distillation_updates=0)
(A/'decision.json').write_text(json.dumps(decision,indent=1,ensure_ascii=False)+'\n')
def flow():
    blocks=[(8,12,163,46,'原始三目 RGB'),(8,92,163,46,'D 10K 共享状态'),(218,12,184,46,'960 × 640 光度损失'),(218,92,184,46,'480 × 320 几何与编辑'),(454,51,148,48,'共享高斯更新'),(655,51,151,48,'H15 冻结场景'),(856,12,164,46,'三路物理相机'),(856,92,164,46,'天空与独立响应'),(655,164,151,44,'原 D15 同口径'),(856,164,164,44,'三目与编辑评测')]
    arrows=['M171 35 H216','M171 115 H216','M186 115 V44 H216','M402 35 H428 V65 H452','M402 115 H428 V87 H452','M602 75 H653','M806 75 H830 V35 H854','M938 58 V90','M938 138 V162','M806 186 H854']
    return '<div class="scroller"><svg class="flow" viewBox="0 0 1030 220" role="img" aria-label="高分训练和配对评测流程"><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#7999bc"/></marker></defs>'+''.join(f'<path class="edge" d="{p}"/>' for p in arrows)+''.join(f'<rect class="{("focus" if i in [2,5,9] else "")}" x="{x}" y="{y}" width="{w}" height="{h}"/><text x="{x+w/2}" y="{y+h/2}">{k}</text>' for i,(x,y,w,h,k) in enumerate(blocks))+'</svg></div>'
def section(i,key,name,body):
    return f'<section id="{key}"><h2><span class="key">{i:02d}</span>{name}</h2>{body}</section>'
def p(x):return '<p>'+x+'</p>'
def more(label,x):return '<details><summary>'+label+'</summary>'+x+'</details>'
def card(title,value,note,pos=True):
    return f'<article><span>{title}</span><strong class="{("pos" if pos else "neg")}">{value}</strong><span>{note}</span></article>'
cam={'CAM_FRONT_LEFT':'左前','CAM_FRONT':'正前','CAM_FRONT_RIGHT':'右前'}
regions={'front':'正前 · 前段','right':'右前 · 前段','late':'右前 · 后段'}
fig={'native094_1':'094　正前 · 路口与近车','native079_3':'079　右前 · 信号灯与天空','native079_2':'079　左前 · 路侧细节','native049_1':'049　正前 · 车身轮廓','native119_3':'119　右前 · 路面标线','native194_3':'194　右前 · a3 近景'}
for i in (69,79,84):fig[f'front{i:03}']=f'{i:03}　正前 · 删除 a3 后的深度'
for i in (69,79,84,94,194):fig[f'road{i:03}']=f'{i:03}　右前 · 删除 a3 后的覆盖'
assert {k+'.png' for k in fig}=={r['file'] for r in rec}
select=''.join(f'<option value="{k}">{v}</option>' for k,v in fig.items())
out=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene-065 · 960 分辨率配对实验</title><link rel="stylesheet" href="style.css"></head><body>
<header><div class="tip">SCENE 065　 /　 S1　 /　 10K → 15K</div>
<h1>高分辨率改善了车身边界，正前天空接缝加重</h1>
<p>同一 D 10K 断点，两组各训练 5,000 步。D15 沿用 480 × 320，H15 把 RGB 监督提高到 960 × 640。三目共 39 个留出时刻，117 张图。</p>
<div class="stats">''',
card('原生 960 · PSNR','+0.77 dB','117 张中 109 张提高'),
card('车辆共视色差残差','20.54 → 19.18','54 个车辆共视样本'),
card('同束空间差 · 米','0.431 → 0.415','两组均覆盖的 882 束'),
card('双目深度同时达标','699 → 690','固定 890 束，少 9 束',False),
'''</div><nav><a href="#gallery">图像对照</a><a href="#quality">画质</a><a href="#readout">输出分辨率</a><a href="#geometry">几何</a><a href="#edit">删车</a><a href="#views">三目与接缝</a><a href="#method">方法</a></nav></header><main>''']
out.append(section(1,'gallery','同一时刻，同一相机',f"""
<div class="tools"><select id="sample" aria-label="相机和时刻">{select}</select><button id="zoom">放大 3 倍</button><button data-frame="native079_3">右前天空</button><button data-frame="front079">正前删车</button><button data-frame="road194">右前删车</button><a id="full" class="link" target="_blank" rel="noopener">原图</a></div>
<div class="cols" id="cols"></div><canvas id="view" aria-label="实拍与重建对照"></canvas><p id="missing" hidden>精选图在本机报告的 figures/H15 目录。仓库版保留指标及校验记录。</p><p class="sub" id="note"></p>
<p>观察 raw094 正前，H15 的交通灯横杆周围杂纹减少。左侧过街行人在两组中均未清晰重建。raw079 右前的远处白车和树冠仍模糊，raw194 删车后近处仍有低覆盖区域。</p>"""))
items=[('PSNR ↑ · dB','psnr',3),('亮度 SSIM ↑','ssim_y',4),('LPIPS ↓','lpips',5),('实拍强边缘梯度误差 ↓','edge_err',3),('车身边界梯度误差 ↓','border_err',3),('高频残差 ↓','hf_err',3),('高频幅度 / 实拍','hf_ratio',3)]
crows=[[name,*[fmt(hi[c][key]['mean'],d) for key,d in [('psnr',2),('ssim_y',4),('lpips',4),('edge_err',2)]]] for c,name in cam.items()]
out.append(section(2,'quality','三路 PSNR 均提高，右前 LPIPS 未改善',
p('主表使用 960 × 640 原生物理渲染和实拍，分别应用两组冻结后的相机响应及共享天空校正。正前和两侧都获得更低的强边缘误差。LPIPS 平均下降 0.00323，分块区间包含零。')+
table(headers,[stat(a,f[k],d) for a,k,d in items]+[stat('小车 RGB 误差 ↓',f['small']['mae']),stat('小车梯度误差 ↓',f['small']['grad_err'])])+
table(['D15 → H15','PSNR ↑','亮度 SSIM ↑','LPIPS ↓','强边缘误差 ↓'],crows)+
p('实拍梯度最高的 10% 像素定义强边缘。边缘误差下降，但相对实拍的高频幅度从 53.3% 降到 45.3%，纹理仍偏平滑。44 个小车投影覆盖 33 个时刻，其中正前 39 个、左前 5 个。')+
more('展开校色前的 960 对照',table(headers,[stat('PSNR ↑',native['all']['psnr']),stat('亮度 SSIM ↑',native['all']['ssim_y'],4),stat('LPIPS ↓',f['lpips_raw'],5),stat('强边缘梯度误差 ↓',native['all']['edge_err'])]))))
out.append(section(3,'readout','切换渲染分辨率会改变排名',
p('同样比较 480 输出时，直接在小画布光栅化，D15 领先。先按 960 光栅化再以 2 × 2 平均缩图，H15 领先。区间按每行的同一参考图计算。')+
table(headers,[stat('960 原图',f['psnr'])]+[stat(n,m['resolution']['all'][k]) for k,n in [('direct','直接渲染 480'),('even','960 偶数像素 → 480'),('pooled','960 均值缩图 → 480'),('matched_pool','实拍与预测同时均值缩图')]])+
p('表中均为有效像素 PSNR。前两种 960 转 480 的预测使用同一份原 480 实拍作为参照。最后一行连实拍一起缩图。即使 H15 缩图后相对同路径 D15 领先，26.10 dB 仍低于直接用 D15 的 26.43 dB。建议按实际输出尺寸选择模型。')+
p('历史 480 评测另将图像缩放裁切到 832 × 480。该口径下 PSNR 从 27.005 降到 26.129 dB，LPIPS 从 0.1907 升至 0.2119。')))
def depth_row(title,q,a,b):
    u,v=q['by_method'].values()
    return [title,q['n'],fmt([u[a],v[a]],0),q['intersection'],fmt([u[b],v[b]],4)]
cross=z['primary']['static']['inside_both']
out.append(section(4,'geometry','两路误差更接近，离实测表面仍有偏差',
p('以同一束激光为参考，把正前和右前各自的光轴深度误差沿世界射线展开，再计算两条误差向量之差。H15 的空间差缩小 1.56 厘米，但这 882 束上两相机各自误差向量长度的平均值从 0.450 增至 0.460 米。')+
table(['960 路面','固定分母','达标 D → H','共同覆盖','共同覆盖误差 · 米'],[depth_row(regions[k],v,'accurate','joint_mae_m') for k,v in z['primary']['static']['groups'].items()]+[depth_row(label,q,'both_ok','disagreement_m') for label,q in [('双目静态层',cross),('双目合成图',z['primary']['visible']['inside_both']),('双目静态层 · 另一取整方式',z['sensitivity']['static']['inside_both'])]])+
p('静态层双目空间差 P95 从 1.341 降至 1.322 米。两路误差相互靠近的 509 束中，187 束对实测的平均误差反而增大。双目达标新增 9 束，流失 18 束。去掉 raw079 后，空间差改善只剩 0.29 厘米。')+
table(['时刻','共视束','同时达标','空间差 · 米'],[[f'raw{int(k):03}',q['n'],fmt([b['both_ok'] for b in q['by_method'].values()],0),fmt([b['disagreement_m'] for b in q['by_method'].values()],4)] for k,q in z['primary']['static']['cross_by_raw'].items()])+
p('光轴深度达标要求 α ≥ 0.5 且绝对误差 ≤ 0.15 + 0.025Z 米。单目误差按共同覆盖统计，双目同时达标数使用固定分母。主分析用去畸变连续坐标最近像素，敏感性分析按光栅中心取整。')+
more('展开直接 480 渲染的同口径复核',table(['路面','固定分母','达标 D → H','交集','光轴误差 · 米'],[[regions[k],q['n'],fmt([q['before']['accurate'],q['after']['accurate']],0),q['pair']['n'],fmt(q['pair']['mae'],4)] for k,q in road['road'].items() if k in regions])+p('480 的 890 束同时达标 677 → 684。两组共同覆盖 885 束的空间差 0.475 → 0.453 米。此前 0.438 米采用四组共同覆盖的 837 束。'))))
def edits():
    out=[]
    for name,group in [('960 聚合','native960'),('直接 480','direct480')]:
        for label,r in regions.items():
            q=reveal[group][label];a,b=q['by_method'].values()
            out.append([name+' · '+r,q['supported'],fmt([a['high_supported'],b['high_supported']],0),fmt([a['strong_supported'],b['strong_supported']],0),fmt([a['joint_mae_m'],b['joint_mae_m']],4),fmt([a['weak'],b['weak']],0)])
    return out
out.append(section(5,'edit','删除 a3 后，右前两段改善，正前结果随画布变化',
p('右前后段五个时刻的 960 结果均改善。正前达标格减少 11 个，偏近格减少 20 个，偏远格增加 31 个。正前已有覆盖，主要问题是背景深度。')+
table(['区域','路面支持','α ≥ 0.5','深度达标','交集误差 · 米','核心区 α < 0.1'],edits())+
p('a3 为右侧黑色轿车。按 480 车身内区的跨时刻重复回波确定路面支持。960 使用 2 × 2 平均透射率和不透明度加权深度。最后一列覆盖整个车身内区，在有路面支持的子集里，聚合后极低覆盖均为 0。')+
table(['960 细像素','正前','右前前段','右前后段'],[[x,*[fmt([r[k]*100 for r in reveal['native960'][j]['by_method'].values()],2)+' %' for j in regions]] for x,k in [('深度达标率','fine_hit_rate'),('覆盖率','fine_coverage')]])))
def mv(names):
    result=[]
    for k,title in names:
        u=g[k]
        result.append([title,u['n'],fmt(u['mae'][1:],2),fmt(u['residual']['mean'],2),ci(u['residual'],2),
          (fmt(u['success'][1:],0)+' / '+str(u['eligible'])) if u['eligible'] else '—',u['common'] if u['eligible'] else '—',
          fmt(u['shift'][1:],2) if u['shift'] else '—',fmt(u['p95'][1:],2) if u['p95'] else '—'])
    return table(['群组','样本','RGB MAE','相对实拍残差','残差差值区间','配准成功','交集','偏移 px','P95 px'],result)
out.append(section(6,'views','车辆共视色差更接近实拍，天空亮度仍有接缝',
p('三路 960 图和同尺寸实拍统一映射到 832 × 480。使用相同曝光、运动补偿与可见激光点。每个时刻、相机对、目标组成一个样本，先在样本内平均，再对样本等权。配准为二维双向局部偏移，均值和 P95 限于实拍与两模型均成功的样本。')+
mv([('vehicle','全部车辆'),('vehicle_FR','正前 / 右前车辆'),('vehicle_LF','左前 / 正前车辆'),('without_a19','剔除 a19'),('static','静态'),('static_FR','正前 / 右前静态'),('static_LF','左前 / 正前静态')])+
more('逐车配准与色差',mv([(k,k) for k in g if k.startswith('a')]))+
p('实拍静态跨相机 RGB MAE 为 15.31。模型原始色差从 5.72 增到 5.88，减去实拍有符号色差后的残差反而从 12.33 降到 11.75。只看色差绝对值会把这项改善判成退步。')+
p('旧 480 渲染路径下，车辆配准成功 33 → 35 / 48，共同 30 个样本的偏移 2.91 → 2.71 px。与 960 路径分别统计。OmniRe 40K 在旧画布同一组图上，车辆残差为 15.59，配准成功 39 / 48。该模型训练包含全部 199 个时刻。')+
'<h3>正前与右前视场边界</h3>'+
table(['图内位置','时刻','校色前 D → H','校色后 D → H','校色后差值区间'],[[label,x['color']['n'],fmt(x['raw_seam']['mean'],2),fmt(x['color']['mean'],2),ci(x['color'],2)] for k,label in [('front','正前图 · 右前共视边界'),('right','右前图 · 正前共视边界')] for x in [s[k]]])+
p('在同一幅 960 图内，比较天空边界与左右相距 36 像素的对照带，扣除实拍的亮度变化。沿用 480 的固定天空行，每格取四个细像素。数值越小越好。H15 的两路接缝在校色前已加重，校色后各有 27 / 39 个时刻仍高于 D15。')))
out.append(section(7,'method','实验控制与下一步',
flow()+p('两组共享物理 FOV 光栅化、路面 RGB、右前中位深度与表面覆盖。H15 仅提高 RGB 训练网格，监督图从 1920 × 1280 传感器图生成。左前剔除每帧 421 个越界细像素。深度、表面、身份、编辑和阴影沿用 480。高低分的屏幕梯度合并，增密半径与可见性按 480 计算。')+
p('三目 597 张物理相机图在原采样位置逐像素复现 480 版本。三项校色在各自模型冻结后，以 160 个训练时刻的 480 观测拟合，按世界方向应用于两个画布。仅 39 个留出时刻参与评分。')+
table(['相机','正式步数','训练时刻','路面补充格次','表面监督点次'],[[c,t['cameras'][k]['updates'],t['cameras'][k]['raw'],f"{t['cameras'][k]['road']:,}",f"{t['cameras'][k]['surface']:,}"] for k,c in cam.items()])+
table(['阶段','新增更新','CUDA 秒','峰值 GiB','静态高斯数'],[[label,q['updates'],f"{q['cuda_s']:.1f}",f"{q['peak_mib']/1024:.2f}",f"{q['static']:,}"] for label,q in [('D15 历史对照',t['control']),('H15 短跑',t['gate']['primary']),('H15 恢复重放',t['gate']['replay']),('H15 正式',t['trial'])]])+
p('完整状态回读比对通过。10,100 步恢复后重放 11 步，损失最大差 2.38 × 10⁻⁷。正式更新的相机、时刻、时间平移、路面及表面目标计数逐步匹配。H15 的训练 CUDA 用时比 D15 多 51.7%。')+
p('<b>建议继续高分辨率研究，保留 D15 作为 480 对照。</b> 下一次从 D 10K 分叉，只改变 RGB 的尺度采样，对比全 960 和两种分辨率混合监督。优先核对双目同时达标、正前删车区与天空接缝。暂不将 H15 直接定为 35K 或在线蒸馏的唯一底座。')+
'<div class="wrap"><a href="README.md">复现说明</a><a href="plan.md">实验方案</a><a href="records/H15/training.json">训练记录</a><a href="records/hires_color.json">960 画质</a><a href="records/readout.json">成像与配准</a><a href="records/seam960.json">亮度接缝</a><a href="records/depth_score.json">同束几何</a><a href="records/shared_error.json">误差分解</a><a href="records/hires_reveal.json">删车覆盖</a><a href="records/H15/paired.json">480 几何</a><a href="records/H15/visual.json">480 画质</a><a href="records/archive.json">归档摘要</a></div>'))
out.append('<footer><p><b>免责声明</b>　单场景、单种子。区间按连续 10 个原始时刻分块配对抽样 5,000 次，体现本段时间变动。双目静态路面仅覆盖四个时刻。删车后没有实拍真值，四个细像素共享同一个粗网格路面参考。未评估检测、跟踪、闭环驾驶或在线蒸馏收益。</p></footer></main><script src="viewer.js"></script></body></html>')
(A/'index.html').write_text(''.join(out))

