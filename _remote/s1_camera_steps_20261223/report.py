"""Build the offline report from the released, lightweight evidence."""
import json
from pathlib import Path
A=Path(__file__).resolve().parent
def read(name):
    return json.loads((A/'records'/f'{name}.json').read_bytes())
r=read('review')
routes=r['routes']
labels=['实拍','旧版 5K','S1 35K','OmniRe 40K','物理视场 5K','逐列读出 5K','曝光位姿 5K']
order=[1,5,6,4,2,3,0]
g=r['groups']
c=r['common']
names=['readout','pose']
trial=[read(k+'-summary') for k in names]
def f(x,n=2):
    return f'{x:.{n}f}' if x is not None else '—'
def interval(x):
    return f"{x['delta']:+.2f} ［{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}］"
def table(h,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(k)+'</th>' for k in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(k)+'</td>' for k in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def row(i):
    return [labels[i],f(g['vehicle']['mean'][i]),f(r['actor_equal'][i]),f(g['static']['mean'][i]),f(c['mean'][i]),f(c['p95'][i]),str(c['matched'][i])+'/48']
def visual(i):
    q=r['quality'].get(routes[i],{})
    return [labels[i],f(q.get('lpips'),4),f(q.get('psnr')),f(q.get('ssim'),4),f(g['vehicle']['mae'][i]),f(g['static']['mae'][i])]
def breakdown(key,title):
    a=g.get(key) or r['extra'].get(key) or r['actors'][key]
    return [title,a['n']]+[f(a['mean'][i]) for i in order[:-1]]
def cp(k):
    a=read(k+'-cp')
    return [labels[routes.index(k)],f"{a['n']:,}"]+[f(a[m]['p95']) for m in ['old','forward','reversed','grid']]+[f(a['old']['p99']),f(a['grid']['p99'])]
def box(x,y,w,label,mode=''):
    return f'<rect x="{x}" y="{y}" width="{w}" height="48" rx="9" class="{mode}"/><text x="{x+w/2}" y="{y+30}">{label}</text>'
svg='<svg viewBox="0 0 980 140" role="img" aria-label="固定旧版输入，分别替换正前训练投影，各自独立训练，再用统一物理机位对照"><defs><marker id="end" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#87a2b7"/></marker></defs>'
for line in ['M183 70H208V34H238','M208 70V106H238','M445 34H482','M445 106H482','M642 34H672V70H700','M642 106H672V70']:
    svg+=f'<path fill="none" stroke="#87a2b7" stroke-width="1.7" d="{line}" marker-end="url(#end)"/>'
svg+=box(3,46,180,'旧版 S1 · 三目输入')+box(238,10,207,'只补偿正前逐列读出','a')+box(238,82,207,'只校正正前曝光位姿','b')+box(482,10,160,'独立训练 5K')+box(482,82,160,'独立训练 5K')+box(700,46,277,'物理三目渲染 → 共视点评测')+'</svg>'
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三目一致性 · 正前相机时间校正</title>
<style>
*{box-sizing:border-box}html{color-scheme:dark}body{margin:0;background:#0a111a;color:#e9eff6;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1140px;padding:44px 28px 70px;margin:auto}
h1{font-size:clamp(29px,4.3vw,44px);line-height:1.25;letter-spacing:-.8px;margin:12px 0}h2{margin:0 0 10px;font-size:23px;line-height:1.45}h3{font-size:17px;margin:22px 0 6px}p{margin:8px 0;color:#b6c7da}b,strong{color:#f4f7fa}a,.tag{color:#6addce}a{text-underline-offset:4px}header{padding-bottom:18px}.tag{font-size:12px;letter-spacing:2px;font-weight:650}
section{padding:27px 0;border-top:1px solid #273544}svg{width:100%;min-width:745px;display:block}rect{fill:#152432;stroke:#344c60}.a{fill:#113933;stroke:#2e8378}.b{fill:#2a2948;stroke:#6763a2}text{font-size:16px;text-anchor:middle;fill:#e7f0f9}.scroll{overflow:auto;margin:14px 0;border:1px solid #283746;border-radius:12px;background:#0f1924}
table{border-spacing:0;width:100%;white-space:nowrap}td,th{font-size:14px;padding:10px 13px;border-bottom:1px solid #223240;text-align:right}th{background:#162433;color:#b4cbdc;font-weight:600}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#12202d}tr:last-child td{border:none}tbody tr:hover td{background:#193143}.major tbody tr:nth-child(2){color:#6de5d2}.major tbody tr:nth-child(3){color:#c5bcff}.major tbody tr:nth-child(6){color:#ffda98}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:20px}.card{border-radius:12px;background:#111e2a;border:1px solid #293a4b;padding:18px 20px}.card h3{margin:0 0 7px;color:#6de5d2}.card+.card h3{color:#c5bcff}.small,footer{font-size:13px;color:#9aafc3}select{font:inherit;background:#172635;padding:8px 10px;border-radius:7px;border:1px solid #364f65;color:#e8edf5;max-width:100%}
canvas{width:100%;display:block;margin:9px 0;background:#0e1823;border-radius:7px}.ctrl{display:flex;gap:14px;flex-wrap:wrap;align-items:center}output{font-size:14px;color:#bed2de}summary{cursor:pointer;color:#c6daeb}details{padding:15px 0}footer{padding-top:12px;border-top:1px solid #273544}
@media(max-width:750px){main{padding:23px 15px 45px}.two{grid-template-columns:1fr;gap:12px}td,th{padding:9px;font-size:13px}section{padding:22px 0}.card{padding:14px}h2{font-size:20px}}
</style><main><header><div class="tag">SCENE 065　 /　 原轨三目　 /　 S1 单项对照</div>
<h1>两种时间校正均未缩小车身色差</h1>
<p>保留旧版 5K 配置。与 OmniRe 的差距主要出现在正前和右前同时看到的 a7、a19。下一步优先检查这两辆车的表面颜色与可见性。</p>
<div class="two"><div class="card"><h3>逐列读出补偿　·　不采用</h3><b>训练投影 P95 下降 43%，留出静态色差增加 13.9%。</b><p>车身色差几乎持平。与旧版和实拍共同配准成功的 14 组中，有 12 组偏移增大。</p></div>
<div class="card"><h3>整帧曝光位姿　·　不采用</h3><b>车身色差增加 4.0%，配准偏移变化较小。</b><p>a7 的 19 组平均残差增加 2.71。剔除 a7 后，其他车辆的平均残差仍增加 0.27。</p></div></div></header>
"""
html+=f"""<section><h2>相同样本的三目对照</h2>
<p>39 个时刻 × 3 台物理相机。逐点计算正前减侧前的 RGB 色差，减去实拍的同点色差后取绝对值。每个时刻、相机对和目标组成一个单元，至少 30 个共视点。按 54 个车身单元、73 个静态单元分别等权，另按 8 辆车等权。</p>
<div class="major">{table(['方法','车身残差 ↓','逐车等权 ↓','静态残差 ↓','偏移 px ↓','P95 px ↓','配准成功 ↑'],[row(i) for i in order])}</div>
<p class="small">配准采用双向局部图像搜索。偏移只统计所有方法与实拍共同成功的 {c['n']} 组，覆盖 a11 和 a19。成功数按 48 组可评样本分别计数。色差按 RGB 0–255 计。</p>
<h3>相对旧版 5K 的变化与 95% 区间</h3>
{table(['改动','车身残差','静态残差','配准偏移 px'],[[labels[5+j],interval(v['groups']['vehicle']['residual']),interval(v['groups']['static']['residual']),interval(v['groups']['vehicle']['px'])] for j,v in enumerate(trial)])}
<p class="small">每次仅比较实拍、旧版和一个新版本，两组各有 14 个共同配准成功单元。负数表示误差下降。按 10 个原始时刻分块，配对重采样 5,000 次。</p></section>
<section><h2>差距集中在哪里</h2><p>S1 35K 比 OmniRe 40K 的车身残差高 3.02。正前与右前贡献 +3.46，左前与正前贡献 −0.44。按车拆分，a7 贡献 +1.88，a19 贡献 +1.30，其余 6 辆合计 −0.16。每辆车的贡献等于它的残差差值之和除以全部 54 个单元。</p>"""
head=['分组','单元']+[labels[i] for i in order[:-1]]
html+=table(head,[breakdown(k,title) for k,title in [('vehicle_LF','左前 / 正前 · 车身'),('vehicle_FR','正前 / 右前 · 车身'),('static_LF','左前 / 正前 · 静态'),('static_FR','正前 / 右前 · 静态'),('omit_a19','去掉 a19'),('omit_a7','去掉 a7')]])
html+='<details><summary>查看 8 辆车的单独残差</summary>'+table(head,[breakdown(k,k) for k in sorted(r['actors'],key=lambda x:int(x[1:]))])+'</details>'
def actor(i,k):
    a=g[k+'_FR']
    return [k,labels[i],f(a['front_mae'][i]),f(a['side_mae'][i]),f(a['residual'][i]),f(a['bias'][i]),f(a['centered'][i])]
html+='<h3>正前和右前各自偏离实拍多少</h3>'+table(['车辆','方法','正前 MAE','右前 MAE','跨相机残差','整体色偏','去均值残差'],[actor(i,k) for k in ['a7','a19'] for i in [1,5,6,2,3]])
html+="""<p>a7 在旧版 5K 右前的误差是 41.37，35K 已降到 5.65，跨相机残差仍高于 OmniRe。a19 在 35K 的两路误差均较高。只调整一种相机增益难以同时解释这些现象。</p>
<p class="small">整体色偏取单元内色差误差的通道均值再取绝对值。去均值残差先减去单元均值再计算绝对误差。两项不能直接相加。a7 有 19 组正前与右前共视，a19 有 10 组。</p>
<h3>共视区域在右前图像左缘</h3>
<p>按 480×320 训练画布计算，a7 的 76 个训练共视单元中，投影横坐标中位数的均值距左缘 8.3 像素。a19 的 42 个单元为 22.5 像素。共视点筛选已使用语义与实例信息，边缘位置可以定位问题，筛选后通过率不能证明监督充分。</p>
<p><strong>建议下一项</strong>　先检查右前边缘的有效监督面积、可见高斯数量与投影半径。若可见点稀疏，单独测试边缘车辆的增密条件，保持相机、颜色、损失和训练步数不变。</p></section>
<section><h2>同帧看两台相机</h2>
<div class="ctrl"><label>时刻　<select id="when"></select></label><span id="pair"></span></div>
<div class="two"><div><select id="method" aria-label="左侧方法"></select><canvas width="584" height="192" id="canvas1"></canvas><output id="v1"></output></div>
<div><select id="ref" aria-label="右侧方法"></select><canvas width="584" height="192" id="canvas2"></canvas><output id="v2"></output></div></div>
<p id="tip">raw149 中 a7 的尾部只在右前露出窄条。raw094 中 a19 位于路口，注意车身边缘和后方路面。两图分别采用各自的共视点裁剪。</p>
<p class="small">沿用 4 个历史样本，补充 a7、a19 在正前与右前共视时刻的中位样本。数值只统计目标共视点。</p></section>
<section><h2>保真度与直接色差</h2>"""
html+=table(['方法','LPIPS ↓','PSNR dB ↑','SSIM ↑','车身 RGB MAE','静态 RGB MAE'],[visual(i) for i in order])
html+="""<p>曝光位姿组的 LPIPS 降低 0.00289，95% 区间为 −0.00744 至 −0.00026。逐列组降低 0.00117，区间为 −0.00689 至 +0.00350。直接 RGB MAE 保留相机间真实亮度差，模糊也会让该值变小。</p></section>
<section><h2>每组只改一处</h2><div class="scroll">"""+svg+"""</div>
<p>在旧版正前训练 RGB 上反向采样预测图，采用原稀疏深度近邻，12 至 18 像素间逐渐减弱平移补偿，越界处保留旧值。逐列组保持原整帧位姿，按从右到左的读出次序，以扫描中点为零，补偿约 44.17 毫秒内的自车平移与转动。曝光组只使用整帧位姿差。</p>
<p>保留原畸变、光栅化、车辆运动、深度与掩码监督、两侧相机及评测路径。两次训练均从旧版初始化开始，用相同的 480 张训练图，5,000 个采样条目逐项相同。每组先训练 2,000 步，再继续 3,000 步，第 4,000 步开启阴影。</p><h3>训练集激光投影检查 · 像素</h3>"""
html+=table(['正前投影','点数','旧 P95','正向 P95','反向 P95','实际网格 P95','旧 P99','网格 P99'],[cp(k) for k in names])
html+="""<p class="small">激光点检查采用固定世界点，正反方向均要求相机深度超过 1 米，因此两组样本数相差 1 个。正式留出评测使用相同共视点。物理图从 480×320 双线性缩放至 832×555，裁取纵向第 38 至 517 行，按 832×480 全画布评分。</p>
<h3>执行与复核</h3>"""
def receipt(k):
    d=read(k+'-audit')
    s=read(k+'-result')['run']['smoke']
    return [labels[routes.index(k)],d['smoke_updates'],f(s['cuda'],1),f"{s['max_drift']:.6f}",d['formal_updates'],f(d['formal_cuda']/60,1),f(d['peak_mib']/1024,2),d['files']]
html+=table(['独立组','工程步数','短跑秒数','重放最大损失差','正式步数','训练分钟','峰值 GiB','归档文件'],[receipt(k) for k in names])
html+="""<p class="small">两组分别在 RTX 4090 上运行。每组第 600 步完整恢复，重放 11 步，验证阴影阶段、18 张预览和 a9 删除。表中短跑时长不含重放，正式时长为训练 CUDA 事件。每组 2K、5K 断点及元数据保留在优云，云端副本已按字节数和 SHA-256 校验。</p>
<p><a href="records/review.json">汇总指标</a>　<a href="records/joint.json">逐单元记录</a>　<a href="records/gaps.json">与 OmniRe 的差距</a>　<a href="records/support.json">训练点位置</a>　<a href="records/readout-result.json">逐列组回执</a>　<a href="records/pose-result.json">位姿组回执</a></p></section>
<footer><b>免责声明</b>　单场景、单种子。旧版 5K 使用已核验的历史预测，原训练设备为 RTX 4080 SUPER。S1 以 480×320 训练，留出 39 个时刻共 117 张图，OmniRe-noSMPL 40K 以 960×640 拟合全部 597 张，包含这 117 张。横向结果描述同一批图像上的差距，无法分离训练预算和泛化能力。局部配准为二维指标，样本交集偏向少数车辆。此轮只测试正前训练 RGB 的两种独立补偿，未评估三维表面真值、感知或闭环驾驶。</footer></main>
<script>const samples="""+json.dumps(r['samples'])+', labels='+json.dumps(labels)+""";
const $=s=>document.getElementById(s),state=document.body.dataset;
samples.forEach((s,i)=>$('when').add(new Option('raw'+String(s.raw).padStart(3,'0')+'　'+s.actor,i)));
for(let i of [0,1,5,6,4,2,3])for(let id of ['method','ref'])$(id).add(new Option(labels[i],i));
$('method').value=2;$('ref').value=3;$('when').value=4;
let seq=0;
function refresh(){
 const turn=++seq,index=+$('when').value,s=samples[index],a=+$('method').value,b=+$('ref').value;
 const img=new Image();state.status='waiting';state.active='';
 $('pair').textContent=(s.pair==='LF'?'左前 / 正前':'正前 / 右前')+'　'+s.samples+' 个共视点';
 img.onload=()=>{if(turn!==seq)return;
 [a,b].forEach((k,i)=>{const c=$('canvas'+(i+1));c.getContext('2d').drawImage(img,0,k*192,584,192,0,0,584,192);$('v'+(i+1)).textContent='车身残差 '+s.residual[k].toFixed(2)});
 state.status='ready';state.active=index+'/'+a};
 img.onerror=()=>{if(turn===seq)$('tip').textContent='请在本地报告中查看抽帧，仓库仅保留指标。'};
 img.src='figures/'+s.file;
}
for(const id of ['when','method','ref'])$(id).onchange=refresh;refresh();
</script></html>"""
(A/'index.html').write_text(html,encoding='utf-8')

