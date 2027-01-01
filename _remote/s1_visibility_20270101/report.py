"""Generate a single offline, shareable page from small signed-off receipts."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
read=lambda n:json.loads((H/n).read_bytes())
v=read('evidence.json')
S=v['screens']
M=S['limited']['metrics']
actors=v['actors']; c=v['coverage']; t=c['total']
assert len(actors)==14 and v['cpu']['train_views']==597 and v['replay_identical']
def pct(q):return '—' if q is None else f'{100*q:.2f}%'
def table(keys,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{i}</th>' for i in keys.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(cell)+'</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def pair(a,key):
    x=[a['scores'][tag][key] for tag in ('control','limited')]
    if None in x:return '—'
    return f'{100*x[0]:.2f} → {100*x[1]:.2f}'
def gain(k):
    m=M[k]
    return f"{-100*m['delta']/m['baseline']:.1f}%"
def card(key,caption):
    m=M[key]
    return f'<div class="card">{caption}<strong>↓ {gain(key)}</strong><samp>{pct(m["baseline"])} → {pct(m["candidate"])}　·　{m["n"]} 辆</samp></div>'
def entry(k,name):
    m=M.get(k,v['more'].get(k))
    lo,hi=m['ci95']
    return [name,pct(m['baseline']),pct(m['candidate']),f"{m['delta']*100:+.3f}",f'{100*lo:+.3f} 至 {100*hi:+.3f}',f"{m['improved']} / {m['n']}"]
stat=table('逐车等权|对照|候选|变化〔百分点〕|95% 配对区间|改善车辆',[entry(*r) for r in [
    ('exterior','轮廓外背景占用 ↓'),('ray','近处回波前遮挡 ↓'),('ray_outside9','远处回波前遮挡 ↓'),('old','横移后原区域占用 ↓'),
    ('arrive','横移后目标区覆盖 ↑'),('blocked','横移后错误遮挡 ↓'),('core','车身中心覆盖 ↑'),('rim','车身边缘覆盖 ↑'),('full','完整车身覆盖 ↑')]])
vehicles=table('车辆|检查画面|轮廓外占用 ↓|近处回波前遮挡 ↓|车身边缘覆盖 ↑|横移后原区占用 ↓',
    [[k,len(a['views']),*[pair(a,metric) for metric in ['exterior','ray','rim','old']]] for k,a in sorted(actors.items(),key=lambda p:int(p[0][1:]))])
abl=[]
for arm,tag in [('control','对照'),('direct','当前回波'),('depth','加多帧重投影'),('unified','加光流轮廓'),('silhouette','加轮廓容差和局部背景'),('guard_only','仅增强边缘正监督'),('guarded','统一增强正监督与约束'),('limited','候选 · 只限制冲突更新'),('thin','候选加稀释透射试验')]:
    r=S['limited' if arm=='control' else arm]['metrics']
    abl.append([tag,*[pct(r[k]['baseline' if arm=='control' else 'candidate']) for k in ['exterior','ray','rim','old']]])
ablation=table('独立车辆试验|轮廓外占用 ↓|回波前遮挡 ↓|边缘覆盖 ↑|横移后原区占用 ↓',abl)
rows=[]
for a in v['cases']:
    k=a['k'];n=a['n'];q=a['values'];frame=a['i']
    h=c['cameras'][k]['examples'][f'{frame:03}_{k}.npz']
    rows.append([('左前' if k==1 else '右前')+f" {frame} · "+a['name'],f"{n} / {a['unique']}",f"{n-h[0]} / {n}",pct(q['control']['mean']),pct(q['limited']['mean']),pct(q['thin']['mean']),f"{q['limited']['majority']} / {n}"])
cases=table('旧灰斑坐标|像素 / 网格|证据覆盖|对照占用|候选占用|稀释试验|候选占用 ≥ 50%',rows)
raw=table('相机|疑似遮挡网格|当前回波通过|落在保守深度范围|范围占比',[[cam,q['all'],q['all_direct'],q['all_inside_bin'],pct(q['all_inside_bin']/q['all'])] for cam,q in zip(['正前','左前','右前','汇总'],[a['totals'] for a in c['cameras']]+[t])])
training=table('训练网格|当前回波|多帧深度|时序轮廓|局部轮廓|合计',[[name,*map(lambda x:f'{x:,}',a[1:]),f'{sum(a):,}'] for name,a in zip(['正前 · 原始光学','左前','右前'],v['cpu']['counts'])])
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>动态高斯可见性约束 · 场景 065</title>
<style>
*{box-sizing:border-box}body{background:#0c1119;color:#ecf1fa;font:15px/1.72 'Segoe UI','Microsoft YaHei',sans-serif;margin:0}main{max-width:1130px;padding:44px 28px;margin:auto}h1{font-size:clamp(28px,4vw,42px);line-height:1.3;margin:13px 0}h2{margin:38px 0 11px;font-size:21px;border-top:1px solid #2c3a4c;padding-top:20px}p{color:#bccbdd;margin:9px 0 15px}b,strong,header{color:#6ee1cc}header{letter-spacing:1px;font-size:13px}.cards,.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0}.card,.flow div{border-radius:10px;background:#151f2c;padding:16px 19px;border:1px solid #29394b}strong{display:block;font-size:30px;line-height:1.5}small,samp{font:13px/1.6 'Segoe UI','Microsoft YaHei',sans-serif;color:#b6c8d8}.flow{grid-template-columns:1fr auto 1.12fr auto 1.12fr auto 1fr;align-items:stretch;gap:9px}.flow div{padding:15px 12px;text-align:center}.flow b{display:block}.flow i{color:#7397af;font-style:normal;align-self:center;font-size:20px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:9px 12px;border-bottom:1px solid #233142;text-align:right}th{background:#1a2737;color:#acbfd0}td:first-child,th:first-child{text-align:left}tr:hover{background:#152731}aside{border-left:3px solid #ecb36c;color:#f5d5a9;background:#1d1d21;padding:13px 20px;margin:16px 0}.method{font-family:Consolas,monospace;color:#a6d9f9;overflow-wrap:anywhere}footer{color:#9cb0c5;font-size:13px;overflow-wrap:anywhere}details{margin-top:16px}summary{cursor:pointer;color:#6ee1cc}a{color:#97caff}@media(max-width:760px){main{padding:22px 15px}.cards,.flow{grid-template-columns:1fr}.flow i{text-align:center;transform:rotate(90deg)}h2{font-size:19px}td,th{padding:8px}.card{padding:12px 16px}}
</style><main><header>场景 065　/　重建机制研究　·　20K 冻结</header>
<h1>动态高斯可见性约束</h1>
<p>冷启动几何试验中，14 辆车的轮廓外占用均下降。当前候选保留为独立训练选项，暂缓全场景重训。</p>
<div class="cards">"""+card('exterior','轮廓外背景占用')+card('ray','近处回波前遮挡')+card('old','横移后原区域占用')+"""</div>
<aside>原灰斑位置仍有高覆盖。a17 的边缘覆盖下降 3.80 个百分点，是本轮最大的单车边缘损失。</aside>
<h2>从可见证据到形状更新</h2>
<div class="flow" role="img" aria-label="相机和激光观测经过证据融合与透射计算后，仅调整车辆高斯形状">
<div><b>传感器输入</b><small>车辆轮廓 · 激光深度<br>相邻帧 · 相机标定</small></div><i>→</i>
<div><b>可见背景证据</b><small>逐列曝光重投影<br>深度、颜色与遮挡检查</small></div><i>→</i>
<div><b>分深度计算遮挡</b><small>回波前动态贡献<br>无深度时限制可见轮廓</small></div><i>→</i>
<div><b>边缘冲突保护</b><small>仅调整车辆高斯<br>尺度和不透明度</small></div></div>
<p>每条射线只选一级证据。当前回波由相邻时刻复核。缺回波时，把前后两次观测投到当前相机，检验两侧深度、颜色和本帧遮挡。只有视觉证据时，为动态混合保留余量。超出车身越近，约束越弱。车辆标签、无效视野和身份冲突不会新增排斥梯度。</p>
<p class="method">z_safe = floor_bins(z_hit − 0.25 m − 0.015 z_hit)　·　A_front = Σ [zᵢ &lt; z_safe] Tᵢ αᵢ</p>
<p>21 个深度界限覆盖 0.8 至 80 米。辅助渲染在一次动态投影中累积各深度之前的贡献。对超过容许值的部分使用带稳定项的负对数透射损失。四级证据权重依次为 1、0.5、0.12、0.06，视觉轮廓的容许贡献为 20% 和 50%。没有合格证据的未知区域保留原状态。</p>
<p>车身完整区域和边缘的正监督权重为 0.7 和 0.3。当某个高斯需要收缩、同时支撑覆盖不足 98% 的边缘时，最多抵消与边缘梯度相冲突的收缩分量。静态背景、位姿、颜色和原增密统计沿用原来的梯度。</p>
<h2>冷启动对照</h2><p>14 辆共同建模车辆，每车最多 2,048 个实测种子。各组固定种子、顺序与 24 张拟合图，独立优化尺度和不透明度 144 步。另用 90 个车次画面做检查，逐车避开检查时刻及前后各两帧。三相机正式底座仍使用全部 597 张图。</p>
"""+stat+"""<p>轮廓外占用按车身外 9 格内的背景语义区域统计。1 格对应原生渲染的 2 × 2 像素。激光遮挡按回波前的连续不透明度统计。横移 0.75 米，采用原有碰撞与同步检查。区间由 10,000 次逐车配对重采样计算，空缺按无有效配对处理。</p>
<h2>原始异常坐标</h2>"""+cases+"""<p>在旧渲染中固定灰斑坐标，再从独立车辆试验中读取同位置占用。仅稀释辅助通道的不透明度也未消除两处高覆盖。黑车 a3 的近处回波前占用由 98.65% 降至 58.24%，仍有较大残余。</p>
<h2>组件对照</h2>"""+ablation+"""<p>统一加强边缘正监督会增加部分车辆的外扩。保留冲突限制方案，每次只削弱与边缘保护方向相反的梯度，最多降至零。稀释试验把辅助不透明度除以 16，再对损失进行同倍补偿。</p>
<h2>逐车变化</h2><p>单位为百分比，左侧为对照，右侧为候选。</p>"""+vehicles+"""
<h2>冻结 20K 的证据覆盖</h2>"""+raw+"""<p>以上按校正后物理相机和预先记录的疑似遮挡位置统计。最后两列使用旧渲染的混合深度估计候选范围。右前相机占多数，应分相机判断。以下直接读取训练网格，正前训练图使用原始光学坐标。</p>"""+training
page+='<h2>验证与复现</h2><p>三相机 597 张训练标签逐张匹配，新增排斥像素与已标注车身交集为零。所有冷启动对照独立重放，逐车记录和筛查结果完全一致。</p>'
if (H/'gpu_check.json').is_file():
    gpu=read('gpu_check.json')
    assert gpu['manifest']==v['cpu']['manifest'] and gpu['code']==v['cpu']['code'] and gpu['updates']==0
    page+='<p>真实训练渲染器用新初始化在四个观测上执行前向和反向，覆盖分辨率切换前后。优化器更新 0 次。</p>'
    page+=table('相机 / 帧|RGB 宽度|约束网格|不透明度梯度范数|尺度梯度范数|其他参数梯度数',[[['正前','左前','右前'][r['cam']]+' / '+str(r['raw']),r['rgb'],r['targets'],*[f'{x:.6g}' for x in r['norms']],r['outside_shape_gradients']] for r in gpu['rows']])
page+='<footer>20K SHA-256　'+v['cpu']['frozen']+'<br>证据清单 SHA-256　'+v['cpu']['manifest']+'<br>完整指标见 <a href="evidence.json">实验记录</a>　·　<a href="README.md">复现步骤</a></footer>'
page+='<p><b>免责声明</b>　以上改善来自独立几何试验。检查窗口参与了方案迭代，区间用于描述本场景差异。证据覆盖率不能解释为修复率。完整场景的 RGB、LPIPS、删除与横移画质仍需联合训练验证。</p></main></html>'
(H/'report.html').write_bytes((page+'\n').encode())
