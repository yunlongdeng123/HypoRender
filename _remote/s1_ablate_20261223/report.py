"""Build an offline report from checked, small records. Figures are a separate local export."""
from pathlib import Path
import json,html,hashlib
A=Path(__file__).resolve().parent
REC=A/'records'
def load(stem):
    return json.loads((REC/(stem+'.json')).read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(head,rows):
    top=''.join('<th scope="col">'+x+'</th>' for x in head)
    body=''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+top+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def v(x,k=2):return f'{x:.{k}f}' if x is not None else '—'
def ci(x,k=2):
    return '［'+'，'.join(v(z,k) for z in x['ci'])+'］' if x['ci'] else '—'
def delta(x,k=2):
    return f'{x["delta"]:+.{k}f}'
def span(x,lower=True):
    return '<b class="'+('good' if lower else 'bad')+'">'+x+'</b>'
def section(n,title,anchor):
    return f'<section id="{anchor}"><h2><i>{n:02}</i>{title}</h2>'
def link(f,title):
    assert (REC/(f+'.json')).exists()
    return f'<a href="records/{f}.json">{title}</a>'
def pct(n,d):return f'{100*n/d:.1f}%'
arms=['fov','camera','clock','prior']
keys=['legacy']+arms
title={'real':'实拍','legacy':'旧版 5K','fov':'物理视场','camera':'正前畸变','clock':'车辆平移','prior':'最近深度','combined':'上轮组合','swap':'仅回切视场'}
rev=load('review')
dec=load('decision')
routes=rev['routes']
assert routes==['real',*keys,'combined','swap']
metrics={k:load(k+'-pred') for k in arms}
runs={k:load(k+'-result') for k in arms}
assert len({x['run']['draws'] for x in runs.values()})==1
for key,result in runs.items():
    assert result['run']['evaluation']['views']==117 and result['run']['training_updates']==5000
    assert result['run']['smoke']['cuda']>=600 and result['run']['sha256']==result['release']['checkpoint']
    assert result['run']['hardware']['build']==load(key+'-preflight')['build']
    assert sha(REC/(key+'-pred.json'))==result['scores']['pred']
    assert load(key+'-stop')['State']=='Stopped' and load(key+'-stop')['Boot']==result['release']['boot']
swap=load('fov-swap')
metrics.update(legacy=metrics['fov'],swap=swap,real=metrics['fov'])
g=rev['groups']
equal=rev['main']
def idx(k):return {'real':0,'legacy':1}.get(k,2)
def res(k,label,field='residual'):
    return v(metrics[k]['groups'][label][field]['mean'][idx(k)])
def qual(k,field,camera='all'):
    return metrics[k]['visual'][camera][field]['mean'][idx(k)-1]
def image_row(k):
    if k=='combined':
        a=rev['combined']
        return [title[k],v(a['lpips'],4),v(a['psnr']),v(a['ssim'],4),v(g['vehicle']['residual'][-2]),v(g['static']['residual'][-2]),str(rev['all']['matched'][-2])+'/48','各项一起改']
    x=metrics[k]['groups']['vehicle']['px']
    return [title[k],v(qual(k,'lpips'),4),v(qual(k,'psnr')),v(qual(k,'ssim'),4),res(k,'vehicle'),res(k,'static'),str(x['matched'][idx(k)])+'/48',dec['short'][k]]
def mean(k,z):
    return v(metrics[k]['actor_equal'][z]['mean'][idx(k)])
def main_row(i,k):
    n=equal['matched'][i]
    return [title[k],f'{n}/48',pct(n,48),v(equal['mean'][i],3),v(equal['p95'][i],3)]
def probe(k):
    z=metrics[k]['groups']['vehicle']['px']
    return [title[k],z['common'],v(z['mean'][1],3),v(z['mean'][2],3),delta(z,3),ci(z,3),v(z['p95'][1]),v(z['p95'][2])]
def exposure(k):
    i=routes.index(k)
    return [title[k]]+[v(g[region][typ][i]) for region,typ in [('static','residual'),('static','bias'),('static','centered'),('static_FR','front'),('static_FR','side'),('static_FR','centered')]]
def budget(k):
    e=runs[k]['run']
    s=e['smoke']
    return [title[k],s['updates'],v(s['cuda'],1),v(s['replay_cuda'],1),f"{s['max_drift']:.2e}",e['training_updates'],v(e['formal_cuda'],1),v(max(e['first']['peak'],e['second']['peak'])/1024,2),f"{e['second']['points'][0]:,}"]
def refs(k):
    return [title[k],link(k+'-pred','留出评分'),link(k+'-preflight','算子测试'),link(k+'-result','训练与归档'),link(k+'-stop','GPU 关机')]
def elapsed(k):
    return runs[k]['release']['checked_at']
fig=rev['samples']
options=''.join(f'<option value="{j}">{title[k]}</option>' for j,k in enumerate(routes))
buttons=''.join(f"""<button type="button" data-id="{i}">raw{z['raw']:03d} · {z['actor']}</button>""" for i,z in enumerate(fig))
actors=sorted(metrics['fov']['actor_equal']['residual']['actors'],key=lambda x:int(x[1:]))
cost=sum(r['run']['formal_cuda'] for r in runs.values())
smoke=sum(r['run']['smoke']['cuda'] for r in runs.values())
replay=sum(r['run']['smoke']['replay_cuda'] for r in runs.values())
assert all(len(z['residual'])==len(routes) for z in fig)
head='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene 065 · S1 单项替换实验</title>
<style>
:root{color-scheme:dark;--dark:#0a1018;--fg:#e8eef6;--muted:#a6b5c5;--line:#273647;--card:#111c29;--green:#61dfbe;--red:#ffab84;--blue:#90c6ff}
*{box-sizing:border-box}body{margin:0;background:var(--dark);font:16px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;color:var(--fg);font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:34px 42px 66px}header,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}header{border-bottom:1px solid var(--line);padding-bottom:15px}header span,.small,.note,footer,p,figcaption{color:var(--muted)}header span,.small,.note,footer,figcaption{font-size:14px}header strong{color:var(--green);letter-spacing:.1em;font-size:13px}h1{font-size:clamp(30px,4vw,46px);line-height:1.34;margin:36px 0 12px;letter-spacing:-.03em}h2{font-size:clamp(21px,3vw,27px);margin:0 0 17px;line-height:1.42}h2 i{font-size:15px;font-style:normal;color:var(--green);margin-right:16px;letter-spacing:.1em}h3{font-size:17px;margin:20px 0 10px}b,strong{color:var(--fg)}p{margin:9px 0 13px}p.lead{font-size:18px;max-width:990px;line-height:1.75}.card b{font-size:clamp(22px,2.4vw,30px);font-weight:620;margin-top:6px}.good{color:var(--green)!important}.bad{color:var(--red)!important}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:25px 0}.card{background:var(--card);padding:20px;border-radius:11px;border:1px solid var(--line)}.card span,.card b{display:block}.card span{font-size:14px;color:var(--muted)}section{margin-top:35px;padding-top:29px;border-top:1px solid var(--line)}
a{color:var(--blue);text-decoration:none}a:hover,summary:hover{text-decoration:underline}nav{justify-content:flex-start;gap:12px 23px;font-size:14px}table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:right;padding:10px 12px;white-space:nowrap;border-bottom:1px solid var(--line)}th{color:var(--muted);font-size:14px;font-weight:500;background:#13202e}td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#152130}.scroll{overflow:auto;max-width:100%;border-radius:8px}select,button{background:#152333;border:1px solid #32455d;color:var(--fg);font:inherit;font-size:14px;padding:7px 12px;border-radius:7px;cursor:pointer}button[aria-pressed=true]{background:#163533;color:var(--green);border-color:#418779}button:focus-visible,select:focus-visible{outline:2px solid var(--blue)}.buttons{display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 12px}.flow{display:grid;grid-template-columns:1fr 25px 1fr 25px 1fr 25px 1fr;gap:4px;align-items:stretch;margin:18px 0}.flow div{padding:15px 8px;display:flex;flex-direction:column;text-align:center;justify-content:center;background:#111f2d;border:1px solid #263c50;border-radius:9px;font-size:14px;color:var(--muted)}.flow b{font-size:16px}.flow em{font-size:21px;font-style:normal;align-self:center;text-align:center;color:var(--green)}.flow div:nth-child(3){border-color:#367669;background:#102827}
details{margin-top:14px;border:1px solid var(--line);border-radius:10px;padding:14px 16px;background:#0d1621}summary{cursor:pointer;color:var(--blue);font-size:15px}details[open] summary{margin-bottom:12px}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:18px}.twocol>*{min-width:0}.callout{border-left:3px solid var(--green);padding:7px 0 7px 16px;margin-top:15px}figure{margin:0}.shot{aspect-ratio:584/192;overflow:hidden;border-radius:6px;background:var(--card);margin:4px 0 12px}.shot img{width:100%;display:block}figure label,.side{display:grid;grid-template-columns:1fr 1fr;text-align:center;gap:5px;color:var(--muted);font-size:13px}figure h3{color:var(--fg);margin:7px 0}.choice{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:14px 0}.featured td{color:var(--green);background:#102624}.mono{font-family:Consolas,monospace}footer{border-top:1px solid var(--line);padding-top:22px;margin-top:32px}code{overflow-wrap:anywhere}
@media(max-width:760px){main{padding:20px 15px 38px}.cards,.twocol,.flow{grid-template-columns:1fr;gap:8px}.flow em{transform:rotate(90deg);line-height:22px}.flow div{padding:10px}.card{padding:14px 16px}.card b{font-size:25px;margin-top:0}h1{margin-top:20px}p.lead{font-size:16px}th,td{padding:8px;font-size:14px}section{margin-top:23px;padding-top:22px}details{padding:10px}.scroll td:first-child,.scroll th:first-child{position:sticky;left:0;background:#112031}.shot{margin-bottom:6px}.buttons{gap:5px}button{padding:6px 9px}}
.status{display:grid;grid-template-columns:8em 1fr;gap:18px;padding:13px 0;border-bottom:1px solid var(--line);color:var(--muted)}.status b{color:var(--fg)}.status strong{font-size:15px}.orient{display:flex;justify-content:space-between;color:var(--muted);font-size:14px}.selected{color:var(--green)}.stamp{display:flex;align-items:center;gap:7px;flex-wrap:wrap;min-height:41px;margin-top:8px}.stamp small{color:var(--muted);margin-left:auto}.stamp strong{font-size:15px}.pictures{margin:12px auto 0}.flow span{line-height:1.5;margin:4px}.scroll td:last-child{padding-right:15px}.scroll td:first-child{font-weight:600}tr td.ink{color:var(--green)}.scroll table{min-width:530px}summary{line-height:1.8}section p{max-width:1000px}.legend{font-size:14px}.callout{color:#cddbe7}#images .twocol{gap:0 20px}.shots img{image-rendering:auto}nav a{white-space:nowrap}select{max-width:100%}code{font-size:.93em}section p a{white-space:nowrap}.formula{font-family:Consolas,monospace;color:var(--blue)}.files a{margin-right:10px}footer b{margin-right:10px}.scroll tbody tr:last-child td{border-bottom:none}@media(max-width:760px){.status{grid-template-columns:1fr;gap:3px}#images .twocol{row-gap:4px}.stamp{min-height:28px}.buttons button{flex-grow:1}}@media(min-width:761px) and (max-width:990px){main{padding:25px 20px}.flow b{font-size:14px}.card{padding:14px}.card b{font-size:21px}}</style>
<body><main><header><strong>H Y P O R E N D E R</strong><span>Waymo · Scene 065　/　三前视　/　5,000 步</span></header>'''
body=f"""
<h1>{dec['title']}</h1>
<p class="lead">{dec['intro']}</p>
<div class="cards">
<div class="card"><span>留出 LPIPS ↓　旧版 → 物理视场</span><b class="good">0.3126 → 0.2996</b><span>117 张里有 84 张改善</span></div>
<div class="card"><span>旧版和物理视场组共同配准偏移 ↓</span><b class="good">2.87 → 2.14 px</b><span>14 个共同成功样本全部改善</span></div>
<div class="card"><span>静态色差残差 ↓</span><b class="bad">9.18 → 14.70</b><span>主要来自正前与右前的整体色偏</span></div>
</div>
<nav><a href="#scores">取舍</a><a href="#method">实验设计</a><a href="#raster">光栅化</a><a href="#pair">跨视角</a><a href="#images">同帧对照</a><a href="#check">复核与成本</a></nav>
{section(1,'同一起点，四次独立替换','scores')}
{table(['5K 方案','LPIPS ↓','PSNR ↑','SSIM ↑','车身残差 ↓','静态残差 ↓','配准成功','处理'],[image_row(k) for k in keys+['combined']])}
<p class="note">图像指标按 39 个留出时刻的 117 张图等权计算。PSNR 单位为 dB，残差按 8 位 RGB 通道计算。上轮组合只作参照。</p>
{''.join('<div class="status"><b>'+title[k]+'</b><div>'+dec['reason'][k]+'</div></div>' for k in arms)}
<p class="callout">四个单项组都没有复现上轮组合的 LPIPS 升幅。{dec['follow_up']}</p>
<details><summary>查看分相机 LPIPS 和配对差异区间</summary>
{table(['方案','左前','正前','右前','平均变化','95% 区间','改善图数'],[[title[k],*[v(qual(k,'lpips',c),4) for c in ['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']],*([delta(metrics[k]['visual']['all']['lpips'],4),ci(metrics[k]['visual']['all']['lpips'],4),metrics[k]['visual']['all']['lpips']['lower']] if k!='legacy' else ['—']*3)] for k in keys])}
<p class="note">差值均为单项组减旧版。每 10 个原始时刻为一块，共 20 块。以块为单位配对重采样 5,000 次，保留同一时刻三目与车辆间的相关性，取第 2.5 和第 97.5 百分位数。</p></details>
</section>
{section(2,'从旧版训练配置出发，每次只开一个改动','method')}
<div class="flow" role="img" aria-label="三目实拍与点云进入旧版 S1，四种改动分别独立训练，最后在相同留出时刻、真实物理相机下比较">
<div><b>旧版 S1 初始化</b><span>三目 RGB、LiDAR<br>车辆标注与标定</span></div><em>→</em>
<div><b>每组改一项</b><span>视场 · 畸变<br>车辆平移 · 深度</span></div><em>→</em>
<div><b>独立训练到 5K</b><span>480 张训练图<br>车辆、背景与阴影</span></div><em>→</em>
<div><b>三目留出评测</b><span>117 张物理机位图<br>保真度与一致性</span></div></div>
<p>以旧版 5K 存档图像为配对基准，实拍和旧版预测已逐图核对。四次训练均从第 0 步初始化，使用同一批初始点、种子 0、480 × 320 分辨率和原 30K 学习率日程。前 2,000 步按旧版训练，后 3,000 步沿用旧版阴影阶段，阴影在第 4,000 步启用。四组正式训练 5,000 步的时刻、机位和时间扰动序列逐步一致。</p>
<details><summary>四个开关与实际影响范围</summary>
<p><b>物理视场</b>　仅将 <code>neg_fov</code> 由 true 改成 false，训练和评测同时使用标定值。保留原 CUDA 光栅器、相机位姿和投影矩阵。</p>
<p><b>正前畸变</b>　仅在正前训练时，将针孔模型的全图、静态和动态 RGB 预测按 Brown 畸变关系采样到旧传感器画布。像素位移中位数 0.17 px、P95 为 2.07 px。越界的 1.77% 位置沿用旧输出。保持原始标签、深度和评测流程。</p>
<p><b>车辆平移</b>　按 LiDAR 扫描方位、车辆速度与相机曝光时差修正平移，关联阴影同用该位置。保留旧版旋转、残差和在场判断。相对原插值，在场车辆的留出机位基础位置改变量 P95 为 0.36–0.37 m。</p>
<p><b>最近深度</b>　仅在正前稀疏逆深度损失中，对同一像素取最近返回点。原深度继续供道路和置信度等模块使用。160 张训练深度与旧缓存逐像素一致。替换后 2,401,954 个有效像素中 37,387 个改变，其中动态车辆标签范围内改变 10,671 个。</p></details></section>
{section(3,'负视场参数改变了高斯椭圆的形状','raster')}
<div class="twocol"><div>
<h3>中心和形状分别计算</h3>
<p>在相同的三维位置和相机下，像素中心由投影矩阵确定。椭圆协方差的计算则依赖半视场正切值。旧版两轴都取 tan(−0.5)，传给协方差计算的等效焦距为 −439 和 −293 px，正前标定值约为 520 和 520 px。</p>
<p>令 <span class="formula">L = 1.3 × tan(FoV/2)</span>，斜率按 <span class="formula">min(L, max(−L, x/z))</span> 截断。旧版的 L 为负，任意有限输入都变成 −0.7102，协方差路径对横纵位置的梯度乘子都为零。中心投影仍有独立的梯度。</p>
</div><div><h3>用物理视场组的权重切回旧视场</h3>
{table(['训练 / 渲染','LPIPS ↓','PSNR ↑','静态残差 ↓'],[[label,v(qual(k,'lpips'),4),v(qual(k,'psnr')),res(k,'static')] for k,label in [('legacy','旧 / 旧'),('fov','物理 / 物理'),('swap','物理 / 旧')]])}
<p>物理视场训练得到的同一份 5K 权重，只回切渲染开关后 LPIPS 升到 {v(qual('swap','lpips'),4)}。应把训练和渲染的视场参数一起保存。{link('fov-swap','回切评分')}</p></div></div>
<div class="callout">给新旧两条调用路径输入相同的相机张量和固定测试高斯，并统一使用物理视场。在 597 个机位上，两条路径传给 CUDA 的 12 个设置项和 8 个张量值按单精度比较全部一致。{link('raster_args','无卡接口复核')}</div>
<h3>静态偏差集中在两台相机之间的平均色差</h3>
{table(['方案','总残差','整体色偏','去均值残差','正前偏移¹','右前偏移¹','去均值残差¹'],[exposure(k) for k in keys+['combined']])}
<p class="note">每组先算逐点 RGB 误差，再分别计算平均误差的绝对值和去均值后的绝对误差。两列不能相加。¹ 仅用正前与右前共视静态点，偏移为预测减对应实拍的通道均值。</p>
<p>在正前与右前的共视点上，物理视场组的正前平均偏亮 5.20，右前平均偏暗 16.37。两机位直接比较的 RGB MAE 从旧版 14.15 降到 3.55，而实拍为 21.66。只看两路颜色接近程度，会遗漏实拍中存在的机位差异。</p>
</section>
{section(4,'把外观和二维配准分开看','pair')}
<p>从同一组运动补偿后的 LiDAR 共视点双线性采样。每个时刻、相邻相机对、目标构成一组，至少保留 30 个共视点。对 54 个车身组和 73 个静态组分别等权平均。色差残差为 <span class="formula">| (正前 − 侧前)预测 − (正前 − 侧前)实拍 |</span>。</p>
{table(['方案','车身 MAE','车身残差','左前 / 正前','正前 / 右前','静态 MAE','静态残差','左前 / 正前','正前 / 右前'],[[title[k],res(k,'vehicle','mae'),*[res(k,z) for z in ['vehicle','vehicle_LF','vehicle_FR']],res(k,'static','mae'),*[res(k,z) for z in ['static','static_LF','static_FR']]] for k in ['real']+keys])}
<details><summary>逐车、等车权重和排除高频车辆后的结果</summary>
{table(['车身残差','组数']+[title[t] for t in keys],[[a,metrics['fov']['groups'][a]['units']]+[res(t,a) for t in keys] for a in actors]+[['8 辆等权',54]+[mean(t,'residual') for t in keys]]+[[desc,metrics['fov']['groups'][a]['units']]+[res(t,a) for t in keys] for a,desc in [('without_a19','去掉 a19'),('without_a7','去掉 a7'),('without_a19_a7','两辆都去掉')]])}
<p>{dec['actor']}</p>
{table(['相对旧版的变化','车身 95% 区间','8 辆等权 95% 区间','静态 95% 区间'],[[title[k],ci(metrics[k]['groups']['vehicle']['residual']),ci(metrics[k]['actor_equal']['residual']),ci(metrics[k]['groups']['static']['residual'])] for k in arms])}
<p class="note">逐车等权时只保留 8 辆车都出现的重采样结果。</p></details>
<h3>车辆局部配准 · 六路共同成功的 {equal['n']} 组</h3>
{table(['方案','成功数','成功率 ↑','均值 px ↓','P95 px ↓'],[main_row(i,k) for i,k in enumerate(['real']+keys)])}
<p class="note">48 组满足双向局部配准条件。成功率分母固定为 48，误差统计只用实拍、旧版和四个单项组全部成功的交集。画布由 480 × 320 双线性缩放到 832 × 555 后裁至 832 × 480。</p>
<details><summary>分别与旧版配对，检查交集变化</summary>
{table(['方案','共同成功','旧版均值','单项均值','变化 px','95% 区间','旧版 P95','单项 P95'],[probe(k) for k in arms])}
<p class="note">每行的交集为实拍、旧版、当前单项组三路共同成功。不同交集的绝对值分开解释。</p></details>
</section>
{section(5,'同帧车辆与遮挡对照','images')}
<div class="buttons">{buttons}</div>
<div id="fallback" hidden><p>图像保留在本机交付页和优云的 <code>review/</code> 目录。{link('review','查看抽帧位置与校验值')}</p></div>
<div class="pictures"><div class="orient"><b id="subject"></b><span id="pairLabel"></span></div><div class="twocol" id="compare">
<figure><div class="stamp"><strong>实拍</strong></div><div class="shot"><img alt=""></div></figure>
<figure><div class="stamp"><strong>旧版 5K</strong><small id="ref"></small></div><div class="shot"><img alt=""></div></figure>
{''.join(f'<figure><div class="stamp"><select aria-label="比较方案{j}">{options}</select><small></small></div><div class="shot"><img alt=""></div></figure>' for j in [1,2])}
</div></div>
<p class="note">固定沿用上轮四个时刻与相同裁剪坐标。每块并排展示相邻两个机位，数值为该时刻、该车、该相机对的共视色差残差。</p><p>{dec['visual']}</p></section>
{section(6,'训练验收与资源记录','check')}
{table(['方案','工程步数','短跑 s','重放 s','最大损失差','正式步数','正式 s','峰值 GiB','静态点数'],[budget(k) for k in arms])}
<p>每组先跑 2,000 步，恢复第 600 步完整状态重放 11 步，并验证阴影阶段入口、18 张留出图和 a9 删除。正式训练共 20,000 步，工程验证共 8,048 步。各组在 RTX 4090 上独立运行，117 张正式图写完并校验后关机，切至无卡模式评分与归档。</p>
<p class="note">表中时间为训练迭代的 CUDA 事件累计。正式为 {v(cost/60,1)} 分钟，工程短跑与阶段切换为 {v(smoke/60,1)} 分钟，恢复重放另计 {v(replay,1)} 秒。峰值取正式两阶段的最大训练显存。加载、评测、归档和开关机另占墙钟时间。四次 GPU 任务从写完最终回执到确认关机均约 21–26 秒。</p>
{table(['方案','指标','干预检查','断点和摘要','实例'],[refs(k) for k in arms])}
<p class="files">{link('decision','取舍记录')} {link('review','共同交集与抽帧')} {link('operators','视场与位移')} {link('depth_audit','深度覆盖')} {link('validation','归档校验')}</p></section>
<footer><b>免责声明</b>本轮限于一个场景、一个种子和 5K 训练。旧版使用 RTX 4080 SUPER 的历史留出预测，原 5K 权重已不在当前环境，缺少旧权重切到物理视场的结果。同一场景内的区间未计入重复训练波动。局部配准是二维代理指标，成功样本有限。四项替换只验证各自列明的改动，尚无法穷尽上轮组合内的模块交互、完整三维几何或闭环驾驶表现。</footer></main>"""
js="""<script>
const data="""+json.dumps(fig,ensure_ascii=False)+""";
const qa=s=>[...document.querySelectorAll(s)],q=s=>document.querySelector(s);
const bs=qa('[data-id]'),selects=qa('#compare select'),slots=qa('#compare figure');
let ix=0;
selects[0].value=2;selects[1].value=6;
function paint(){
 const r=data[ix],cams=r.pair==='FR'?'正前 ｜ 右前':'左前 ｜ 正前';
 bs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===ix)));
 q('#subject').textContent='raw'+String(r.raw).padStart(3,'0')+' · '+r.actor;
 q('#pairLabel').textContent=cams+'　'+r.samples+' 个共视点';
 q('#ref').textContent='残差 '+r.residual[1].toFixed(2);
 slots.forEach((s,i)=>{
 const j=i<2?i:Number(selects[i-2].value),im=s.querySelector('img');
 if(i>=2)s.querySelector('small').textContent='残差 '+r.residual[j].toFixed(2);
 im.alt=r.actor+' · '+cams+' · '+selects[0].options[j].textContent;
 im.onerror=()=>{q('.pictures').hidden=true;q('#fallback').hidden=false};
 im.style.transform='translateY('+(-j*100/r.rows.length)+'%)';
 if(im.getAttribute('src')!=='figures/'+r.file)im.src='figures/'+r.file;
 });
}
bs.forEach((b,i)=>b.onclick=()=>{ix=i;paint()});
selects.forEach(b=>b.onchange=paint);paint();
</script></body></html>"""
(A/'index.html').write_text(head+body+js,encoding='utf-8')

