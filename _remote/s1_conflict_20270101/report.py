"""Offline report. Place the two verified contact sheets beside this file for previews."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
raw=(H/'evidence.json').read_bytes()
v=json.loads(raw)
assert v['exact_replay'] and v['screens']['fixed_move']['pass_screen']
assert not v['screens']['random_directed']['pass_screen']
means=v['means']
def pc(x,n=2):return '—' if x is None else f'{x*100:.{n}f}%'
def num(x):return '—' if x is None else f'{x:.2f}'
def diff(x,n=2):return '—' if x is None else f'{x*100:+.{n}f}'
def table(headers,rows,emph=()):
    t='<div class="scroll"><table><thead><tr>'+''.join(f'<th>{c}</th>' for c in headers)+'</tr></thead><tbody>'
    for i,row in enumerate(rows):
        t+=('<tr class="chosen">' if i in emph else '<tr>')+''.join(f'<td>{c}</td>' for c in row)+'</tr>'
    return t+'</tbody></table></div>'
def ci(r,n=2):return ' ～ '.join(diff(a,n) for a in r['ci95'])
def compare():
    rows=[]
    for k,label in [('exterior','车外背景占用 ↓'),('ray','回波前遮挡 ↓'),('old','横移后原区域占用 ↓'),('arrive','横移目标覆盖 ↑'),('blocked','横移错误遮挡 ↓'),('full','完整车身覆盖 ↑'),('rim','车身边缘覆盖 ↑'),('core','车身内部覆盖 ↑')]:
        r=v['pairs']['fixed_move'][k]
        rows.append([label,pc(r['baseline'],3),pc(r['candidate'],3),diff(r['delta'],3),ci(r,3),f"{r['improved']} / {r['n']}"])
    return table(['几何指标','固定中心','可调中心','差值 · 百分点','配对 95% 区间','改善车辆'],rows,(0,1,2))
def arms():
    return table(['试验条件','车外占用 ↓','回波前遮挡 ↓','横移原位 ↓','完整覆盖 ↑','边缘覆盖 ↑'],
       [[name]+[pc(means[k][x],3) for x in ['exterior','ray','old','full','rim']] for k,name in [
       ('initial','上轮结果 · 144 步'),('fixed','固定中心 · 240 步'),('move','可调中心 · 240 步'),('copy','原位复制后优化'),('random','随机方向分裂后优化'),('directed','冲突方向分裂后优化'),('remove','直接移除候选 · 未再优化')]],(2,))
def individual():
    rows=[]
    for name in sorted(v['actors'],key=lambda n:int(n[1:])):
        r=v['actors'][name];s=r['scores']
        def change(k):
            a=s['fixed'][k];b=s['move'][k]
            return diff(b-a) if a is not None and b is not None else '—'
        rows.append([name,f"{r['selected']} / {r['seeds']}",*[change(k) for k in ('exterior','ray','old','full','rim')]])
    return table(['车辆','候选 / 原始','车外占用 ↓','回波前遮挡 ↓','原位占用 ↓','完整覆盖 ↑','边缘覆盖 ↑'],rows)
def case(name,idx,title,summary):
    doc=v['summary'][name]
    rows=v['optics']['results'][name]['frames']
    entry=next(r for r in v['frozen']['rows'] if r['name']==name)
    g=entry['anchor']['gray']
    img=f'{name}.png'
    fr=next(r for r in rows if r['i']==entry['anchor']['raw'])
    if (H/img).exists():assert hashlib.sha256((H/img).read_bytes()).hexdigest()==fr['stats']['image']
    x,y,right,bottom=doc['bbox']
    x=max(0,x-4);y=max(0,y-4)
    w=min(right+4,256)-x;h=min(bottom+4,176)-y
    labels=['实拍','冻结 20K','仅其他时刻','加入本窗口']
    boxes=''.join(f'<i style="left:{25*j+100*x/1024}%;top:{100*y/176}%;width:{100*w/1024}%;height:{100*h/176}%"></i>' for j in range(4))
    cols='<div class="labels">'+''.join(f'<span>{j}</span>' for j in labels)+'</div>'
    figure=f"""<figure><div class="strip">{cols}<div class="pic"><img src="{img}" alt="{title}，四列对照" onerror="this.closest('figure').hidden=true">{boxes}</div></div></figure>"""
    models=['baseline','transfer','local']
    def block(scope):
        a=doc[scope]
        z=a['gray']['baseline']
        lines=[]
        for region,label in [('gray','原灰斑'),('near','邻近车外'),('rim','车身边缘'),('body','整车可见部分')]:
            r=a[region];u=r['baseline']
            if region=='gray':
                lines+=[['灰斑区域目标车贡献 ↓',u['n'],*[pc(r[k]['weight']) for k in models]],
                    ['目标车主导像素 ↓',u['n'],*[r[k]['majority'] for k in models]],
                    ['合成覆盖不足 98% 的像素 ↓',u['n'],*[r[k]['undercovered'] for k in models]]]
            lines.append([label+' RGB 误差 ↓',f"{u['rgb_n']:,} / {u['n']:,}",*[num(r[k]['mae']) for k in models]])
        return table(['检查区域','计入像素 / 总数',*labels[1:]],lines,(3,))
    times=[]
    for r in rows:
        z=r['stats'];p=z['baseline']['gray']
        vals=[z[k]['gray'] for k in models]
        times.append([r['i'],p['n'],p['rgb_n'],*[num(q['mae_sum']/q['rgb_n'] if q['rgb_n'] else None) for q in vals]])
    mass=entry['fit_evidence']['body']['one_px_repeat']['share']
    return f"""<article><div class="tag">{idx}　/　{rows[0]['i']} – {rows[-1]['i']} 帧</div><h3>{title}</h3><p class="strong">{summary}</p>
    {figure}<p>按原有可见贡献排序，临时移除覆盖灰斑贡献 95% 的 {entry['selected']:,} 个高斯后，目标车仍主导 {g['majority_after']} / {g['count']} 个像素。被移除的贡献中，{pc(mass)} 来自至少在另外两个时刻各支撑一个等效车身像素的高斯。</p>
    <h4>七帧合并 · 按像素加权</h4>{block('window')}
    <details><summary>查看第 {fr['i']} 帧与逐帧灰斑误差</summary>{block('anchor')}
    {table(['帧号','灰斑像素','可比像素',*labels[1:]],times)}</details></article>"""
css="""
*{box-sizing:border-box}html{color-scheme:dark;scroll-behavior:smooth}body{margin:0;background:#0b1017;color:#e7eef4;font:15px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:38px 28px 58px}
nav,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
a{color:#88dbea;text-underline-offset:4px}nav a{margin-left:14px;text-decoration:none}nav{font-size:13px;border-bottom:1px solid #263848;padding-bottom:15px;margin-bottom:32px}
h1,h2,h3,h4,p,figure{margin:0}h1{font-size:clamp(26px,4vw,42px);line-height:1.35;letter-spacing:.01em}h2{font-size:23px;margin-top:44px;padding-top:12px;border-top:1px solid #273745}h3{font-size:21px}h4{font-size:15px;margin-top:21px}p{color:#adbfce;margin:10px 0}.strong{color:#e5edf3}.lead{font-size:17px;margin:14px 0 22px;max-width:900px}
.tag,small{color:#7ad8c7;font-weight:600;letter-spacing:.08em;font-size:12px}b{color:#eff5f9}em{font-style:normal;color:#ffc477}
.cards,.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:19px 0}
.cards>div,article,.flow>div{border:1px solid #2a3c4b;background:#111c27;padding:16px 20px;border-radius:10px}
.cards strong{display:block;font-size:29px;color:#74dfc6;line-height:1.5}.cards span{color:#9bb1c5;font-size:13px}
.flow{grid-template-columns:1fr auto 1.1fr auto 1fr auto 1fr;align-items:stretch;gap:9px}.flow>div{display:grid;place-content:center;padding:14px 7px;text-align:center;font-size:13px;color:#a7bdcf}.flow>div:nth-child(5){border-color:#39887d;background:#12272a}.flow b{font-size:15px}.flow>span{align-self:center;color:#7ad8c7;font-size:23px}
.scroll,figure{overflow-x:auto;margin:13px 0 10px}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}
th,td{text-align:right;padding:9px 13px;border-bottom:1px solid #253645}th{background:#1b2b3a;color:#b7cadb;font-weight:500}
td:first-child,th:first-child{text-align:left}tr.chosen{background:#102d30;color:#85decf}
summary,label{cursor:pointer;color:#8acdde}details{padding:10px 0}details summary{font-size:14px}input{accent-color:#68dfc6}
article{margin-top:22px;padding:21px 25px}figure{margin-top:20px}.strip{min-width:800px}.pic{position:relative}.pic img{width:100%;display:block}.labels{display:grid;grid-template-columns:repeat(4,1fr);text-align:center;background:#223444;font-size:13px;padding:6px}
.pic i{position:absolute;outline:1px solid #ffcf6a;box-shadow:0 0 0 1px #001a;pointer-events:none}#cases:has(input:not(:checked)) i{display:none}
.path{overflow-wrap:anywhere;font-size:13px;color:#98adbf}footer{margin-top:36px;border-top:1px solid #364758;padding:18px 0;color:#9bb1c5;font-size:13px}
@media(max-width:760px){main{padding:20px 14px}.cards,.flow{grid-template-columns:1fr;gap:8px}.flow>span{justify-self:center;transform:rotate(90deg);line-height:1}.cards>div,article{padding:12px}.cards strong{font-size:24px}nav a{margin:0 14px 0 0}th,td{padding:7px}h2{font-size:20px}h3{font-size:18px}}
"""
p=v['pairs']['random_directed']
r=v['pairs']['fixed_move']
mae_max=max(r['stats']['native_mae'] for t in v['optics']['results'].values() for r in t['frames'])
page=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>动态高斯可见性与车辆越界 · 场景 065</title><style>{css}</style></head><body><main>
<nav><small>场景 065　/　动态高斯可见性</small><div><a href="#geometry">几何对照</a><a href="#cases">灰斑回放</a><a href="#decision">决策</a><a href="evidence.json">指标数据 ↗</a></div></nav>
<h1>调整高斯位置能减少越界，<br>仅靠降低不透明度会损伤车身细节</h1>
<p class="lead">14 辆车的轮廓外占用全部下降。保留位置优化作为下一轮联合训练候选，暂不采用按冲突方向分裂或训练后统一衰减。</p>
<div class="cards"><div>车外背景占用<strong>{diff(r['exterior']['delta'])} 个百分点</strong><span>14 / 14 辆改善</span></div><div>激光回波前遮挡<strong>{diff(r['ray']['delta'])} 个百分点</strong><span>12 / 13 辆改善，1 辆持平</span></div><div>车身边缘覆盖<strong><em>{diff(r['rim']['delta'])} 个百分点</em></strong><span>完整车身覆盖 {diff(r['full']['delta'],3)} 个百分点</span></div></div>
<h2>实验结构</h2>
<div class="flow" aria-label="可见性检验流程"><div><b>观测证据</b>多帧背景 · 激光深度<br>车辆轮廓与身份</div><span>→</span><div><b>逐列曝光投影</b>车身覆盖下限<br>可见背景遮挡上限</div><span>→</span><div><b>两组独立试验</b>单车几何优化<br>冻结场景临时衰减</div><span>→</span><div><b>分别验收</b>越界 · 横移 · 完整性<br>灰斑 · 边缘实拍误差</div></div>
<p>几何组从上轮单车结果继续优化，比较中心位置和分裂策略。外观组读取冻结 20K，用临时衰减系数重新合成画面。两组独立运行，权重和评价区域保持固定。</p>
<h2 id="geometry">01　可调中心的收益能否跨时刻保留</h2>
<p>每车 24 个拟合观测，检查用 90 个车次画面，拟合与检查时刻至少相隔 3 帧。两组沿用同一批种子和采样顺序，再优化 96 步。两组均更新尺度和不透明度，可调组额外允许中心在车辆局部坐标中偏移最多 20 厘米。</p>
{compare()}
<p>轮廓外统计车身外 9 格内的背景语义像素，1 格对应原生图像的 2 × 2 像素。回波前遮挡按近轮廓有效激光命中前的连续不透明度统计。横移距离为 0.75 米。先逐车汇总再等权平均，95% 区间按车辆配对重采样 10,000 次。没有配对观测的车辆不计入该项。</p>
<p class="strong">上轮结束时完整车身覆盖 99.56%，边缘覆盖 98.25%。再优化 96 步后，可调组分别为 99.55% 和 97.99%。其中 <em>a17 边缘覆盖从同预算固定组的 93.38% 降至 92.11%</em>，需要单独跟踪。</p>
<details><summary>逐车变化 · 可调中心减去固定中心，单位为百分点</summary>{individual()}</details>
<h2>02　冲突方向是否值得用于分裂</h2>
<p>从 26,948 个种子中选出 3,932 个高斯。它们在至少两个时刻支撑车身，也在至少两个时刻与可见背景证据冲突。复制、随机分裂和定向分裂使用相同候选与相同步数，均可继续调整位置。</p>
{arms()}
<p>定向分裂比可调中心少占用 0.74 个百分点的背景。与同数量随机分裂比较，差值缩至 <b>{diff(p['exterior']['delta'],3)} 个百分点</b>，95% 区间为 {ci(p['exterior'],3)}。回波前遮挡差值为 {diff(p['ray']['delta'],3)} 个百分点，95% 区间为 {ci(p['ray'],3)}。两个区间都跨过零。</p>
<p>直接删除冲突候选会把边缘覆盖压至 81.60%。在四车补充检查中，把检查观测加入拟合后，a1 和 a17 两处灰斑仍有 196 / 196 和 209 / 209 个原生坐标对应的几何格被目标车主导。该补充检查单独记录。</p>
<section id="cases"><h2>03　冻结 20K 后，灰斑有没有更接近实拍</h2>
<p>两车分别求解一组跨相机、跨时刻共享的不透明度系数。第一组仅使用窗口外 24 个观测，第二组额外使用窗口内 7 帧。每条射线累计可信深度前所有车辆高斯的光学厚度，同时保护车身。灰斑坐标和实拍误差只用于评价。</p>
<p>原始灰斑像素固定在冻结输出上。车辆贡献达到 50% 计为车辆主导。RGB 误差按每通道平均绝对误差统计，单位为 8 位色阶，越低越好。为比较相同位置，只在完全移除该车后其余场景仍覆盖至少 98% 的像素计算 RGB 误差。零个可比像素显示为“—”。</p>
<div class="row"><label><input type="checkbox" checked> 显示灰斑位置框</label><span class="path">黄框包含全部目标灰斑，计分仅使用框内符合条件的像素</span></div>
{case('a17','A','右前 · 第 58 帧 · a17 深色轿车','灰斑误差下降 41%，但七帧的 524 个原灰斑像素仍全部由目标车主导。')}
{case('a1','B','左前 · 第 172 帧 · a1 白色工程车','灰斑误差上升 13%，边缘误差从 16.05 升到 28.20。移走前层后，深处高斯继续挡住背景。')}
</section>
<h2 id="decision">04　下一步只验证一个改动</h2>
<p class="strong">将可见性损失的梯度传给车辆局部中心，与原有颜色和静态背景共同优化。保持高斯数量、原有采样和增密方案不变，单独检查位置自由度能否转化为画质收益。</p>
<p>验收同时看 14 车的轮廓外占用、回波前遮挡、横移原位占用与完整车身覆盖，再查 a1 的边缘和背景覆盖、a17 的车身边缘。两个窗口同时报告灰斑误差及目标车贡献。当前保留冻结权重，未启动长训。</p>
<details><summary>复现与校验记录</summary><p>CPU 双次完整试验逐车记录和参数摘要一致。完整对照 {v['seconds']['test_complete']:.1f} 秒，重放 {v['seconds']['replay']:.1f} 秒，光学厚度试验 {v['optics']['seconds']:.1f} 秒。14 帧中，基准重合成与原生图在可比车身及邻近区域的单帧平均绝对误差最大为 {mae_max:.3f} 色阶。</p>
<p class="path">20K SHA-256　{v['frozen']['checkpoint']}<br>指标 SHA-256　{hashlib.sha256(raw).hexdigest()}</p>
<a href="README.md">复现说明</a></details>
<footer><b>免责声明</b>　几何对照使用单车代理。灰斑回放为两段各七帧的 CPU 临时合成，20K 原训练已使用全量帧。加入本窗口属于样本内检查。以上结果不能推断正式联合训练的整场景画质、LPIPS 或编辑验收表现。</footer>
</main></body></html>"""
(H/'report.html').write_bytes((page+'\n').encode())
