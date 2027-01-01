"""Offline HTML. Adjacent shape/ and center/ folders contain two optional image pairs."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
blob=(H/'evidence.json').read_bytes()
e=json.loads(blob)
assert e['frozen_verified']
# Text discusses this receipt. A rerun needs a new interpretation if numerical results differ.
assert round(e['paired']['exterior']['delta'],6)==-.004936 and round(e['paired']['target_lpips']['delta'],6)==-.000268
names=('shape','center')
p=e['paired']
T=e['training']
R=e['render']
sha=lambda data:hashlib.sha256(data).hexdigest()
def tab(headers,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{a}</th>' for a in headers)+'</tr></thead><tbody>'+
        ''.join('<tr>'+''.join(f'<td>{a}</td>' for a in row)+'</tr>' for row in rows)+'</tbody></table></div>')
def signed(x,n,lower=True):
    if x is None:return '—'
    cls=('better' if ((x<0)==lower) else 'worse') if round(x,n)!=0 else ''
    return f'<span class="{cls}">{x:+.{n}f}</span>'
def stats(q,scale,d):
    return f'{scale*q:.{d}f}'+('%' if scale==100 else '')
def block(keys):
    rows=[]
    for k,title,up,m,d in keys:
        r=p[k]
        u,v=r['ci95']
        rows.append([title+(' ↑' if up else ' ↓'),stats(r['baseline'],m,d),stats(r['candidate'],m,d),
           signed(m*r['delta'],d,not up),f'{u*m:+.{d}f} ～ {v*m:+.{d}f}',f"{r['higher' if up else 'lower']} / {r['n']}"])
    return tab(['指标','对照组','位置组','差值','95% 配对区间','改善车辆'],rows)
def tile(k,title,m,d,lower):
    r=p[k]
    suffix=' 个百分点' if m==100 else ''
    return f"""<div class="tile">{title}<b>{signed(r['delta']*m,d,lower)}{suffix}</b><small>{stats(r['baseline'],m,d)} → {stats(r['candidate'],m,d)}</small></div>"""
def fmt(q,n):
    if q is None:return '—'
    return f'{q:.{n}f}'
def case(actor,title,note):
    shots=[R[k]['cases'][actor] for k in names]
    x,y,w,h={'a17':(97,80,62,16),'a1':(1,47,112,63)}[actor]
    def pic(tag,label,right):
        url=tag+'/'+actor+'.png'
        if (H/url).exists():assert sha((H/url).read_bytes())==R[tag]['cases'][actor]['image']
        cls='crop right' if right else 'crop'
        return f"""<div><small>{label}</small><div class="{cls}"><img src="{url}" alt="{actor} {label}" onerror="this.closest('.scroll').hidden=true">
        <i style="left:{100*x/256}%;top:{100*y/176}%;width:{100*w/256}%;height:{100*h/176}%"></i></div></div>"""
    panel=pic('shape','实拍',False)+pic('shape','对照组 · 611 步',True)+pic('center','位置组 · 611 步',True)
    def scope(blocks):
        rows=[]
        for k,label,m,n,lower in [('gray','灰斑区域目标车贡献 ↓',100,2,True),('gray_majority','目标车主导像素比例 ↓',100,2,True),
                ('gray_mae','灰斑区域 RGB 误差 ↓',1,2,True),('gray_deleted_gt_mae','移除后灰斑区域 RGB 误差 ↓',1,2,True),
                ('near_mae','邻近车外 RGB 误差 ↓',1,2,True),('rim','车身边缘贡献 ↑',100,2,False),
                ('rim_mae','车身边缘 RGB 误差 ↓',1,2,True),('full_mae','可见车身 RGB 误差 ↓',1,2,True)]:
            a,b=[r['metrics'][k]['mean'] for r in blocks]
            rows.append([label,f"{blocks[0]['metrics'][k]['n']:,}",stats(a,m,n),stats(b,m,n),signed(m*(b-a),n,lower)])
        return tab(['指标','像素数','对照组','位置组','差值'],rows)
    times=[]
    for u,v in zip(*[q['frames'] for q in shots]):
        vals=[r['metrics'] for r in (u,v)]
        times.append([u['i'],vals[0]['gray']['n'],*[fmt(j['gray_mae']['mean'],2) for j in vals],*[fmt(j['rim_mae']['mean'],2) for j in vals]])
    anchor=[next(r for r in q['frames'] if r['i']==q['anchor']) for q in shots]
    return f"""<article><h3>{title}</h3><p>{note}</p>
    <div class="scroll"><div class="strip">{panel}</div></div>
    <div class="small">连续 7 帧按像素合并</div>{scope(shots)}
    <details><summary>关键帧及逐帧实拍误差</summary>{scope(anchor)}
    {tab(['帧号','灰斑像素','灰斑 · 对照','灰斑 · 位置','边缘 · 对照','边缘 · 位置'],times)}</details></article>"""

def per_actor():
    def get(actor,tag,k):
        if k.endswith('lpips'):return e['photo']['actors'][actor][tag][k]
        return R[tag]['actors'][actor]['metrics'][k]['mean']
    rows=[]
    for who in sorted(R['shape']['actors'],key=lambda x:int(x[1:])):
        m=R['shape']['actors'][who]
        row=[who,m['views']]
        for k,mult,precision,lower in [('exterior',100,2,True),('ray',100,2,True),('full',100,2,False),
                ('rim',100,2,False),('old',100,2,True),('target_lpips',1,4,True),('context_lpips',1,4,True)]:
            a,b=[get(who,t,k) for t in names]
            row.append('—' if a is None or b is None else signed((b-a)*mult,precision,lower))
        rows.append(row)
    return tab(['车辆','画面','车外 ↓','回波前 ↓','整车 ↑','边缘 ↑','横移原位 ↓','车身 LPIPS ↓','周边 LPIPS ↓'],rows)
def diagnostic():
    rows=[]
    for tag in names:
        a=T[tag]
        for name,label in [('all','三相机'),('CAM_FRONT','正前'),('CAM_FRONT_LEFT','左前'),('CAM_FRONT_RIGHT','右前')]:
            g=a['gradient'][name]
            rows.append([('对照' if tag=='shape' else '位置')+' · '+label,g['n'],g['body'],g['free'],g['both'],stats(g['free_body_median'],100,2),g['active']])
    return tab(['组别与相机','步数','车身项非零','车外项非零','两项均非零','车外 / 车身中位数','传入位置'],rows)
def ledger():
    rows=[]
    for tag,name in [('shape','对照组'),('center','位置组'),('replay','位置组恢复重放')]:
        z=T[tag]
        rows.append([name,z['updates'],z['observed_views'],fmt(z['cuda_seconds'],1),fmt(z['peak_mib']/1024,2),
            f"{z['last']['dynamic_points']:,}",f"{z['last']['static_points']:,}"])
    return tab(['运行','更新步数','不同图像','CUDA 秒','峰值 GiB','动态高斯','静态高斯'],rows)
def movement():
    data=[]
    for pair in zip(T['shape']['before'],T['center']['before']):
        assert pair[0]['completed_updates']==pair[1]['completed_updates']
        for n in ('a1','a17'):
            x,y=[z['actors'][n] for z in pair]
            data.append([n,pair[0]['completed_updates'],x['n'],fmt(x['median_cm'],2),fmt(y['median_cm'],2),x['over50'],y['over50']])
    return tab(['车辆','更新步数','初始点数','对照中位数 cm','位置中位数 cm','对照 >50 cm','位置 >50 cm'],data)
def pressure():
    rows=[]
    for name in ['a17','a1']:
        u=e['support'][name]
        d=list(map(sum,zip(*(r['grid'] for r in u))))
        active=[sum(r['pressure']['active'] for r in R[tag]['cases'][name]['frames']) for tag in names]
        rows.append([name,sum(d),d[1]+d[2],d[3],d[4],d[0],*active])
    return tab(['窗口','帧 × 格','激光','多帧轮廓','弱轮廓','无排斥项','对照超限','位置超限'],rows)
def displacement():
    rows=[]
    for name,z in [('所有动态对象',e['centers']['common'])]+[(k,e['centers']['matched'][k]) for k in ('a17','a1')]:
        rows.append([name,f"{z['n']:,}",fmt(z['mm25'],2),fmt(z['median_mm'],2),fmt(z['mm95'],2),stats(z['over50mm']/z['n'],100,2)])
    return tab(['共同保留的原始点','数量','第 25 百分位 mm','中位数 mm','第 95 百分位 mm','相距 >50 mm'],rows)
obs=json.loads((H/'observations.json').read_bytes())
assert obs['photo']==sha(blob) and obs['frozen']==e['protocol']['frozen']
def strata():
    rows=[]
    for k,label in [('all','全部相机'),('CAM_FRONT','正前'),('CAM_FRONT_LEFT','左前'),('CAM_FRONT_RIGHT','右前')]:
        a,b,c,d=obs['rates'][k]['pixels']
        i,j,h,u=obs['rates'][k]['gray']
        rows.append([label,f'{u:,} / {u+j:,}',stats(u/(u+j),100,2),stats(d/(b+d),100,2),stats(u/d,100,3),stats(j/b,100,3)])
    return tab(['车旁 6 格内','未知区灰斑 / 全部灰斑','灰斑中未知占比','区域中未知占比','未知区灰斑率','已标静态区灰斑率'],rows)
def routes():
    return tab(['原灰斑窗口','原生像素','身份未定','常规 RGB','静态补充 RGB','缺少直接 RGB','且无可见性排斥项'],
        [[title]+[obs['windows'][n][q] for q in ['valid','unknown','ordinary','static_extra','no_direct_rgb','no_color_or_visibility']]
        for n,title in [('a1','白色工程车'),('a17','深色轿车')]])
def sources():
    z=obs['totals'];r=obs['occluded']['totals']
    return tab(['表面类型','识别依据','本轮核查规模','重建阶段处理'],
        [['正常观测','当前颜色进入常规监督',f"{z['ordinary']:,} 格",'保留常规联合优化'],
        ['身份掩膜过滤','当前有实拍，常规颜色被屏蔽',f"{z['unknown']:,} 格",'核验可见性后恢复可靠颜色'],
        ['当前被挡，其他时刻可见','背景深度及颜色跨时刻一致',f"{r['color']:,} 条射线",'重投影并融合实测颜色'],
        ['几何可信，颜色冲突','背景深度跨时刻一致，颜色不一致',f"{r['discordant']:,} 条射线",'保留深度，约束外观补全']])

def missing_views():
    keys=['no_direct_rgb','missing_direct_lidar','missing_paired_lidar','missing_flow','missing_contour','missing_other']
    rows=[]
    for label,z in [('正前',obs['train']['CAM_FRONT']),('左前',obs['train']['CAM_FRONT_LEFT']),('右前',obs['train']['CAM_FRONT_RIGHT']),('全相机',obs['totals']),('工程车灰斑',obs['windows']['a1']),('深色轿车灰斑',obs['windows']['a17'])]:
        assert z[keys[0]]==sum(z[x] for x in keys[1:])
        rows.append([label]+[f'{z[x]:,}' for x in keys])
    assert obs['totals']['missing_paired_lidar']==34207 and obs['totals']['missing_direct_lidar']==0
    assert obs['occluded']['totals']==dict(color=27553,core=447608,depth=28924,discordant=1371)
    return tab(['区域','缺少直接颜色','当前激光','相邻激光一致','双向光流','局部轮廓','无合格排斥证据'],rows)

css="*{box-sizing:border-box}html{color-scheme:dark;scroll-behavior:smooth}body{font:15px/1.74 \"Segoe UI\",\"Microsoft YaHei\",sans-serif;font-variant-numeric:tabular-nums;color:#eff4fa;background:#090f16;margin:0}\nmain{max-width:1220px;margin:auto;padding:34px 4vw 54px}nav,.row{display:flex;gap:14px;justify-content:space-between;align-items:center;flex-wrap:wrap}nav{padding-bottom:18px;border-bottom:1px solid #273546;font-size:14px}a{color:#81dadd;text-decoration:none}nav a{margin-right:20px}nav a:hover,summary:hover{color:white}nav a:last-child{margin:0}\nh1,h2,h3,h4,p{margin:0}h1{font-size:clamp(25px,3.5vw,38px);line-height:1.4;margin:25px 0 13px}h2{margin:34px 0 12px;padding-top:13px;border-top:1px solid #283440;font-size:22px;letter-spacing:.02em}h3{font-size:19px;margin:8px 0}p{color:#adbed0;margin:11px 0}b{color:#f5f7fa}small,.small{font-size:13px;color:#94aabc}strong{font-weight:600}em{font-style:normal;color:#6ddbc7}label,summary{cursor:pointer;color:#98ccfa;font-size:14px}input{accent-color:#66d6bd}summary{padding:7px 0}details{margin-top:10px}\n.tag{color:#70d6c1;letter-spacing:.07em;font-size:13px}.lead{font-size:17px;max-width:980px;color:#c4d6e6}\n.flow{display:grid;grid-template-columns:1fr auto 1fr auto 1.2fr auto 1fr;gap:9px;margin-top:14px}.flow div,.tile,article{border-radius:10px;border:1px solid #26394b;background:#101c29}.flow div{display:grid;text-align:center;align-content:center;padding:16px 4px;color:#afc4d4;font-size:14px}.flow span{align-self:center;color:#84cdca;font-size:20px}.flow div:nth-child(5){background:#112c2b;border-color:#2e746b}\n.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:20px 0}.tile{padding:16px 18px}.tile b{display:block;font-size:clamp(19px,2.2vw,28px)}.tile small{display:block}\n.scroll{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:9px 12px;text-align:right;border-bottom:1px solid #27394a}th{background:#192a3b;color:#abc0d0;font-weight:500;font-size:13px}td{font-size:14px}td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#152839}.better{color:#66e0c0}.worse{color:#ffb77c}\narticle{padding:17px 21px;margin:18px 0}article h3{margin-top:0}.strip{display:grid;grid-template-columns:repeat(3,1fr);gap:3px;min-width:805px}.strip div>small{display:block;padding:5px;background:#233548;text-align:center;color:#d3e2ef}.crop{aspect-ratio:256/176;overflow:hidden;position:relative}img{width:200%;max-width:none;display:block}.right img{margin-left:-100%}.crop i{position:absolute;outline:1px solid #ffce74;box-shadow:0 0 0 1px #0008}#cases:has(input:not(:checked)) i{display:none}.scroll[hidden]{display:none}.summary{padding:15px 20px;border-left:3px solid #52c7ad;background:#122431}.digest{overflow-wrap:anywhere;font-size:12px}\nfooter{padding:18px 0;border-top:1px solid #28394a;color:#93a9bd;font-size:13px;margin-top:33px}\n@media(max-width:760px){main{padding:18px 12px}nav{font-size:13px}.tiles,.flow{grid-template-columns:1fr;gap:8px}.tile{padding:10px 14px}.tile b{font-size:22px}.flow span{justify-self:center;transform:rotate(90deg);line-height:.9}.flow div{padding:9px}article{padding:10px}td,th{padding:6px 8px}h2{font-size:20px}.lead{font-size:16px}}"
title="车外占用小幅下降，两个灰斑窗口仍有越界"
intro="位置组有 10 辆车的车外占用下降，4 辆上升。单看车身和计入周边环境时，LPIPS 的配对区间都跨过零。横移后原位残留略增。保留实验开关，暂不用于正式 10K 重训。"
note17="目标车主导的原灰斑像素从 434 个增至 441 个。位置组移除目标车后，原灰斑区域的实拍误差从 64.63 降至 9.27。"
note1="目标车主导的原灰斑像素从 686 个降至 683 个。位置组移除目标车后，原灰斑区域的实拍误差从 39.77 降至 5.81。"
decision="<b>建议保留位置梯度开关，暂缓长训。</b> 优先核验被过滤的实拍。只有在静态归属和前后遮挡得到独立证据时才恢复颜色监督。其他时刻可见的表面优先用实测颜色，颜色冲突时保留几何并单独验证外观。验收继续检查两个灰斑窗口和横移残留。"
geo=[('exterior','背景区域目标车占用',False,100,3),('ray','目标车回波前遮挡',False,100,3),
     ('full','完整车身贡献',True,100,3),('rim','车身边缘贡献',True,100,3),('core','车身内部贡献',True,100,3),
     ('unknown','未知区域目标车占用',False,100,3)]
color=[('target_lpips','车身 LPIPS',False,1,5),('context_lpips','车身及周边 LPIPS',False,1,5),
       ('target_psnr','车身 PSNR · dB',True,1,3),('target_ssim_y','车身 SSIM-Y',True,1,6),
       ('rim_mae','边缘 RGB 误差',False,1,3),('exterior_mae','车外 RGB 误差',False,1,3)]
edit=[('delete_mae','删除后背景变化',False,1,3),('delete_unknown_mae','删除后未知区变化',False,1,3),
      ('old','横移后原区域占用',False,100,3),('old_mae','原位相对删除图的误差',False,1,3),
      ('arrive','横移目标区贡献',True,100,3),('blocked','横移遮挡检查区贡献',False,100,3)]
assert T['replay']['verification']['exact']
g=T['center']['gradient']['all']
page=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>车辆可见性约束 · 位置梯度联合训练</title><style>{css}</style></head><body><main>
<nav><span class="tag">场景 065　/　真实训练对照　·　611 步</span><div><a href="#scope">研究边界</a><a href="#test">指标</a><a href="#cases">灰斑</a><a href="#grad">梯度</a><a href="#audit">复现</a><a href="evidence.json">数据 ↗</a></div></nav>
<h1>{title}</h1><p class="lead">{intro}</p>
<div class="tiles">{tile('exterior','车外占用变化 ↓',100,3,True)}{tile('ray','激光回波前遮挡变化 ↓',100,3,True)}{tile('target_lpips','车身 LPIPS 变化 ↓',1,5,True)}</div>
<section id="scope"><h2>研究边界　灰斑与 Unknown 的关系</h2>
<p class="lead"><b>灰斑是渲染误差，Unknown 是身份未定标签。</b> 同一条射线上的前景车身和被它遮住的背景要分别判断。能用实测证据恢复的部分归入重建阶段。</p>
<div class="flow"><div><b>实拍与激光</b>当前帧 · 其他时刻</div><span>→</span><div><b>按表面判断</b>当前可见性与身份<br>深度与颜色一致性</div><span>→</span><div><b>可恢复的观测</b>直接使用 · 解除误过滤<br>多帧融合 · 保留几何</div><span>→</span><div><b>分开验收</b>原景及编辑几何<br>无观测外观留待生成</div></div>
{sources()}
<p>前两行统计全场景 597 个训练视图在 480 × 320 训练网格上的位置，扣除标记为光学范围外的格子。被过滤的 6,993,591 格中，3,283,213 格另有静态颜色监督，余下 3,710,378 格未走这两条直接颜色路径。身份未定时继续保留不确定性，不能一律改标为静态背景。</p>
<p>后两行来自 83 个编辑观测的车后背景，单独计数。按已有协议跨相机重投影，每个时刻最多一票。至少两个不同时刻的激光深度一致，并通过前后遮挡检查，得到 28,924 条射线。逐通道颜色跨度不超过 32 个色阶的有 27,553 条，另有 1,371 条只采用几何证据，不直接平均颜色。未通过深度检查的位置保持待定。</p>
<h3>冻结 20K · 597 张原始画面</h3>
{strata()}
<p>全部车外的 350,582 个灰斑像素中，171,776 个位于 Unknown，占 49.00%。反过来，39,515,704 个车外 Unknown 像素中，只有 0.435% 符合灰斑标准。左右前相机的未知区灰斑率高于各自已标静态区，正前相机方向相反。</p>
<details><summary>查看评分定义与坐标口径</summary><p>灰斑判据为渲染图 RGB 通道极差不超过 10、亮度为 64 至 192、7 × 7 局部亮度方差不超过 9，且与实拍的通道平均绝对误差至少 20。物理相机评分只计有效车外区域，车旁距离为 6 个几何格以内。正前训练使用原光学网格，物理评测用校正后的网格，二者不按像素直接对应。</p></details>
<h3>两个重点窗口 · 各连续七帧</h3>
{routes()}
<p>两处灰斑坐标都有当前实拍，均属于第二类。a1 的 758 个像素中，669 个因前景或语义归属未定，88 个有未激活或身份不明的竞争对象，1 个时序证据不足。a17 有 161 个像素进入静态补充颜色路径。两车仍分别有 257、59 个像素同时缺少这两条直接颜色路径与此次新增的可见性排斥项。</p>
<h3>剩余实拍能借助哪些证据</h3>
{missing_views()}
<p>前三行及合计按训练网格计数，最后两行是原生灰斑像素。各行只在缺少直接颜色监督的区域内统计。按可见性约束实际采用的最强证据，每个位置只记一次。</p>
<p><b>仅放宽激光支持区域，两个窗口都覆盖不到。</b> 全场景有 34,207 个网格通过了相邻激光检查，占缺少直接颜色监督网格的 0.92%。两个窗口剩下的 1,121 个像素中只有 14 个通过双向光流检查，791 个只有局部轮廓，316 个缺少合格排斥证据。应把当前实拍对合成图的颜色约束与车辆归属分开检验，避免用弱轮廓指定静态身份。</p>
<div class="summary"><b>留给生成式阶段</b>　所有时刻都无观测的表面，以及横移后出现且无法用已有视图恢复的新外观。横移后旧位置的残影、错误遮挡以及已有实测支持的背景仍属本阶段。</div>
<p><a href="observations.json">观测分组与逐帧记录 ↗</a></p></section>
<h2>训练结构　可见性损失的位置偏导</h2><div class="flow" aria-label="训练对照与验证流程">
<div><b>全量场景观测</b>199 个时刻 · 三相机<br>背景证据 · 激光 · 轮廓</div><span>→</span>
<div><b>可见性损失</b>车身覆盖<br>车外排斥与边缘保护</div><span>→</span>
<div><b>两组均联合优化 RGB</b>对照组　尺度与不透明度<br>位置组　另加局部位置梯度</div><span>→</span>
<div><b>独立加载断点</b>原景 · 删除 · 横移<br>几何、实拍与感知指标</div></div>
<h2 id="test">01　位置梯度能否改善越界和画质</h2>
<p>14 辆车，90 个车次画面。两组从相同种子开始，采样顺序、逐列曝光、学习率、增密和剪枝配置一致。两组原有损失都能调整位置。唯一变量是可见性损失对车辆局部中心的偏导能否参与更新。</p>
<p class="small">差值为位置组减对照组。百分数差值用百分点。按车辆等权平均，95% 区间来自 10,000 次逐车配对重采样。各项单独统计有效车辆数，空值显示为“—”。</p>
<h3>几何与覆盖</h3>{block(geo)}
<p>车外占用是车辆轮廓外 9 格内、背景语义区域的目标车可见贡献。未知区域单列。回波前遮挡在近车有效激光射线上单独计算，累计保守深度界限前的目标车不透明度。每格取原生分辨率下的 2 × 2 像素。</p>
<p><b>a3 黑车与 a9 白色 Mazda 合计贡献了车外占用净改善的 80.4%，以及回波前遮挡净改善的 81.8%。</b>按逐车差值的代数和分解，保留所有车辆。a3 的车外占用从 63.95% 降至 59.87%，同时边缘覆盖下降 0.53 个百分点。除 a3 和 a9 外的 12 辆车的车外占用平均只下降 0.11 个百分点。</p>
<h3>实拍画质</h3>{block(color)}
<p>沿用原有 AlexNet LPIPS、PSNR 和亮度 SSIM。车身评价把掩膜外区域填为中灰，周边评价保留完整裁剪框。90 个画面均达到 128 个有效几何格的门槛。RGB 误差为 8 位色阶下的每通道平均绝对误差。</p>
<h3>删除与横移</h3>{block(edit)}
<p>每组渲染 90 次删除和 166 次通过碰撞筛查的 0.75 米横移。删除检查覆盖靠近轮廓的背景与未知区域。原位误差比较横移与删除后的同一片区域。横移遮挡检查区统计合成后的可见贡献。</p>
<p>原位占用上升的 3 辆车为 a10、a3 和 a9，其余 8 辆持平。a10 由 7.934% 升至 8.417%，占原位占用净增量的 91.6%。</p>
<details><summary>逐车差值</summary>{per_actor()}</details>
<section id="cases"><h2>02　两个灰斑窗口的原生渲染</h2>
<p>两组的车辆在 611 步仍明显偏暗。删除目标车后，13 个有原灰斑像素的画面中，这些坐标的 RGB 误差逐帧都下降，说明当前遮挡在两处误差中作用很大。</p>
<p>沿用冻结 20K 标出的坐标，逐帧对照 611 步模型。原灰斑像素全部计入，包含移除目标后几何支撑不足的位置。两个窗口分别按像素合并，目标车辆贡献达到 50% 计为主导。</p>
<label><input type="checkbox" checked> 显示原灰斑位置框</label>
{case('a17','右前第 58 帧 · a17 深色轿车',note17)}
{case('a1','左前第 172 帧 · a1 白色工程车',note1)}
</section>
<h2 id="grad">03　灰斑区域收到多少直接监督</h2>
<p>每个原灰斑坐标映射回 480 × 320 训练网格，同帧落在同一格的像素只计一次。将第 611 步的两个断点带回各帧相机，在标注时间重新计算原有排斥损失，超出容许值才计为超限。</p>
{pressure()}
<p>工程车窗口的 166 个超限位置全部来自弱轮廓。深色轿车位置组的 135 个超限位置中，有 125 个来自弱轮廓，9 个来自多帧轮廓，1 个来自激光。弱轮廓允许最多 50% 的可见动态贡献，多帧轮廓允许 20%。这里的超限统计使用全部车辆的合成贡献或激光前缀，按标注时间重算，训练采样还带有随机时间偏移。</p>
<h3>车身与车外的位置梯度</h3>
<p>在位置组的 {g['both']} 个两项都非零的步骤中，车外排斥梯度与车身覆盖梯度的范数比中位数为 <b>{stats(g['free_body_median'],100,2)}</b>。每步先在全部车辆局部中心上分别取 L2 范数，再求比值。表中“传入位置”指新增梯度非零的步数。</p>
{diagnostic()}
<h3>同一高斯在两组训练后相距多远</h3>
{displacement()}
<p>按原始唯一编号匹配两组都保留的点，核对车辆身份，排除新生子点。距离以车辆局部坐标计算。所有动态对象包含 16 个独立节点。该距离只表示两组分化程度。</p>
<p>两项都非零时，左前相机的梯度比中位数只有 0.080%，右前为 5.56%。该比值描述整幅图像，不能直接当作某个高斯的更新比例。</p>
<p>可见性项沿用原身份损失的预热权重，0.1 × min(步数 / 2000, 1)。第 611 步的有效系数为 0.03055。位置偏导不直接进入相机、位姿、静态高斯、颜色或增密的屏幕梯度。两组使用原生优化器的学习率和约束。</p>
<details><summary>首次增密前的车辆局部中心位移</summary>{movement()}</details>
<div class="summary">{decision}</div>
<h2 id="audit">04　训练与恢复记录</h2>
{ledger()}
<p>第 500 步 RGB 升至 960 × 640，几何监督保持 480 × 320。每组实际采到 597 张不同图像。位置组从第 600 步完整恢复，核对 {T['replay']['verification']['tensors']} 个张量和 {T['replay']['verification']['arrays']} 个数组，重放 11 步，最大损失绝对差 {T['replay']['max_abs_loss_error']:.3g}。两组评价均使用原始短测第 611 步断点。</p>
<details><summary>文件校验摘要</summary><p class="digest">冻结 20K　{e['protocol']['frozen']}<br>对照组　{T['shape']['checkpoint']}<br>位置组　{T['center']['checkpoint']}<br>指标　{sha(blob)}</p></details>
<a href="README.md">复现说明 ↗</a>
<footer><b>免责声明</b>　本轮使用同一场景、单个随机种子，评价画面参与训练。短测只覆盖首次动态增密与部分预热，区间反映逐车差异，不能衡量跨随机种子或跨场景波动。两组灰斑全像素评分与上一轮限制背景覆盖的临时回放口径不同。观测分类为只读核验，第三、四类统计仅针对选定的编辑射线。没有据此重写掩膜或开展外观补全训练。短测结果不能外推到 10K、20K 或仿真闭环。</footer></main></body></html>"""
(H/'report.html').write_bytes((page+'\n').encode())
