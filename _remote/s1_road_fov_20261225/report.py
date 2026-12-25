"""Render the offline report from lightweight evidence; no network or training dependency."""
from pathlib import Path
import json,hashlib,html
root=Path(__file__).resolve().parent
read=lambda f:json.loads((root/'records'/f'{f}.json').read_bytes())
for k,digest in read('verified')['records'].items():
    assert hashlib.sha256((root/'records'/k).read_bytes()).hexdigest()==digest,k
p=read('pair');visual=p['visual'];g=p['groups'];veh=g['vehicle'];h=read('history_pair');r=h['regions']['right_late']
e=read('extended')['groups'];f=read('five_pair');fig=read('figures');gap=read('gap_all')['groups'];a=read('optimization')
job=read('trial');run=job['run'];smoke=run['smoke'];v=read('vegetation')['groups'];notes=read('conclusions')
def show(x,n=2):
    return '—' if x is None else f'{x:.{n}f}'
def join(x,n=2):
    return ' → '.join(show(z,n) for z in x)
def signed(v,n=2):
    return f'{v:+.{n}f}'
def change(z,n=2,higher=False):
    return '<span class="'+('good' if (z>0)==higher else 'warn')+'">'+signed(z,n)+'</span>'
def ci(x,n=2):
    return '—' if x is None else '［'+'，'.join(signed(z,n) for z in x)+'］'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{k}</th>' for k in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def note(k):return '<p>'+html.escape(notes[k])+'</p>'
def title(i,name):
    return f'<div class="key">{i}</div><h2>{name}</h2>'
cameras=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']
cn=['左前','正前','右前']
def visual_stats():
    out=[]
    for lab,key in [('全三目','all'),*zip(cn,cameras),('左前 · 前段',cameras[0]+'_0_100'),('左前 · 后段',cameras[0]+'_100_199'),('右前 · 前段',cameras[2]+'_0_100'),('右前 · 后段',cameras[2]+'_100_199')]:
        a=visual[key];t=a['psnr']
        out.append([lab,t['n'],join(t['mean']),change(t['delta'],2,True),ci(t['ci']),t['higher'],join(a['ssim']['mean'],4),join(a['lpips']['mean'],4)])
    return table(['机位','图数','PSNR ↑','Δ dB','95% 区间','提升图数','SSIM ↑','LPIPS ↓'],out)
def actor_table(rows):
    vals=[]
    for name,k in rows:
        x=g[k];m=x['residual'];px=x.get('px',{})
        vals.append([name,x['units'],join(x['mae']['mean'][1:]),join(m['mean'][1:]),change(m['delta']),ci(m['ci']),(' → '.join(map(str,px['matched'][1:]))+' / '+str(px['eligible'])) if 'matched' in px else '—'])
    return table(['共视区域','单元','RGB MAE ↓','实拍色差残差 ↓','Δ 残差','95% 区间','配准成功'],vals)
def common():
    b=veh['px'];o=veh['px_pair']
    return table(['共同成功样本','样本数','FOV 均值','路面组均值','FOV P95','路面组 P95','配对均值差区间'],[[lab,k['common'],*[show(a) for a in k.get('mean',[None,None])[-2:]],*[show(a) for a in k.get('p95',[None,None])[-2:]],ci(k.get('ci'))] for lab,k in [('两种模型及实拍',b),('两种模型',o)]])
def five():
    rows=[]
    for lab,k in zip(['全三目',*cn],['all','left','front','right']):
        z=f['visual'][k]
        rows.append([lab,*[show(z[q]['psnr']) for q in ('legacy','fov','road','omni')],signed(z['road']['psnr']-z['omni']['psnr']),*[show(z[q]['ssim'],4) for q in ('fov','road','omni')]])
    return table(['原表口径','旧 S1','物理 FOV','路面组','OmniRe','路面 − OmniRe','FOV SSIM','路面 SSIM','OmniRe SSIM'],rows)
def five_geo():
    b=f['registration']['all']
    return table(['方法','车身 MAE','车身残差','静态 MAE','静态残差','配准成功','共同偏移均值'],
      [[lab,*[show(f['groups'][k][z][i]) for k in ('vehicle','static') for z in ('mae','residual')],str(b['matched'][i])+'/'+str(b['eligible']),show(b['mean'][i]) if b.get('mean') else '—'] for i,lab in enumerate(['实拍','旧 S1','物理 FOV','路面组','OmniRe'])])
def long():
    v=e['vehicle']
    return table(['方法','车身 MAE','车身残差','静态残差','配准成功','偏移均值','P95'],
        [[lab,show(v['mae'][i]),show(v['residual'][i]),show(e['static']['residual'][i]),str(v['matched'][i])+'/'+str(v['eligible']),show(v.get('mean',[None]*6)[i]),show(v.get('p95',[None]*6)[i])] for i,lab in enumerate(['实拍','旧 S1 5K','S1 35K','OmniRe 40K','物理 FOV 5K','路面组 5K'])])
def areas():
    return table(['机位与时段','候选占比','候选 Δ MSE','候选区间','其余 Δ MSE','整图 Δ MSE','候选改善帧'],
        [[name,show(d['area']*100)+'%',change(d['candidate']['delta']),ci(d['candidate']['ci']),change(d['rest']['delta']),change(d['total']['delta']),str(d['candidate']['better'])+'/'+str(d['n'])] for name,k in [('左前全段','left_all'),('右前全段','right_all'),('右前前段','right_early'),('右前后段','right_late')] for d in [h['regions'][k]]])
def history():
    return table(['旧规则有深度匹配的相机','点次','FOV MAE','路面 MAE','帧等权变化','帧等权区间','远时刻检索 MAE'],
       [[n,f"{d['sites']:,}",*[show(x) for x in d['pooled']],change(d['paired']['delta']),ci(d['paired']['ci']),show(d['distant_replay']['distant_candidate_mae'])] for n,k in [('无确认','no_confirmed'),('仅正前','front_only'),('仅右前','right_only'),('正前与右前','both'),('全部','all')] for d in [h['strata'][k]]])
def extra():
    return table(['候选训练观测','点次','满 30 点的帧数','点等权 MAE','帧等权 MAE'],
        [[name,f"{d['sites']:,}",d['frames30'],join(d['pooled']) if 'pooled' in d else '—',join(d['mean']) if 'mean' in d else '—'] for name,k in [('无同点匹配','no_match_any'),('有近邻帧','near_any'),('只有远帧','far_only_any'),('只有远帧，排除 a3','far_only_others'),('仅远帧，排除 a3 且视差足够','far3_angle_only_others'),('全部非 a3','all_others')] for d in [h['extra'][k]]])
def vegetation():
    rows=[]
    for label,k in [('前段植被','vegetation'),('前段其他静态背景','other_static')]:
        d=v['early'][k]
        for text,id in [('无同机位匹配','zero'),('1–2 次','one_two'),('至少 3 次','three_plus'),('至少 3 次远帧匹配','three_far')]:
            z=d['support'][id]
            m=z.get('pooled',[])
            rows.append([label,text,f"{z['n']:,}",join(m[:2]) if m else '—',show(m[2]) if len(m)>2 else '—'])
    return table(['左前 raw004–099','训练支持','点次','FOV → 路面 MAE','同点训练颜色 MAE'],rows)
actors=sorted([k for k in g if k.startswith('a') and k[1:].isnumeric()],key=lambda a:int(a[1:]))
px=veh['px'];al=h['alignment']
doc=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>物理视场与路面监督 · Scene 065</title><link rel="stylesheet" href="style.css"></head><body><main>
<header><div class="key">HYPORENDER　/　SCENE 065　/　S1 · 5K</div><h1>{html.escape(notes['headline'])}</h1>
{note('verdict')}<div class="cards"><div>三目留出 PSNR ↑ · dB<b>{join(visual['all']['psnr']['mean'])}</b>同一批 117 张图</div>
<div>右前后段 PSNR ↑ · dB<b>{join(visual['CAM_FRONT_RIGHT_100_199']['psnr']['mean'])}</b>19 个时刻</div><div>车身色差残差 ↓<b>{join(veh['residual']['mean'][1:])}</b>54 个共视单元</div></div>
<nav class="nav"><a href="architecture.html">监督规则的来源</a><a href="#compare">图像对照</a><a href="#held">留出评测</a><a href="#consistency">跨视角一致性</a><a href="#omni">OmniRe 对照</a><a href="#mechanism">同点复核</a><a href="#execution">执行与校验</a></nav></header>
<section>{title('01　/　实验设计','只改变静态高斯能收到的路面颜色梯度')}
<div class="architecture"><div><b>原三目训练图</b>160 时刻 × 3 路</div><span>→</span><div><b>原联合 RGB 与身份监督</b>旧规则保持不变</div><span>→</span><div><b>原有梯度分配</b>车辆、环境、静态层</div><span>→</span><div><b>物理 FOV</b>从零训练 5K</div></div>
<div class="architecture"><div><b>左右相机</b>框内被排除的像素</div><span>→</span><div><b>路面语义 + 深度验证</b>剔除车辆与归属不清的激光点</div><span>→</span><div><b class="key">新增静态图像 L1</b>对照组关闭该项</div><span>→</span><div><b>仅静态层</b>加入原梯度</div></div>
<p>两组共用物理视场光栅器。候选像素处于已建模车辆投影框内，11×11 邻域都属于有效路面，5×5 邻域有路面深度，且未发现可见车辆或归属不清的激光回波。左前补回 86,224 像素，右前补回 1,933,201 像素，正前保持原路径。</p>
<p>新增项按全图 3×320×480 归一化，权重 0.8，比较静态层渲染与相机原始 RGB。原有有效性掩码、SSIM、深度、身份权重、增密日程和学习率保持不变。共享场景改变后，后续训练仍可能间接改变车辆外观和几何。</p>
</section><section id="compare">{title('02　/　原机位复核','切换同一时刻的训练对照、实拍和筛选区域')}
<div id="scenes" class="interactive"></div><div class="interactive"><label>左图　<select id="lhs" aria-label="左图"></select></label><label>右图　<select id="rhs" aria-label="右图"></select></label><button id="swap">交换</button><button id="restore">训练对照</button></div>
<div class="labels"><span id="lname"></span><span id="rname"></span></div><canvas id="pair" width="960" height="320" aria-label="并排对照"></canvas>
<div class="muted" id="caption"></div><p class="muted">筛选示意中黄色为车框内路面，红色为其他排除区域，绿色为植被，蓝色为天空。正前筛选图仅用于演示侧视规则。右前另有删除黑色轿车 a3 的辅助渲染。</p>{note('images')}</section>
<section id="held">{title('03　/　39 个共同留出时刻','三目画质与分区域误差')}
<p>数值顺序为物理 FOV → 路面组。差值取路面组减物理 FOV。前段为 raw000–099，后段为 raw100–198。PSNR 和 SSIM 越高越好，LPIPS 越低越好。</p>{visual_stats()}
<p class="muted">分辨率统一到 832×480，先双线性缩放至 832×555，再截取第 38 至 517 行。95% 区间使用 10 个原始时刻为一块的配对重采样，重复 5,000 次，同一时刻的相机和目标一起抽取。</p>
<h3>改善发生在补回的区域吗？</h3>{areas()}
<p class="muted">留出图按相同规则单独计算候选区。各区平方误差均除以整幅图的像素数，可直接相加。误差单位为灰度级平方。候选区也包含训练时未见的留出像素。</p>{note('quality')}</section>
<section id="consistency">{title('04　/　三目一致性','车身与静态表面分开比较')}
<p>对相同激光点补偿相机曝光时刻和车辆运动，按时刻、相机对和目标组成单元，至少 30 个共视点才纳入。重点比较模型和实拍的<strong>跨相机有符号色差之差</strong>，逐通道取绝对值再平均。仅比较两路 RGB 距离会把过度平滑误判为一致。</p>
{actor_table([('车身','vehicle'),('正前与右前','vehicle_FR'),('左前与正前','vehicle_LF'),('剔除 a19','without_a19'),('剔除 a19 和 a7','without_a19_a7'),('静态','static'),('静态 · 正右','static_FR'),('静态 · 左正','static_LF')])}
<details><summary>逐车结果与车辆等权结果</summary>{actor_table([(k,k) for k in actors])}<p>每辆车内部先求平均，再对八辆车等权，车身残差为 {join(p['actor_equal']['residual']['mean'][-2:])}。</p></details>
<h3>二维双向配准</h3><p>有可用输入的 48 个车身单元中，实拍成功 {px['matched'][0]} 个，物理 FOV 成功 {px['matched'][1]} 个，路面组成功 {px['matched'][2]} 个。仅前者成功 {veh['px_pair']['fov_only']} 个，仅后者成功 {veh['px_pair']['road_only']} 个。偏移单位为画布像素。</p>{common()}{note('consistency')}
</section><section id="omni">{title('05　/　原表与长训练参照','同一步数与同一训练划分分开看')}
<p>固定原表 raw004、039、119、134、194。四个方法均取 5K，三摄 15 张。S1 留出这些时刻，OmniRe 使用全部 199 个时刻拟合。</p>{five()}
<h3>剔除天空后的 PSNR</h3>{table(['机位','物理 FOV','路面组','OmniRe','路面组 − OmniRe'],[[n,show(gap[k+'_fov']['non_sky']),show(gap[k+'_road']['non_sky']),show(gap[k+'_road']['non_sky_omni']),signed(gap[k+'_road']['non_sky_gap_db'])] for k,n in zip(('left','front','right'),cn)])}
<h3>同一批 5K 画面上的共视比较</h3>{five_geo()}<p class="muted">车身 7 个单元、静态 10 个单元。含实拍的五方共同配准成功 {f['registration']['all']['common']} 个。小样本只作定位参考。</p>
<h3>39 个留出时刻与已存长训练结果</h3>{long()}<p class="muted">所有方法及实拍共同成功 {e['vehicle']['common']} 个车身单元，均值和 P95 只在这个交集计算。S1 35K 与 OmniRe 40K 用作长训练参照，本轮没有向 35K 续训。</p>{note('omni')}</section>
<section id="mechanism">{title('06　/　同一表面的训练证据','右前路面有没有收到来自同机位的颜色？')}
<p>将后段 19 个留出时刻有实测中心深度的 60,819 个路面采样点反投影，回查 480 张训练图。深度误差须低于 0.15 米加距离的 2.5%。前两列 MAE 按点等权，变化及其区间按帧等权，单位为 0–255 的 RGB 灰度级。</p>{history()}
<p class="muted">远时刻检索只统计至少有三次右前新增匹配且时刻差超过 10 帧的子集。它利用留出深度进行查询，仅用于估计训练图可提供的颜色信息。</p>{extra()}
<p class="muted">近邻指时刻差不超过 10 帧。最后的视差筛选要求至少三次远帧匹配且观察方向改变超过 1°。点次可重复，未匹配也可能来自稀疏深度。</p>{note('mechanism')}
<h3>删除 a3 后，原本可见的路面更接近实拍</h3><p>固定右前 raw119、134、154、174、194 的 80,544 个框内候选路面像素，只改变渲染中的 a3。相对同一张原始实拍的帧等权 MAE 从 <strong>14.44 降到 7.60</strong>。只取中心有深度的 13,787 个像素，结果为 14.41 → 7.41。其他车辆框的候选路面同期为 19.61 → 18.14。下一步应区分车辆透明度外溢、错误遮挡和关联阴影。</p><details><summary>纹理配准与删除 a3 的逐帧检查</summary>
<p>在路面区域内用实拍选取亮度标准差至少 5 的 11×11 纹理块，每 5 像素取一点。用去均值归一化互相关在 ±4 像素搜索，拒绝边界峰值、相关低于 0.65 及双向偏差超过 1 像素的匹配。相对实拍有 {al['eligible']} 个候选，两组分别成功 {al['matched'][0]} 和 {al['matched'][1]} 个，共同成功 {al['common']} 个。共同成功的帧等权偏移为 {join(al.get('mean',[None,None]))} 原生像素。</p>
{table(['右前时刻','框内候选路面像素','删除后路面变化 MAE','a3 车辆像素','删除后车辆变化 MAE'],[[str(q['raw']),q['a3_road']['n'],show(q['a3_road'].get('mae')),q['a3_vehicle']['n'],show(q['a3_vehicle'].get('mae'))] for q in al['delete']])}
<p class="muted">删除后差值包括遮挡变化和关联阴影，衡量候选区域对车辆编辑的敏感性。</p></details>
<h3>左前的已监督植被</h3>{vegetation()}<p class="muted">前 20 个留出时刻在原生 480×320 查找具有中心深度的有效背景，比较同一批点。最后一组与前三组有重叠。</p>{note('vegetation')}</section>
<section id="execution">{title('07　/　训练与复核','正式训练与工程短测分账')}
<p>真实短测累计 {smoke['cuda']:.1f} 秒 GPU 训练，另计恢复重放 {smoke['replay_cuda']:.1f} 秒。第 600 步保存后核对 {smoke['full_restore']['tensors']} 个张量与 {smoke['full_restore']['arrays']} 个数组，重放 11 步损失最大差 {smoke['max_drift']:.7f}。检查第 2,001 步的阶段入口、18 张留出图和 a9 删除。</p>
<p>正式训练从相同种子独立执行 2,000 + 3,000 步，4,000 步启用阴影。5,000 次采样的时刻、相机和时间扰动与物理 FOV 基线逐项一致。GPU 训练计时 {run['formal_cuda']/60:.1f} 分钟，峰值分配 {max(run[k]['peak'] for k in ('first','second'))/1024:.2f} GiB。训练计时不含启动、装载、保存和评测。</p>
{table(['机位','采样步数','新增损失生效步数','覆盖训练图','每千步静态路面 MAE'],[[title0,q['samples'],q['n_active'],q['active_views'],' / '.join(show(b,1) for b in q['mae_by_thousand'])] for title0,key in zip(cn,cameras) for q in [a['by_camera'][key]]])}
<p class="muted">这里的训练 MAE 用新增像素计算，包含采样时的时间扰动，各千步所见训练图有所不同。留出评测使用原轨物理相机。</p>{note('next')}
<nav class="nav">"""+''.join(f'<a href="records/{k}.json">{n}</a>' for k,n in [('pair','配对明细'),('five_pair','五时刻'),('extended','长训练交集'),('history_pair','路面回查'),('vegetation','植被回查'),('deletion','删车对照'),('optimization','采样核验'),('trial','训练及云端校验'),('verified','摘要清单')])+"""</nav></section>
<footer><strong>免责声明</strong>本轮为单场景、单种子的 5K 诊断。两组初始点云、筛选顺序和其余参数摘要一致，初始坐标的字节摘要不同，相对同一坐标参考的差异上界为 7.11×10⁻¹⁵ 个模型单位。实拍与旧版配准复算最大浮点差 8.44×10⁻¹⁵ 像素，按 10⁻¹² 容差核验。删除 a3 的对照同时改变遮挡和阴影，不能归因到单一分支。时间块区间反映当前行程的波动。双向偏移是二维配准结果，不能直接解释成三维表面误差。下游检测、跟踪、制动和闭环风险尚未在本轮复验。</footer></main></body></html>"""
script="""<script>
const data=__FIGURES__, camera={front:"正前",left:"左前",right:"右前"}, names=["实拍","物理 FOV 5K","路面组 5K","OmniRe 5K","筛选示意","路面组 · 删除 a3"];
const byId=n=>document.getElementById(n), l=byId("lhs"), r=byId("rhs"), c=byId("pair"), ctx=c.getContext("2d"), box=byId("scenes");
let now=4;
function options(node,selected,count){
 node.replaceChildren();
 names.slice(0,count).forEach((name,id)=>node.add(new Option(name,id)));
 node.value=selected<count?selected:2;
}
const images=data.map((s,i)=>{
 const im=new Image();
 im.onload=()=>{if(now===i)render()};
 im.onerror=()=>{if(now===i)byId("caption").textContent="对照图保存在优云实验目录的 figures 文件夹。"};
 im.src="figures/"+s.file;
 let b=document.createElement("button");
 b.textContent=camera[s.view]+" · "+String(s.raw).padStart(3,"0");
 b.onclick=()=>pick(i,Number(l.value),Number(r.value));box.appendChild(b);
 return im
});
function render(){
 const im=images[now], vert=innerWidth<660;
 c.width=vert?480:960;c.height=vert?640:320;
 byId("lname").textContent=(vert?"上图 · ":"")+names[l.value];
 byId("rname").textContent=(vert?"下图 · ":"")+names[r.value];
 c.dataset.raw=data[now].raw;
 c.dataset.ready="0";
 if(!im.complete||!im.naturalWidth){byId("caption").textContent=im.complete?"对照图请从实验目录的 figures 文件夹加载。":"正在读取对照图";return}
 ctx.drawImage(im,l.value*480,0,480,320,0,0,480,320);
 ctx.drawImage(im,r.value*480,0,480,320,vert?0:480,vert?320:0,480,320);
 byId("caption").textContent=camera[data[now].view]+"　raw"+String(data[now].raw).padStart(3,"0")+"　·　原生 480 × 320";
 c.dataset.ready="1";
}
function pick(i,x,y){
 now=i;
 Array.from(box.children).forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
 options(l,x,data[i].count);options(r,y,data[i].count);render();
}
byId("swap").onclick=()=>pick(now,Number(r.value),Number(l.value));
byId("restore").onclick=()=>pick(now,1,2);
l.onchange=r.onchange=render;window.addEventListener("resize",render);pick(4,1,2);
</script>""".replace('__FIGURES__',json.dumps(fig,ensure_ascii=False))
(root/'index.html').write_text(doc.replace('</body>',script+'</body>'),encoding='utf-8')

