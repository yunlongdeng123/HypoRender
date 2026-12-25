from anchor import *
def buttons(key,title,options):
    return '<div class="row" id="'+key+'"><small>'+title+'</small>'+''.join(f'<button type="button" value="{k}">{v}</button>' for k,v in options)+'</div>'
def main():
    result=read(REC/'comparison.json')
    decision=read(REC/'decision.json')
    review=read(REC/'review.json')
    assert not decision['adopt'] and not decision['clip']
    labels=result['variants'];a,b=labels
    assert [result['matched'][j]['both'] for j in labels]==[965,813]
    notes={}
    def view(t,i,k):return next(r for r in result['views'][t] if r['raw']==i and r['k']==k)
    for i in FOUR+[134]:
        notes[i]=['左前没有 a3 的可见贡献，删车前后逐像素相同。']
        for k in (1,3):
            if i==134 and k==1:notes[i].append('');continue
            r=view(a,i,k);s=view(b,i,k)
            notes[i].append(f'路面强遮挡 {r["strong"]} → {s["strong"]} / {r["n"]}，车身核心低覆盖 {r["core_low"]} → {s["core_low"]} / {r["vehicle_core"]}。')
    table=''
    for p,q in zip(result['pairs'][a],result['pairs'][b]):
        i=p['raw'];u=view(a,i,3);v=view(b,i,3)
        table+=f'<tr><td>raw{i:03}</td><td>{p["both"]} / {p["n"]}</td><td>{q["both"]} / {q["n"]}</td><td>{u["strong"]} → {v["strong"]} / {u["n"]}</td><td>{u["road_depth"]["mean"]:.2f} → {v["road_depth"]["mean"]:.2f}</td><td>{u["core_rgb"]["mean"]:.2f} → {v["core_rgb"]["mean"]:.2f}</td></tr>'
    panel=buttons('time','时刻',[(i,f'raw{i:03}') for i in FOUR+[134]])+buttons('view','机位',enumerate(['左前','正前','右前']))+buttons('layer','内容',enumerate(['画面比较','可见权重','阴影与删车','分层贡献']))
    tiles='<figure><canvas width="480" height="320"></canvas><figcaption></figcaption></figure>'*4
    script='const notes='+json.dumps(notes,ensure_ascii=False)+';'+(HERE/'viewer.js').read_text()
    head=(HERE/'style.css').read_text()
    body=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Scene 065 · a3 遮挡诊断</title><style>{head}</style></head>
<body><main><nav><span>HYPORENDER　/　SCENE 065　/　5K</span><span class="flag">四时刻复测 · 不采用尺度硬截断</span></nav>
<h1>车身高斯遮住了真实可见的路面</h1>
<p>右侧黑色轿车 a3 的显式阴影强度为零。把车身高斯的每个主轴标准差限制在 10 cm，能去掉本轮强遮挡，却损失了 152 个原本双目可见的车身点。保留原断点，下一步针对错误遮挡施加局部约束。</p>
<div class="cards"><div class="card"><small>激光支持的路面强遮挡 · 6,295 处</small><b>145 → 0</b><small>四时刻，正前与右前合计</small></div>
<div class="card"><small>车身双目覆盖 · 969 个共视点</small><b><i>99.6% → 83.9%</i></b><small>965 → 813 个，四个时刻均下降</small></div>
<div class="card"><small>双目都覆盖且深度在容差内</small><b><i>522 → 188</i></b><small>分母固定为 969 个共视点</small></div></div>
<h2>同一时刻查看车身与背景</h2>
{panel}<p class="note" id="info" aria-live="polite"></p><div class="compare">{tiles}</div>
<div class="legend"><span style="color:#69ff85">● 激光共视车身</span><span style="color:#40d4e9">● 路面前景权重低于 0.1</span><span style="color:#f5b532">● 0.1 至 0.5 以下</span><span style="color:#ff677e">● 至少 0.5</span></div>
<p class="note">彩色点叠加在实拍上，表示原始 5K 对应位置的诊断。可见权重图越亮，a3 对该像素的贡献越大。raw134 为晚段右前专项样本。</p>
<h2>四个时刻，逐个复核</h2>
<div class="scroller"><table><thead><tr><th>留出时刻</th><th>原始双目覆盖</th><th>限幅双目覆盖</th><th>右前路面强遮挡</th><th>右前路面深度 MAE · m</th><th>右前车身 RGB MAE</th></tr></thead><tbody>{table}</tbody></table></div>
<p>按实测深度判断前后关系。raw094 右前有 133 / 1,879 个路面点受到强遮挡，深度容差放宽一倍仍为 133 个。四时刻的 145 个强遮挡点中，有 31 个距实拍车辆语义边界至少 10 像素。限幅后仍有 1,152 个路面点的前景权重至少为 0.1。</p>
<div class="panel"><h3>在两组都能看见的 813 个车身点上，深度仍然退步</h3>
<div class="scroller"><table><thead><tr><th>四时刻共视点</th><th>原始 5K</th><th>10 cm 上限</th></tr></thead><tbody>
<tr><td>正前光轴深度绝对误差均值 / P95</td><td>0.204 / 0.527 m</td><td>0.448 / 0.892 m</td></tr>
<tr><td>右前光轴深度绝对误差均值 / P95</td><td>0.321 / 0.658 m</td><td>0.502 / 0.952 m</td></tr>
<tr><td>两机位有符号深度误差之差的绝对均值</td><td>0.165 m</td><td>0.073 m</td></tr></tbody></table></div>
<p>两机位的误差更接近了，但各自偏离激光测量的幅度更大。选方案时必须同时看实测误差、双目一致性和覆盖率。</p></div>
<h2>为什么会遮错</h2>
<p>冻结路面监督 5K 后，a3 有 73,242 个高斯。只看四时刻右前的 141 个强遮挡点，单车投影分解给出以下结果。两行分别按中心位置、三维尺度分组，同一个核可以同时属于两行。</p>
<div class="panel"><div>中心仍投影在 a3 车身上的高斯，占光学厚度的 <b>88.1%</b></div><div class="bar"><div style="width:88.1%"></div></div><div>至少一条主轴标准差达到 20 cm 的高斯，占光学厚度的 <b>81.2%</b></div><div class="bar"><div style="width:81.2%"></div></div>
<p>raw094 右前的单车投影复现 133 个强遮挡。只去掉位姿残差后仍有 137 个。显式阴影关闭前后，17 个视图的 RGB 完全相同。</p></div>
<p>原路面候选只把新增颜色梯度传给静态层。侧摄的车框与路面语义冲突像素仍被联合 RGB 和动态不透明度监督排除。原有投影约束主要限制三维框投影矩形以外的区域，框内的路面缺少直接的前景约束。</p>
<h2>车辆已删除，背景支撑仍需检查</h2>
<div class="flow"><div>场景轨迹与编辑名单<br><small>保留 / 删除 a3</small></div><span>→</span><div>世界状态<br><small>身份、姿态、占用</small></div><span>→</span><div>三目高斯渲染<br><small>车身、静态、阴影</small></div><span>→</span><div>激光同点核对<br><small>遮挡、深度、覆盖</small></div></div>
<p>四时刻的三维框中心探针均从仅命中 a3 变为无命中。自车与其他对象的碰撞查询保持相同。17 个视图里删除后的 a3 可见权重都为零，两组删车 RGB、深度、不透明度及静态层逐项一致。左前保留与删除画面完全相同。</p>
<p>四时刻正前及右前，9,438 个其他车辆激光点上未出现 a3 强遮挡。其他车辆语义与框交集内有 2,937 / 65,256 个像素在删车后变化超过 5 灰度级，a3 框外扩 7 像素之外有 2,634 / 1,082,086 个像素达到同样变化。前后遮挡变化和标签边界都需纳入解释。</p>
<div class="scroller"><table><thead><tr><th>跨帧路面证据</th><th>原车身核心</th><th>有后方路面支持</th><th>删车后不透明度低于 0.5</th><th>有覆盖且深度吻合</th></tr></thead><tbody>
<tr><td>四时刻 · 正前和右前</td><td>57,599</td><td>9,566</td><td>1,236 / 9,566</td><td>5,473 / 9,566</td></tr>
<tr><td>晚段五时刻 · 右前</td><td>89,654</td><td>12,163</td><td>9,035 / 12,163</td><td>1,611 / 12,163</td></tr></tbody></table></div>
<p>从 160 个训练时刻提取实测静态路面，排除与目标相隔不足 5 帧的观测。要求同一投影像素有至少两个相隔 5 帧的观测支持相近深度，位置在车身后方。晚段支持区有 74.3% 的像素在删除后不透明度低于 0.5。四时刻按相机拆分，正前低覆盖为 0 / 4,433，右前为 1,236 / 5,133。右前未编辑的路面参照区也有 18,414 / 30,107 处低覆盖，说明还要检查右前静态层整体的支撑。各区的距离和视角分布不同，不能直接相减估算删车效应。未获支持的区域单列。</p>
<h2>晚段右前独立复核</h2>
<p>raw119、134、154、174、194 各取右前。原始 5K 有 2,636 / 12,881 个激光路面点被强遮挡。限幅后降至 0，路面深度 MAE 从 2.72 降至 1.58 m，车身核心 RGB MAE 从 9.35 升至 17.64。直接删车后，原本已可见路面的深度 MAE 为 0.56 m。</p>
<h2>下一步只验证一项训练改动</h2>
<p>保持物理视场、轨迹、光栅器和静态路面监督不变。仅在训练帧中，对激光与相机都确认可见的路面，抑制实测路面之前的车辆可见权重。保留车身正样本和现有身份约束。先复测四个留出时刻，同时检查车身深度与双目覆盖，达标后再进入连续短片。当前不扩到 35K。</p>
<hr><h3>复核依据</h3>
<p class="note">原始组为带静态路面监督的物理视场 5K。限幅只影响 a3 的 33,079 个高斯，中心、旋转、颜色、不透明度参数及其他对象保持原值。两个 GPU 任务分别用时 {result['timing'][a]['total_s']:.1f} 和 {result['timing'][b]['total_s']:.1f} 秒，包含加载及导出，两组训练更新均为 0。原组对 22 张历史保留及删车画面的复放逐像素相同。</p>
<p class="note">同一原始时刻，使用各相机的物理标定、曝光位姿与 480 × 320 栅格，激光投影补偿读出和车辆运动。路面按每个机位每像素保留最近的有效回波，车身按相同激光编号配对。路面强遮挡取早于实测光轴深度减容差的 a3 可见权重下界至少 0.5。容差为 0.15 m 加实测深度的 2.5%。车身双目覆盖要求两机位同点的 a3 权重均至少 0.5。深度误差只比较共同成功点，覆盖率另计。RGB 采用 8 位通道均值，车身核心取语义与 a3 标签交集向内收缩 2 像素。</p>
<p><a href="records/comparison.json">逐视图对照</a>　<a href="records/footprint.json">投影分解</a>　<a href="records/review.json">同点深度与背景</a>　<a href="README.md">复现说明</a></p>
<p class="note">免责声明　这是单场景、单车、四个留出时刻与五个晚段右前样本的诊断。光学厚度分解采用独立车身投影。光轴深度为可见权重一阶矩，跨帧路面支持不保证删车后一定可见。未取得编辑后的实拍真值，未做连续短片、正式全量、移动、加塞或闭环验收。</p></main><script>{script}</script></body></html>"""
    (HERE/'index.html').write_text(body,encoding='utf-8')
if __name__=='__main__':main()

