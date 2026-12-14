from pathlib import Path
import json,html,os

from common import WS,LOCAL
ROOT=LOCAL

def build():
    collection=json.loads((ROOT/'collection.json').read_text(encoding='utf-8'))
    ids=collection['frame_ids']
    status=json.loads((ROOT/'status.json').read_text(encoding='utf-8'))
    n=len(ids)
    done=status['phase']=='GENERATION_AND_EVALUATION_COMPLETE'
    caption='生成与评价完成' if done else ('已停止，现场保留' if status['phase'].startswith(('FAILED','STOPPED')) else '真实GPU预检中' if 'SMOKE' in status['phase'] else '生成中')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>固定外观参考扩散 · 连续帧</title>
<style>:root{color-scheme:dark}body{background:#0c111b;color:#dce6f3;font:15px/1.55 system-ui,sans-serif;margin:24px auto;padding:0 20px;max-width:1480px}a{color:#8fc7ff}h1{font-size:25px}h2{font-size:19px}button,select,input{background:#182538;color:#e1eaff;border:1px solid #40516a;border-radius:7px;padding:7px;margin:3px}button{cursor:pointer}.bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{background:#141e2e;border:1px solid #293b50;border-radius:10px;padding:12px}.card p{margin:0 0 8px}img{width:100%;height:auto;background:#06090e}small,.muted{color:#9eafc6}svg{width:100%;max-width:960px;height:auto}table{border-collapse:collapse}th,td{padding:8px 12px;border-bottom:1px solid #334155;text-align:left}@media(max-width:700px){.grid{grid-template-columns:1fr}body{padding:0 12px;margin:12px auto}}</style>
<h1>固定外观参考扩散 · 连续帧</h1>
<p id="progress">__CAPTION__ __COUNT__/108 帧 · raw000–099 ＋ raw112–119</p>
<p><a href="../../editable_abc_20261128/evaluation_ABC/index.html">主评价页</a> · <a href="../S1_reference_conditions_20261204/index.html">原19帧 A–D 对照</a></p>
<div class="bar"><label>片段 <select id="window"><option value="opening">开头 · raw000–099</option><option value="removal">删除对照 · raw112–119</option></select></label><button id="play">播放</button><button id="prev">上一帧</button><button id="next">下一帧</button><input id="raw" type="number" value="0" min="0" max="119" style="width:78px"><span id="time"></span></div>
<input id="range" type="range" min="0" max="99" value="0" style="width:99%">
<div class="bar"><label>显示 <select id="field"><option value="joint">保留 A9 · 场景</option><option value="delete_a9">移除 A9 · 场景</option><option value="static">静态背景</option><option value="a20">A20 透明车辆</option><option value="a20_alpha">A20 透明度</option></select></label><span class="muted" id="note"></span></div>
<div class="grid"><div class="card"><p>固定外观参考扩散 C</p><a id="clink" target="_blank"><img id="c" width="480" height="320"></a></div><div class="card"><p>S1：D＋影域修正 · 最佳重建基线</p><a id="nlink" target="_blank"><img id="n" width="480" height="320"></a></div></div>
<h2>处理结构</h2><svg role="img" aria-label="当前帧的静态与车辆层和固定外观参考分别进入Qwen，经原生可见贡献合成后输出两种A9状态" viewBox="0 0 960 140"><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#8cb8ef"/></marker></defs><g fill="#1b2b43" stroke="#536d91"><rect x="5" y="10" width="185" height="45" rx="7"/><rect x="5" y="85" width="185" height="45" rx="7"/><rect x="265" y="35" width="190" height="70" rx="7"/><rect x="530" y="35" width="190" height="70" rx="7"/><rect x="795" y="35" width="160" height="70" rx="7"/></g><g fill="#deebff" text-anchor="middle" font-size="16"><text x="97" y="38">当前帧静态 / 车辆层</text><text x="97" y="113">固定路面 / 车辆参考</text><text x="360" y="65">Qwen-Image-2.1</text><text x="360" y="88">双层分别编辑 · 40步</text><text x="625" y="65">透明提取 / 同帧注册</text><text x="625" y="88">原生可见贡献合成</text><text x="875" y="65">保留 / 移除 A9</text><text x="875" y="88">连续帧回放</text></g><g fill="none" stroke="#8cb8ef" stroke-width="2" marker-end="url(#arrow)"><path d="M190 33H228V55H265"/><path d="M190 108H228V87H265"/><path d="M455 70H530"/><path d="M720 70H795"/></g></svg>
<p>沿用 C 的模型、最终提示词、固定参考、seed42 与采样设置。复用原49个完整帧及raw041静态预测，本轮补59帧、117次编辑。raw119 保留已认可整帧。</p>
<div id="videos">__VIDEOS__</div><div id="metrics">__METRICS__</div><div id="audit">__AUDIT__</div>
<p><a href="contract.json">执行协议</a> · <a href="status.json">执行状态</a> · <a href="collection.json">本地取回记录</a>__EVIDENCE__</p>
<p class="muted"><a href="delivery_complete.json">交付与电源状态</a> · 原199帧与历史条件队列保持收口。</p>
<p class="muted">免责声明：二维修复与可见贡献合成仍为当前场景的编辑预览；不据此认定隐藏几何、物理接地或跨场景时序已通过。</p>
<script>const available=__IDS__,q=id=>document.getElementById(id);let timer=null;function seq(){return available.filter(r=>q('window').value==='opening'?r<100:r>=112)}function stop(){clearInterval(timer);timer=null;q('play').textContent='播放'}function render(){const ids=seq();let r=Number(q('raw').value);if(!ids.includes(r))r=ids[0];q('raw').value=r;q('range').min=ids[0];q('range').max=ids[ids.length-1];q('range').value=r;const s=String(r).padStart(3,'0'),f=q('field').value;const c='frames/'+s+'/'+f+'.png',n='native_frames/'+s+'/'+f+'.png';q('c').src=q('clink').href=c;q('n').src=q('nlink').href=n;q('time').textContent='raw'+s+' · '+(r/10).toFixed(1)+'秒';q('note').textContent=r===119?'已认可整帧旁路':(r===56||r===57)?'ROI与完整RGBA输入路线边界':''}function step(d){const ids=seq();q('raw').value=ids[(ids.indexOf(Number(q('raw').value))+d+ids.length)%ids.length];render()}q('prev').onclick=()=>{stop();step(-1)};q('next').onclick=()=>{stop();step(1)};q('play').onclick=()=>{if(timer){stop();return}q('play').textContent='暂停';timer=setInterval(()=>step(1),100)};q('window').onchange=()=>{stop();q('raw').value=seq()[0];render()};q('field').onchange=render;q('raw').onchange=()=>{stop();render()};q('range').oninput=()=>{stop();q('raw').value=q('range').value;render()};document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});render();</script></html>'''
    metrics=''
    p=ROOT/'metrics/summary.json'
    if p.exists():
        x=json.loads(p.read_text(encoding='utf-8'))
        texture=json.loads((ROOT/'texture_metrics/summary.json').read_text(encoding='utf-8')) if (ROOT/'texture_metrics/summary.json').exists() else None
        metrics='<h2>108帧同域评价</h2><div style="overflow-x:auto"><table><tr><th>方案</th><th>道路色度差 ↓</th><th>道路亮度差 ↓</th><th>原始RGB时序差 ↓</th><th>高频时序差 ↓</th><th>车底轮廓IoU ↑</th><th>可见道路误差 ↓</th></tr>'
        for g,label in [('C','固定外观参考扩散'),('N','原生 S1 重建')]:
            t=next(v for v in x['road_temporal'] if v['group']==g and v['stage']=='joint' and v['window']=='all')
            v=next(v for v in x['visible_road_quality'] if v['group']==g and v['stage']=='joint' and v['window']=='all')
            a=next(v for v in x['actor_temporal'] if v['group']==g and v['window']=='all')
            z=next(v for v in texture['rows'] if v['group']==g and v['stage']=='joint' and v['window']=='all') if texture else None
            values=[t['chroma_mae']['median'],t['luma_mae']['median'],z['raw_RGB_temporal_median'] if z else None,z['highpass_RGB_temporal_median'] if z else None,a['lower_half_contour_iou']['mean'],v['rgb_mae']['mean']]
            metrics+='<tr><td>'+label+'</td>'+''.join('<td>'+('—' if value is None else f'{value:.4f}')+'</td>' for value in values)+'</tr>'
        metrics+='</table></div><p class="muted">真实相邻帧运动对齐；BT.601色度与8位灰阶单位。N为原生重建，非旧逐帧扩散A；raw119锚点不计入总体时序。</p>'
        if (ROOT/'analysis/temporal_traces.png').exists():metrics+='<a href="analysis/temporal_traces.png"><img src="analysis/temporal_traces.png" width="1950" height="1500" alt="道路色度、高频和车辆轮廓、颜色时序曲线"></a>'
    evidence=''
    for f,label in [('smoke_acceptance.json','真实GPU预检'),('formal_entry_replay.json','正式入口重放'),('reuse_audit.json','96次预测复用核对'),('inference_ledger.json','调用账本')]:
        if (ROOT/f).exists():evidence+=f' · <a href="{f}">{label}</a>'
    videos=''
    if (ROOT/'videos/opening_joint.mp4').exists():
        videos='<h2>连续回放</h2><p class="muted">左：固定外观参考扩散；右：原生 S1 重建。10 fps，均为实际连续帧。</p><div class="grid">'
        for clip,label in [('opening_joint','开头100帧 · 保留A9'),('opening_delete_a9','开头100帧 · 移除A9'),('removal_joint','raw112–119 · 保留A9'),('removal_delete_a9','raw112–119 · 移除A9')]:
            if (ROOT/f'videos/{clip}.mp4').exists():videos+=f'<div class="card"><p>{label}</p><video controls preload="metadata" width="960" height="352" style="width:100%;height:auto" src="videos/{clip}.mp4"></video></div>'
        videos+='</div>'
    audit=''
    if (ROOT/'integrity.json').exists():
        x=json.loads((ROOT/'integrity.json').read_text(encoding='utf-8'))
        audit=f'<h2>验收记录</h2><p>复用{x["C_reused_calls"]}次预测；本轮正式{x["C_generated_calls"]}次。{x["composition_replay_frames"]}帧、{x["composition_replay_images"]}张原生合成CPU重放最大像素差{x["max_composition_RGBA_error"]}。车辆后处理回退{len(x["actor_native_fallbacks"])}帧。</p><p><a href="integrity.json">完整核验</a> · <a href="route_boundary_audit.json">raw056→057路线边界</a> · <a href="analysis/local_metric_parity.json">双平台指标复算</a> · <a href="analysis/raw_archive_receipt.json">原始证据取回</a></p>'
    if (ROOT/'analysis/visual_review.json').exists():
        x=json.loads((ROOT/'analysis/visual_review.json').read_text(encoding='utf-8'))
        audit+='<p>'+html.escape(x['summary'])+'</p><p><a href="analysis/visual_review.json">全帧图审记录</a></p>'
    if (ROOT/'analysis/route_formal_probe.json').exists():
        x=json.loads((ROOT/'analysis/route_formal_probe.json').read_text(encoding='utf-8'))
        if 'input_footprint' in x:
            a,b=x['input_footprint'];ratio=x['frame56_to57_input_alpha128_area_ratio']
            audit+=f'<h2>raw056→057 输入路线边界</h2><p>局部裁剪放大输入（ROI）切换为完整RGBA后，目标前景（8位alpha≥128）像素从{a["alpha128_pixels"]:,}变为{b["alpha128_pixels"]:,}像素，约为前者的1/{ratio:.2f}。两张模型输入均为480×320。银白、绿色车底条带在raw057原始预测中仍保留；目标分辨率差异需同帧对照核验。</p><a href="analysis/route_boundary/stages_056_057.png"><img style="max-width:960px" src="analysis/route_boundary/stages_056_057.png" width="960" height="480" alt="ROI和完整RGBA输入、原始预测及注册结果"></a><p><a href="analysis/route_formal_probe.json">输入支持与正式预检像素重放记录</a></p>'
    if (ROOT/'analysis/actor_pair_067_068/receipt.json').exists():
        audit+='<details><summary>同一路线内的原始预测切换 · raw067–068</summary><p>两帧均为完整RGBA输入，前景像素为1,726／1,762。原始预测分别清除、保留车底条带，最终车辆沿用该差异。</p><a href="analysis/actor_pair_067_068/stages.png"><img style="max-width:960px" src="analysis/actor_pair_067_068/stages.png" width="960" height="480" alt="相同输入路线下的车辆原始预测差异"></a><p><a href="analysis/actor_pair_067_068/receipt.json">实际输入与输出记录</a></p></details>'
    for old,new in [('__COUNT__',str(n)),('__CAPTION__',caption),('__METRICS__',metrics),('__VIDEOS__',videos),('__AUDIT__',audit),('__EVIDENCE__',evidence),('__IDS__',json.dumps(ids))]:page=page.replace(old,new)
    temporary=ROOT/f'index.{os.getpid()}.tmp'
    temporary.write_text(page,encoding='utf-8');temporary.replace(ROOT/'index.html')
    print('report',n,caption)

if __name__=='__main__':build()
