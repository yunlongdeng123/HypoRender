"""生成离线深色分阶段回放；缺少结果时显示缺失，不创建替代帧。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from PIL import Image
import numpy as np

from .reference_probe import WINDOWS, prediction, read


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>共享参考与历史条件对照</title><style>
:root{color-scheme:dark;font:15px/1.55 system-ui;color:#dfebf5;background:#0c131d}body{max-width:1560px;margin:auto;padding:22px}h1{font-size:26px;margin:0 0 8px}h2{font-size:18px;margin:26px 0 10px}p{color:#aebdcb;margin:8px 0}a{color:#8fcaff}button,select,input{accent-color:#7fc5ff}button,select{background:#182738;color:inherit;border:1px solid #36495d;border-radius:6px;padding:7px 10px}button{cursor:pointer}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:16px 0}#slider{flex:1;min-width:130px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figure{margin:0;background:#111e2b;border:1px solid #273b50;border-radius:7px;overflow:hidden}figcaption{padding:8px 10px}.image{aspect-ratio:3/2;background:repeating-conic-gradient(#9aa1ab 0 25%,#d4d8de 0 50%) 0/16px 16px}.image img{width:100%;height:100%;object-fit:contain;display:block}.missing{height:100%;display:grid;place-items:center;color:#657486;background:#101924}.badge{font-size:12px;color:#b9cbe0;margin-left:6px}.table{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:8px 12px;border-bottom:1px solid #253548;white-space:nowrap}th{color:#aebed0;font-weight:500}pre{max-height:360px;overflow:auto;white-space:pre-wrap;background:#101d2a;padding:12px;border-radius:6px;font-size:12px}.architecture{overflow:auto;border:1px solid #283d51;border-radius:8px;padding:12px;margin:18px 0}.architecture svg{min-width:1150px;width:100%;height:auto;display:block}.subtle{font-size:13px;color:#9caec0}.finding{border-left:3px solid #e7b569;background:#211e1b;padding:10px 14px;color:#d5c8b5}details{margin:16px 0}footer{margin:28px 0 6px;color:#90a0b0;font-size:13px}.input-grid{grid-template-columns:minmax(0,600px)}@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:620px){body{padding:12px}.grid{grid-template-columns:1fr}h1{font-size:22px}}
</style><h1>共享参考与历史条件对照</h1><p id="status"></p>
<div class="architecture"><svg viewBox="0 0 1400 205" role="img" aria-label="RGB和RGBA输入Qwen，原生几何用于历史筛选和原生合成">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10" fill="#84c5fa"/></marker></defs>
<g fill="#15283a" stroke="#3e698c"><rect x="10" y="45" width="180" height="55" rx="8"/><rect x="245" y="10" width="200" height="42" rx="8"/><rect x="245" y="77" width="200" height="42" rx="8"/><rect x="505" y="45" width="200" height="55" rx="8"/><rect x="765" y="45" width="200" height="55" rx="8"/><rect x="1025" y="45" width="355" height="55" rx="8"/><rect x="245" y="155" width="300" height="42" rx="8"/></g>
<g fill="#dfebf5" text-anchor="middle" font-family="system-ui" font-size="17"><text x="100" y="78">同帧 RGB / RGBA</text><text x="345" y="37">固定外观 / 身份参考</text><text x="345" y="104">筛选过去预测</text><text x="605" y="78">冻结 Qwen-Image-2.1</text><text x="865" y="78">背景 / 对象原始预测</text><text x="1202" y="78">原注册与原生可见贡献合成</text><text x="395" y="182">原生相机 / 深度 / 可见权重</text></g>
<g stroke="#84c5fa" stroke-width="2" fill="none" marker-end="url(#arrow)"><path d="M190 72H505"/><path d="M445 31H475V58H505"/><path d="M445 98H475V88H505"/><path d="M705 72H765"/><path d="M965 72H1025"/><path d="M345 155V119"/><path d="M545 176H1202V100"/><path stroke-dasharray="6 5" d="M865 100V135H400V119"/></g></svg></div>
<div class="controls"><select id="window"><option value="opening">开头 raw000–010</option><option value="removal">删除 raw112–119</option></select><select id="stage"><option value="joint">最终合成 · 保留 A9</option><option value="delete_a9">最终合成 · 移除 A9</option><option value="static">合成前独立静态</option><option value="background">背景原始预测</option><option value="object">对象原始预测</option><option value="object_matte">对象提取后</option><option value="object_registered">对象注册后 · 同帧保护前</option><option value="a20">对象同帧保护后</option><option value="input_static">静态输入</option><option value="input_a20">对象输入</option><option id="observed-option" value="observed" disabled>实拍 · 仅评价</option></select><button id="play">播放</button><input id="slider" type="range" min="0" value="0"><span id="frame"></span><label><input type="checkbox" id="zoom" checked>对象像素放大</label><label><input type="checkbox" id="loop" checked>循环</label></div>
<div id="grid" class="grid"></div><p class="subtle" id="caption"></p>
<div class="controls"><label>对象处理 <select id="processing"><option value="original">正式原流程</option><option id="components-option" value="components" disabled>CPU 邻近前景块对照</option></select></label></div>
<h2>固定域评价</h2><p id="metric-scope" class="subtle"></p><div class="table"><table><thead><tr><th>组</th><th>低频色度 MAE ↓</th><th>亮度 MAE ↓</th><th>轮廓 IoU 均值 ↑</th><th>可见道路实拍 RGB MAE ↓</th><th>对象回退 / 已核帧</th></tr></thead><tbody id="metrics"></tbody></table></div><p class="subtle">色度、亮度为相邻对中位数；轮廓为相邻对均值。raw119 固定参照及其边界单列。</p>
<h2>阶段发现</h2><div id="findings" class="finding"></div>
__TEXTURE_SECTION__
<details><summary>固定外观参考</summary><div id="references" class="controls"></div></details>
<details><summary>本帧实际调用</summary><pre id="calls"></pre></details>
<details><summary>本帧对象处理</summary><pre id="processing-record"></pre></details>
<details><summary>计算与来源</summary><pre id="evidence"></pre></details>
<footer id="footer"></footer><script>
const DATA=__DATA__;
const names={A:'A · 原逐帧生成',B:'B · 固定编辑目标',C:'C · 共享外观参考',D:'D · 原始历史参考'};
const $=id=>document.getElementById(id);let timer=null,running=false,drawSerial=0;
function number(value){return value===null||value===undefined?'—':value.toFixed(4)}
function stop() {running=false;if(timer!==null)clearTimeout(timer);timer=null;$('play').textContent='播放'}
async function draw(){const serial=++drawSerial,window=$('window').value,ids=DATA.windows[window],raw=ids[+$('slider').value],stage=$('stage').value,components=$('processing').value==='components';
 const groups=stage.startsWith('input_')||stage==='observed'?['A']:['A','B','C','D'],figures=[],loading=[];
 for(const g of groups){const figure=document.createElement('figure'),caption=document.createElement('figcaption'),box=document.createElement('div');box.className='image';caption.textContent=stage==='observed'?'实拍 · 仅评价':groups.length===1?'同一帧冻结输入':names[g];
 const useZoom=$('zoom').checked&&['a20','object_registered'].includes(stage),key=useZoom?stage+'_zoom':stage,p=stage==='observed'?DATA.observed[raw]:(components?DATA.matte_images?.[g]?.[raw]?.[key]:null)||DATA.images[g]?.[raw]?.[key];
 if(p){const img=document.createElement('img');img.src=p;img.alt=names[g]+' raw'+raw;if(useZoom)img.style.imageRendering='pixelated';box.append(img);loading.push(img.decode().catch(()=>{box.replaceChildren();const error=document.createElement('div');error.className='missing';error.textContent='图片未加载';box.append(error)}))}else{const missing=document.createElement('div');missing.className='missing';missing.textContent=raw===0?'空对象 · 旁路':raw===119?'已认可参照 · 旁路':'尚无该阶段结果';box.append(missing)}figure.append(caption,box);figures.push(figure)}
 await Promise.all(loading);if(serial!==drawSerial)return false;
 $('frame').textContent='raw'+String(raw).padStart(3,'0')+(raw===119?' · 固定参照':'');$('grid').className='grid'+(groups.length===1?' input-grid':'');$('grid').replaceChildren(...figures);
 $('caption').textContent=raw===119?'各组保持已认可整帧参照；不计入方法改进分母。':stage==='object'?'原始对象为模型输出网格；开头使用原放大裁切，后续使用整帧 RGBA。':stage==='object_matte'?'原处理版本的透明提取结果；在注册之前检查轮胎是否已被删除。':['a20','object_registered'].includes(stage)?'像素放大使用各组共享的同帧裁切；可切回完整图像。':'';
 let metricStage=['joint','delete_a9','static'].includes(stage)?stage:stage==='background'?'background_prediction':'joint';const summary=components?DATA.matte_summary:DATA.summary,process=DATA.processing[components?'components':'original'];
 $('metric-scope').textContent=(window==='opening'?'开头窗口':'删除窗口')+' · 道路：'+({joint:'最终保留 A9',delete_a9:'最终移除 A9',static:'独立静态',background_prediction:'背景原始预测'}[metricStage])+'；车辆：同帧保护后的对象';
 $('metrics').replaceChildren();for(const g of ['A','B','C','D']){const tr=document.createElement('tr'),r=summary?.road_temporal?.find(x=>x.group===g&&x.stage===metricStage&&x.window===window),a=summary?.actor_temporal?.find(x=>x.group===g&&x.window===window),q=summary?.visible_road_quality?.find(x=>x.group===g&&x.stage===metricStage&&x.window===window),rows=ids.filter(n=>n!==0&&n!==119).map(n=>process[g]?.[n]).filter(Boolean),fallback=rows.filter(x=>x.source==='original_native_fallback').length;for(const val of [names[g],number(r?.chroma_mae?.median),number(r?.luma_mae?.median),number(a?.contour_iou?.mean),number(q?.rgb_mae?.mean),rows.length?fallback+'/'+rows.length:'—']){const td=document.createElement('td');td.textContent=val;tr.append(td)}$('metrics').append(tr)}
 $('calls').textContent=JSON.stringify(DATA.calls[raw]||{},null,2);$('processing-record').textContent=JSON.stringify(Object.fromEntries(['A','B','C','D'].map(g=>[g,process[g]?.[raw]||null])),null,2);return true}
function reset(){stop();$('slider').max=DATA.windows[$('window').value].length-1;$('slider').value=0;draw()}
for(const id of ['stage','slider','processing'])$(id).addEventListener('input',()=>{stop();draw()});$('zoom').addEventListener('input',draw);$('window').addEventListener('change',reset);
async function advance(){if(!running)return;const started=performance.now();let next=+$('slider').value+1;if(next>+$('slider').max){if(!$('loop').checked){stop();return}next=0}$('slider').value=next;await draw();if(running)timer=setTimeout(advance,Math.max(0,100-(performance.now()-started)))}
 $('play').onclick=async()=>{if(running){stop();return}if(+$('slider').value>=+$('slider').max)$('slider').value=0;running=true;$('play').textContent='暂停';await draw();if(running)timer=setTimeout(advance,100)};
 for(const ref of DATA.references){const f=document.createElement('figure'),c=document.createElement('figcaption'),b=document.createElement('div'),i=document.createElement('img');f.style.width='200px';c.textContent=ref.caption;b.className='image';i.src=ref.path;i.alt=ref.caption;i.style.imageRendering='pixelated';b.append(i);f.append(c,b);$('references').append(f)}
 $('status').textContent=DATA.status;$('findings').textContent=DATA.findings;$('evidence').textContent=JSON.stringify(DATA.evidence,null,2);$('footer').textContent=DATA.disclaimer;$('components-option').disabled=!DATA.matte_summary;$('observed-option').disabled=!Object.keys(DATA.observed).length;reset();
</script></html>'''


def _preview(source, dest, stage, output, box=None):
    if not source.exists():
        return {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    with Image.open(source) as image:
        if stage not in ("a20", "object", "input_a20", "object_matte", "object_registered"):
            image = image.convert("RGB")
        if stage in ("a20", "object_registered") and box is not None:
            zoom = image.crop(box)
            zoom.thumbnail((480, 320))
            zoom_path = dest.with_name(stage + "_zoom.png")
            zoom.save(zoom_path)
            paths[stage + "_zoom"] = zoom_path.relative_to(output).as_posix()
        if image.size != (480, 320):
            image = image.resize((480, 320), Image.Resampling.BOX)
        image.save(dest)
    paths[stage] = dest.relative_to(output).as_posix()
    return paths


def build(run, exports, metrics, output, evidence=None, findings=None, filename="index.html", postprocess=None,
          matte_exports=None, matte_metrics=None, matte_postprocess=None, source_s1=None, texture_metrics=None):
    run, exports, metrics, output = (Path(path).resolve() for path in (run, exports, metrics, output))
    output.mkdir(parents=True, exist_ok=True)
    manifest = read(run / "manifest.json")
    postprocess = Path(postprocess).resolve() if postprocess else None
    matte_exports = Path(matte_exports).resolve() if matte_exports else None
    matte_postprocess = Path(matte_postprocess).resolve() if matte_postprocess else None
    matte_metrics = Path(matte_metrics).resolve() if matte_metrics else None
    boxes = {}
    for raw in [raw for sequence in WINDOWS.values() for raw in sequence]:
        supports = []
        paths = [run / f"assets/{raw:03d}/native_a20_rgba.png", *(exports / g / f"{raw:03d}/a20.png" for g in "ABCD")]
        if matte_exports:
            paths.extend(matte_exports / g / f"{raw:03d}/a20.png" for g in "ABCD")
        for path in paths:
            if path.exists():
                with Image.open(path) as im:
                    supports.append(np.asarray(im.convert("RGBA"))[:, :, 3] > 32)
        if supports and any(mask.any() for mask in supports):
            yy, xx = np.nonzero(np.logical_or.reduce(supports))
            boxes[raw] = (max(0, int(xx.min())-4), max(0, int(yy.min())-4), min(480, int(xx.max())+5), min(320, int(yy.max())+7))
    references = []
    for layer, name in (("static", "道路外观"), ("a20", "车辆身份")):
        source = run / manifest["references"][layer]
        dest = output / "references" / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        with Image.open(source) as image:
            references.append({"path": dest.relative_to(output).as_posix(), "caption": f"{name} · {image.width}×{image.height}"})
    observed = {}
    if source_s1:
        for raw in [raw for sequence in WINDOWS.values() for raw in sequence]:
            with np.load(Path(source_s1) / f"cache/camera_{raw:03d}.npz", allow_pickle=False) as archive:
                array = np.rint(archive["gt"].transpose(1, 2, 0)*255).clip(0, 255).astype("u1")
            dest = output / f"observed/{raw:03d}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(dest)
            observed[raw] = dest.relative_to(output).as_posix()
    data = {"windows": WINDOWS, "images": {}, "matte_images": {}, "calls": {}, "references": references, "observed": observed,
            "processing": {"original": {}, "components": {}},
            "summary": read(metrics / "summary.json") if (metrics / "summary.json").exists() else None,
            "matte_summary": read(matte_metrics / "summary.json") if matte_metrics and (matte_metrics / "summary.json").exists() else None,
            "status": "19 帧 · A–D 生成条件对照", "findings": findings or "工程预检与方法效果分别记录；当前结果以实际完成阶段为准。",
            "evidence": evidence or {}, "disclaimer": "免责声明：这是单场景、单 seed 开发对照。实拍可见域误差不是删车后隐藏道路真值；树影、标线与物理接地未完成真值评价。改变轮廓仍为二维预览，未训练新场景模型；用户验收结论保持为空。"}
    for group in "ABCD":
        data["images"][group] = {}
        data["matte_images"][group] = {}
        for policy in data["processing"].values():
            policy[group] = {}
        for raw in [raw for sequence in WINDOWS.values() for raw in sequence]:
            inputs = run / f"assets/{raw:03d}"
            sources = {name: exports / group / f"{raw:03d}/{name}.png" for name in ("static", "joint", "delete_a9", "a20")}
            sources.update(background=run / prediction(group, "static", raw), object=run / prediction(group, "a20", raw),
                           input_static=inputs / "static_model.png", input_a20=inputs / "a20_model.png")
            if postprocess:
                sources.update(object_matte=postprocess / group / f"{raw:03d}/cutout.png",
                               object_registered=postprocess / group / f"{raw:03d}/registered_pre_upper.png")
            paths = {}
            for stage, source in sources.items():
                dest = output / f"frames/{group}/{raw:03d}/{stage}.png"
                paths.update(_preview(source, dest, stage, output, boxes.get(raw)))
            data["images"][group][raw] = paths
            for policy, folder in (("original", exports), ("components", matte_exports)):
                receipt = folder / group / f"{raw:03d}/provenance.json" if folder else None
                if receipt and receipt.exists():
                    value = read(receipt)
                    actor = value.get("actor", {"bypass": value.get("bypass")})
                    actor.get("postprocess_policy", {}).pop("new_cutout_function", None)
                    data["processing"][policy][group][raw] = actor
            if matte_exports:
                sources = {name: matte_exports / group / f"{raw:03d}/{name}.png" for name in ("joint", "delete_a9", "a20")}
                if matte_postprocess:
                    sources.update(object_matte=matte_postprocess / group / f"{raw:03d}/cutout.png",
                                   object_registered=matte_postprocess / group / f"{raw:03d}/registered_pre_upper.png")
                for stage, source in sources.items():
                    dest = output / f"frames_matte/{group}/{raw:03d}/{stage}.png"
                    data["matte_images"][group][raw] = {**data["matte_images"][group].get(raw, {}),
                        **_preview(source, dest, stage, output, boxes.get(raw))}
            calls = {}
            for layer in ("static", "a20"):
                record = (run / prediction(group, layer, raw)).with_suffix(".json")
                if record.exists():
                    value = read(record)
                    effective = value.get("effective_call", value)
                    calls[layer] = {key: effective.get(key) for key in ("prompt", "ordered_images", "seed", "num_inference_steps", "history_fallback_to_C")}
                    calls[layer]["status"] = value.get("status")
            data["calls"].setdefault(raw, {})[group] = calls
    filled = sum(bool(data["images"][group][raw].get("joint")) for group in "BCD" for raw in data["images"][group])
    if filled != 57:
        data["status"] += f" · B–D 完成 {filled}/57 帧合成"
    texture_section = ""
    if texture_metrics:
        texture = read(Path(texture_metrics) / "summary.json")
        rows = [row for row in texture["rows"] if row["stage"] == "joint" and row["window"] == "all"]
        cells = []
        for row in rows:
            values = [row[key] for key in ("raw_RGB_temporal_median", "highpass_RGB_temporal_median", "highpass_RMS_frame_mean")]
            cells.append("<tr><td>" + row["group"] + "</td>" + "".join(f"<td>{value:.4f}</td>" for value in values) + "</tr>")
        texture_section = ('<h2>核心细节 · 事后诊断</h2><div class="table"><table><thead><tr><th>组</th>'
                           '<th>原始 RGB 时序 MAE ↓</th><th>高频时序 MAE ↓</th><th>高频 RMS 帧均值</th></tr></thead>'
                           '<tbody>' + "".join(cells) + '</tbody></table></div><p class="subtle">同一 16 对固定道路域；'
                           '高频为 RGB−Gaussian(RGB, σ=2px)，包含纹理、标线和阴影边缘。该项单列，未替换预登记指标。</p>')
    text = HTML.replace("__TEXTURE_SECTION__", texture_section).replace("__DATA__", json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/"))
    (output / filename).write_text(text, encoding="utf-8")
    return {"path": str(output / filename), "completed_BCD_composites": filled}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "exports", "metrics", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--texture-metrics", type=Path, help="事后原始 RGB / 高频诊断目录")
    parser.add_argument("--filename", default="index.html")
    parser.add_argument("--postprocess", type=Path)
    parser.add_argument("--matte-exports", type=Path)
    parser.add_argument("--matte-metrics", type=Path)
    parser.add_argument("--matte-postprocess", type=Path)
    parser.add_argument("--source-s1", type=Path, help="可选实拍评价缓存；不作为模型条件")
    args = parser.parse_args(argv)
    print(build(args.run, args.exports, args.metrics, args.output, read(args.evidence) if args.evidence else None,
                filename=args.filename, postprocess=args.postprocess, matte_exports=args.matte_exports,
                matte_metrics=args.matte_metrics, matte_postprocess=args.matte_postprocess, source_s1=args.source_s1,
                texture_metrics=args.texture_metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
