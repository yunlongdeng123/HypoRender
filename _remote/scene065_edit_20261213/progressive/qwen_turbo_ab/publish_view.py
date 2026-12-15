"""Combine paired timing, native visibility scores and qualitative notes into an offline view."""
import json, hashlib, sys
from pathlib import Path

def read(path):
    return json.loads(path.read_bytes())

def save(path,value):
    path.write_bytes((json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def make(folder):
    here=Path(__file__).resolve().parent
    q=read(folder/"quality.json")
    t=read(folder/"timing.json")
    notes=read(here/"observations.json")
    assert q["verified"] and not q["baseline_only"] and not q["recam"] and not t["recam_calls"]
    assert len(q["files"])==30 and all(sha(folder/f)==v["sha256"] for f,v in q["files"].items())
    times={}
    for row in t["samples"]:
        r=next(r for r in q["rows"] if r["raw"]==row["raw"])
        layer="static" if row["layer"]=="static" else "car"
        for model in ("base","turbo"):
            p=r["inputs"][layer]["predictions"][model]
            assert p["prediction_sha256"]==row[model]["sha256"] and p["receipt_sha256"]==row[model]["receipt_sha256"]
        times[row["layer"],row["raw"]]={k:row[k]["seconds"] for k in ("base","turbo")}
    assert len(times)==5
    frames={}
    for r in q["rows"]:
        raw=r["raw"]
        k="%03d"%raw
        frames[k]=dict(note=notes[k],**times["static",raw])
        if raw==145:
            frames[k].update(carBase=times["a10",145]["base"],carTurbo=times["a10",145]["turbo"])
    s=t["static"]
    models=("base","turbo")
    def seconds(label,group,field="mean_seconds"):
        return dict(label=label,**{m:t[group][m][field] for m in models})
    def stage(label,*fields):
        return dict(label=label,**{m:sum(s[m]["mean_stages"][f] for f in fields) for m in models})
    def metric(label,group,key,note,fmt=".2f",suffix=""):
        return dict(label=label,note=note,**{m:format(group[m][key],fmt)+suffix for m in ("native","base","turbo")})
    timing=[seconds("静态层均值","static"),seconds("静态层缓存命中","warm_static"),
            seconds("a10 车身","car"),seconds("5 次合计","all_calls","sum_seconds")]
    stages=[stage("双图与文本编码","encoder"),stage("扩散去噪","denoise"),stage("VAE 编解码","vae"),stage("其他开销","placement","other")]
    photo=q["rows"][-1]["static_vs_photo"]
    metrics=[
        metric("灯杆轴误差",q["pole"],"axis_error","058 · 相对编辑后渲染，越低越好",".2f"," px"),
        metric("灯杆位移",q["pole"],"dx","058 · 编辑目标约 −19 px",".2f"," px"),
        metric("背景 PSNR",photo,"psnr_db","145 · 同位姿实拍，越高越好",".2f"," dB"),
        metric("背景 SSIM",photo,"ssim_rgb","145 · 同位姿实拍，越高越好",".4f"),
        metric("车身 MAE",q["a10"],"mae","145 · 车身 RGB 误差，越低越好"),
        metric("车身青色占比",q["a10"],"cyan_pct","145 · 实拍 %.2f%%"%q["a10"]["photo"]["cyan_pct"],".2f","%")]
    warm=s["turbo"]["mean_stages"]["encoder"]
    rows=q["rows"]
    grad={k:sum(r["static_gradient"][k] for r in rows)/len(rows) for k in ("native","base","turbo")}
    metrics.append(dict(label="背景梯度", note="四帧均值 · 表示纹理强度", **{k:format(v,".2f") for k,v in grad.items()}))
    similarity=sum(r["static_vs_base"]["turbo"]["ssim_rgb"] for r in rows)/len(rows)
    texture_delta=(1-grad["turbo"]/grad["base"])*100
    summary=[
        f"去噪加速 {s['denoise_speedup']:.2f} 倍。Turbo 每帧编码仍需 {warm:.1f} 秒，占静态层总耗时的 {s['turbo_encoder_pct']:.1f}%。",
        *(line.format(similarity=similarity,texture_delta=texture_delta) for line in notes["summary"])]
    replay=t["replay40"]
    old=times["static",39]["base"]
    match="PNG 逐字节一致" if replay["png_identical"] else "PNG 文件摘要不同"
    method=(f"两组均在同一台 RTX 4080 SUPER 上使用 BF16、CFG 1、KV 缓存和种子 42。静态层为 1536 × 1024，参考 raw070。a10 为 768 × 384，参考 raw146。四帧单独推理，仅 raw145 增加车身修复。\n"
            f"40 步采用原四帧实测记录。另从冷启动复跑 raw039，原计时 {old:.2f} 秒，复跑 {replay['seconds']:.2f} 秒，{match}。两版按相同顺序分两批，raw077、145 的静态层命中固定参考 VAE 缓存。\n"
            "从输入和模型加载后计时，包含首次显存搬运、双图与文本编码、去噪、解码及 PNG 写入。阶段条取四帧静态层均值。灯杆在 832 × 480 展示图测量，实拍误差在 480 × 320 原生图按同一物体掩码计算。")
    data=dict(timing=timing,stages=stages,metrics=metrics,frames=frames,summary=summary,method=method,disclaimer=notes["disclaimer"])
    save(folder/"evidence.json",dict(summary=data,timing=t,quality=q))
    (folder/"data.js").write_bytes(("window.AB = "+json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+";\n").encode())
    src=here/"report.html"
    (folder/"index.html").write_bytes(src.read_bytes())
    print("Report",sha(folder/"index.html"),len(q["files"]),"media files verified")
    print(len(timing), "timing rows,",len(metrics),"metrics,",round(s["speedup"],3),"x static speedup")
if __name__=="__main__":
    make(Path(sys.argv[1]).resolve())
