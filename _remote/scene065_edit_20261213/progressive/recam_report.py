"""Make a cumulative seam table from verified formal outputs only."""
import json
from pathlib import Path
from schedule import CHECKS, GROUPS, MODEL, require, sha

BASE=CHECKS.parent/"gpu"
NAMES={"creep05":"a9 前进 0.5 米","creep10":"a9 前进 1 米","stop_back05":"自车少走 0.5 米",
       "stop_back10":"自车少走 1 米","stop_forward05":"自车多走 0.5 米","stop_forward10":"自车多走 1 米",
       "right025":"右移 0.25 米","right05":"右移 0.5 米","left05":"左移 0.5 米"}
def read(p):
    return json.loads(p.read_bytes())
def make():
    from replay_check import current
    folder=BASE/"checks"
    decoder=read(folder/"decoded.json")
    require(decoder["verified"] and decoder["checkpoint"]==MODEL,"Decode first")
    clips=[]
    for name,label in NAMES.items():
        capture=current(folder,name)
        if capture is None or not read(capture)["recam"]:
            continue
        doc=read(capture)
        require(doc["case"]==name and doc["verified"] and doc["frames"]==199 and doc["training"]==0
                and decoder["reviews"][capture.name]["review_sha256"]==sha(capture),"Mismatched decoded review")
        video,=[v for v in doc["videos"] if v["method"]=="recam"]
        require(video["camera"]=="front" and video["frames"]==199 and video["fps"]==10
                and sha(BASE/"media"/video["file"])==video["sha256"],"Modified clip")
        diag,=[p for p in folder.glob("diag_"+name+"_finish_*.json") if Path(read(p)["root"]).name==capture.stem]
        d=read(diag)
        stream=d["streams"]["joined_50"]
        w=doc["windows"]
        require(d["checkpoint"]==MODEL and d["phase"]=="finish" and d["case"]==name and d["camera"]=="front"
                and stream["count"]==199 and d["gate_sha256"]==w["gate"] and w["cuda_smoke_s"]>=600
                and d["verified_capture_triplets"]==199 and d["code_sha256"]==sha(Path(__file__).with_name("recam_diagnostics.py")),
                "Bad diagnostics")
        formal=[r for r in d["verified_windows"] if r["mode"]=="formal"]
        require({str(r["start"]):r["receipt_sha256"] for r in formal}==w["formal"]
                and len(formal)==2 and all(r["steps"]==50 for r in formal),"Wrong sampling budget")
        seam=d["seam"]
        t=seam["transitions"]
        require(d["seam"]["first_of_second"]==99 and len(w["overlap_mae"])==43
                and [round(x,5) for x in w["overlap_mae"]]==seam["overlap_raw078_120"]
                and all(t[n]==round(w[n],5) for n in ("before_mae","cut_mae","after_mae")),"Seam mismatch")
        transitions={r["raw"]:r["recam_mae_prev"] for r in doc["rows"] if r["camera"]=="front"}
        require(all(x["raw"]==0 or round(transitions[x["raw"]],5)==x["output_dt"] for x in stream["samples"]),
                "Transition drift")
        inside=[t["within_0_98_to_99"],t["within_78_98_to_99"]]
        clips.append(dict(case=name,label=label,frames=199,gate=w["gate"],review=sha(capture),
            diagnostic=diag.name,diagnostic_sha256=sha(diag),
            cut=t["cut_mae"],window0=inside[0],window78=inside[1],
            cut_minus_average=round(t["cut_mae"]-sum(inside)/2,5),
            raw103=round(transitions[103],5),overlap=seam["overlap"]["mean"],
            peak_reserved_gib=max(x["peak_reserved_bytes"] for x in d["verified_windows"])/2**30,
            formal_seconds=round(sum(x["cuda_s"] for x in formal),4),
            engineering_seconds=round(sum(x["cuda_s"] for x in d["verified_windows"] if x["mode"]!="formal"),4),
            largest_residual_transitions=stream["inspect_raw_desc"]["residual_dt"]))
    require(clips,"No formal sequences")
    result=dict(checkpoint=MODEL,verified=True,cases=clips,frames=199*len(clips),
                formal_steps=100*len(clips),training_updates=0)
    path=folder/"recam_summary.json"
    path.write_bytes((json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False)+"\n").encode())
    table=["<!-- recam-start -->","## 正前视 ReCam 时序检查","",
           f"已独立解码 {len(clips)} 组正式结果，共 {result['frames']:,} 帧。片段按原生 RGB 比较。各行给出 raw098 到 raw099 的帧间平均通道绝对差，两列单窗结果分别只用同一个窗口的连续两帧。跨窗列对应实际回放。raw103 列比较 raw102 和 raw103。单位为 8 位灰阶。","",
           "| 方案 | 前窗内部 | 后窗内部 | 跨窗 | 跨窗减两窗均值 | raw103 | 复验 |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for r in clips:
        table.append("| [{label}](index.html?case={case}&view=recam&raw=99) | {window0:.2f} | {window78:.2f} | {cut:.2f} | {cut_minus_average:+.2f} | {raw103:.2f} | [明细](checks/{diagnostic}) |".format(**r))
    formal=sum(x["formal_seconds"] for x in clips)
    eng=sum(x["engineering_seconds"] for x in clips)
    table.extend(["",f"正式采样共 {result['formal_steps']} 步，CUDA 采样用时 {formal:,.1f} 秒。工程短跑、重载重放及另一窗入口另计 {eng:,.1f} 秒。每组检查全部 43 个重叠时刻。切换至完整原图可查看中心裁剪以外的车底。跨窗帧差同时包含物体运动和窗口切换带来的变化，数值只用于定位复查。[统计记录](checks/recam_summary.json)","<!-- recam-end -->"])
    doc=BASE/"README.md"
    txt=doc.read_text(encoding="utf8")
    if "<!-- recam-start -->" in txt:
        txt=txt.split("<!-- recam-start -->")[0]+"\n".join(table)+txt.split("<!-- recam-end -->")[-1]
    else:
        require(txt.count("## 复核方法")==1,"Missing insertion point")
        txt=txt.replace("## 复核方法","\n".join(table)+"\n\n## 复核方法")
    doc.write_bytes(txt.encode("utf8"))
    print(result["frames"],"frames",[(x["case"],x["cut_minus_average"]) for x in clips])

if __name__=="__main__":
    make()
