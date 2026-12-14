"""Generate the three-camera delivery matrix from decoded local review files."""
import json
from pathlib import Path
from schedule import CHECKS, CAM, require, MODEL, sha
from recam_report import NAMES
from gpu_page import build

CASES=dict(NAMES,delete_a3="a3 删除")
BASE=CHECKS.parent/"gpu"
META=BASE/"checks"


def read(p):
    return json.loads(p.read_bytes())


def timing():
    path=META/"tri_speed_receipt.json"
    if not path.exists():
        return []
    speed=read(path)
    require(speed["native_checkpoint"]==MODEL and speed["shared_partial_windows"]==0 and
            speed["independent_windows"]==[[0,120],[78,198]],"Unexpected timing protocol")
    text=["### 显存与推理耗时","",
          f'实测时间 {speed["created"]}。[执行记录](checks/tri_speed_receipt.json) · '
          '[逐窗对照](checks/tri_batch_bench01.json) · [时序上下文检查](checks/tri_tail_test.json)',"",
          "横移三档独立生成两窗。每次去噪仅在当前摄像头、当前窗口内缓存渲染条件自注意力。"
          "每层逐位比对输入和旋转位置编码，时间门控、交叉注意力、噪声更新逐步计算。"
          "源图和条件图都解码，张量完全相同时可省去第二次 VAE 编码。",""]
    b=speed["stages"].get("batch",{})
    if b.get("status")=="ok":
        old=read(META/"tri_batch_bench01.json")
        require(sha(META/"tri_batch_bench01.json")==b["sha256"],"Stale batch probe")
        text += ["| 两个窗口各执行第 1 步 | 合计 CUDA 用时 | 峰值预留显存 |",
                 "|---|---:|---:|"]
        for key,label in [("b1","依次执行"),("b2","双批次")]:
            trial=old["variants"][key]
            text.append(f'| {label} | {trial["cuda_s"]:.2f} 秒 | {trial["peak_reserved"]/2**30:.2f} GiB |')
        text += ["","双批次只用于测量，正式生成保留逐窗采样。",""]
    if "cache" in speed["stages"]:
        a=speed["stages"]["cache"]
        require(a["verified"] and a["cuda_s"]>=600,"Unverified cache release")
        text += ["| 缓存重放 | 原始去噪 | 缓存去噪 | 预留显存峰值 | RGB 一致 |",
                 "|---|---:|---:|---:|---:|"]
        for r in a["checks"]:
            label={"smoke":"首窗 12 步","restore":"冷重放 12 步","entry":"第二窗 1 步"}[r["stage"]]
            text.append(f'| {label} | {r["reference_cuda_s"]:.2f} 秒 | {r["cuda_s"]:.2f} 秒 | '
                        f'{r["peak_bytes"]/2**30:.2f} GiB | {r["rgb_equal"]}/121 |')
        text += ["",f'两次 12 步去噪合计用时减少 {(1-a["relative_time"])*100:.2f}%。'
                 '首窗冷重放使用已保存的两路编码。第二窗重新读取并独立编码。'
                 '正式 50 步结果按窗口单独计时。',""]
    active=[w for w in speed["recam_windows"] if w["execution"]["mode"]=="window_local_attention"]
    if active:
        text += [f'正式缓存窗口已核验 {len(active)} 个，50 步去噪平均用时 '
                 f'{sum(w["cuda_s"] for w in active)/len(active):.1f} 秒。',""]
    for cam,label in (("front","正前"),("front_right","右前")):
        d=speed["qwen"][cam]
        if d.get("cold_matches")==2 and d["smoke"]:
            mode="通过" if d["resident_approved"] else "未通过"
            stats=d["formal"] or d["smoke"]
            group="正式" if d["formal"] else "短跑"
            text += [f'a3 {label}视{mode} Qwen 去噪模型与 VAE 同时常驻测试。'
                     f'{group}常驻样本 {stats["count"]} 张，每张平均 {stats["mean_s"]:.2f} 秒，'
                     f'预留显存峰值 {stats["peak_gib"]:.2f} GiB。仅复用相同的固定参考 VAE 编码。',""]
    for key,title in (("text_benchmark","图文编码器分阶段常驻"),("encoder_test","图文编码优化")):
        data=speed["stages"].get(key)
        if not data or not data["records"]:
            continue
        status="已通过" if data["passed"] else ("耗时未改善，保留为对照" if key=="text_benchmark" else "待验")
        text += [f'{title}测试{status}。{data["records"]} 张已比对输出，'
                 f'含模型加载、预处理和搬运的平均耗时为 {data["total_trial_s"]/data["records"]:.2f} 秒/张。',""]
        if key=="encoder_test" and data["passed"]:
            logs=data["projection_runs"]
            first=logs[0]
            text += [f'独立计时中，图像块投影耗时 {data["profiled_patch_embed_s"]:.2f} 秒。'
                     f'用线性层替代原始三维卷积时，首张对照的 {first["rejected_mismatches"]["linear"]:,} 个元素不同，已排除。'
                     '保留原始三维卷积，每张独立计算当前静态层的 4,056 个图像块。'
                     '固定参考的 4,096 个图像块逐位核对后，从显存读取其投影。'
                     '两路分别验证 3 张预测和合成，另有每路 2 张冷重放。',"",
                     "| Qwen 运行阶段 | 首张数 | 缓存命中数 | 首张均时 | 命中均时 | 峰值预留显存 |",
                     "|---|---:|---:|---:|---:|---:|"]
            for key2,title2 in [("smoke","短跑"),("cold","冷重放"),("formal","正式")]:
                runs=[r for r in logs if r["stage"]==key2]
                times=[t for r in runs for t in r["warm_s"]]
                if runs and times:
                    text.append(f'| {title2} | {len(runs)} | {len(times)} | '
                                f'{sum(r["first_s"] for r in runs)/len(runs):.2f} 秒 | '
                                f'{sum(times)/len(times):.2f} 秒 | {max(r["peak_gib"] for r in runs):.2f} GiB |')
            text+=["","表内采用每张图的原始预测记录计时。每次重新启动均先完整处理首张，再决定是否命中。",""]
    text += [f'ReCam 独立测速与重放墙钟合计 {sum(i["seconds"] for i in speed["probes"].values())/60:.1f} 分钟，'
             '单列于正式采样以外。Qwen 短跑与冷重放另计。',""]
    return text


def make():
    release=read(META/"tri_delivery.json")
    require(release["checkpoint"]==MODEL and set(release["cases"])<=set(CASES),"Candidate version")
    lines=[]
    accepted=[]
    issues=[]
    inspected=[]
    seams=[]
    pairs=[]
    formal=0
    smoke=0
    total=0
    reused=[]
    shared=[]
    corrected=[]
    corrected_cuts={}
    registered={}
    original_errors=[]
    for case,title in CASES.items():
        doc=release["cases"].get(case,dict(streams={},audit=None))
        streams=doc["streams"]
        total+=len(streams)
        cols=[]
        for cam in CAM:
            v=streams.get(cam)
            if not v:
                cols.append("—")
                continue
            proof=META/v["receipt"]
            s=read(proof)
            require(s["verified"] and sha(proof)==v["stream_sha256"] and s["frames"]==199 and
                    s["method"]==v["method"] and s["camera"]==cam and s["case"]==case and
                    v["local_decoded"]["decoded_rgb_sha256"]==v["decoded_rgb_sha256"] and
                    sha(BASE/"media"/v["file"])==v["sha256"],"Unverified review")
            note="199"
            if s.get("reuse"):
                reused.append([case,cam])
                note+=" 复用"
            else:
                formal+=sum(w["cuda_s"] for w in s["windows"])
                if s.get("matrix_gate"):
                    shared.append([case,cam])
                else:
                    smoke+=s["smoke_seconds"]
            cols.append(f"[{note}](checks/{proof.name})")
            seams.append(s["cut_mae"])
        audit=doc.get("audit")
        sync=vision="待验"
        if audit:
            path=META/audit["file"]
            a=read(path)
            require(set(streams)==set(CAM) and a["verified"] and sha(path)==audit["sha256"]
                    and a["streams"]=={k:v["stream_sha256"] for k,v in streams.items()} and a["case"]==case
                    and a["checkpoint"]==MODEL and a["frames"]==199,"Stale audit")
            sync="通过" if a["sync_pass"] else "未过"
            vision=("通过" if a["cross_view_pass"] else "未过")
            vision=f"[{vision}](checks/{path.name})"
            alt=META/f"tri_aligned_{case}.json"
            if not a["accepted"]:
                original_errors.append(dict(case=case,sync=len(a["sync_failures"]),cross_view=len(a["cross_view_failures"])))
            orig=a
            if alt.exists():
                a=read(alt)
                require(a["raw_audit_sha256"]==sha(path) and a["accepted"] and
                    a["sync_pass"] and a["cross_view_pass"] and a["streams"]==orig["streams"]
                    and a["limits"]==orig["limits"] and a["states_sha256"]==orig["states_sha256"]
                    and a["timestamp_us"]==orig["timestamp_us"],"Changed test or original")
                require(all(sha(BASE/"media"/v["file"])==v["sha256"] for v in a["videos"].values()),
                        "Missing aligned clip")
                corrected.append(case)
                if a["first_of_second"]!=99:
                    corrected_cuts[case]=a["first_of_second"]
                    sync=f"校正通过 · raw{a['first_of_second']:03d} 切窗"
                if a.get("registration"):
                    registered[case]=a["registration"]["centers"]
                    sync="同帧配准通过"
                vision=f"[校正通过](checks/{alt.name}) · [原始{('通过' if orig['cross_view_pass'] else '未过')}](checks/{path.name})"
                path=alt
            for other,label in [("front_left","左"),("front_right","右")]:
                p=a["pairs"][other]
                if p["supported"]:
                    stats=p["stats"]
                    prior=orig["pairs"][other]["stats"]["output"]["mean"]
                    pairs.append(f'| {title} · 正前与{label}前 | {p["supported"]} | {stats["native"]["mean"]:.2f} | {stats["source"]["mean"]:.2f} | {prior:.2f} | {stats["output"]["mean"]:.2f} | {stats["excess"]["p95"]:.2f} |')
            if a["sync_pass"] and a["cross_view_pass"]:
                accepted.append(case)
            else:
                issues.append([case,len(a["sync_failures"]),len(a["cross_view_failures"])])
            sample=META/(("tri_readout_" if case in corrected else "tri_observation_")+case+".json")
            if sample.is_file():
                obs=read(sample)
                require(obs["count"]==199 and obs["audit_sha256"]==sha(path) and obs["case"]==case
                       and obs["audit_pass"]==a["accepted"],"Stale readout")
                if obs["audit_pass"]:
                    inspected.append(case)
        t=80 if case=="delete_a3" else 58 if case.startswith(("left","right")) else 160
        view="triple" if len(streams)==3 or not streams else ("front" if "front" in streams else next(iter(streams)))
        stage="recam" if streams else "video"
        label=f"[{title}](index.html?case={case}&view={stage}&camera={view}&raw={t})"
        lines.append("| "+" | ".join([label,*cols,sync,vision])+" |")
    summary=dict(verified_review_files=True,checkpoint=MODEL,scenarios=len(CASES),accepted=accepted,
                 downstream_checked=inspected,issues=issues,camera_sequences=total,images=199*total,
                 exact_reuse=reused,matrix_gate=shared,unique_windows=2*(total-len(reused)),
                 corrected=corrected,corrected_cuts=corrected_cuts,registered=registered,raw_alerts=original_errors,
                 formal_cuda_seconds=round(formal,4),smoke_and_cold_replay_seconds=round(smoke,4),
                 delivery_sha256=sha(META/"tri_delivery.json"))
    (META/"tri_summary.json").write_bytes((json.dumps(summary,indent=1)+"\n").encode())
    content=["<!-- tri-start -->","## 三目 ReCam 验收","",
       f"**{len(accepted)} / 10 组通过同步与跨视角检查**，{len(inspected)} 组完成下游接口全段读回。已核验 {total} / 30 路，合计 {total*199:,} / 5,970 帧。每路为 832 × 480、10 Hz。表中数字链接至各路采样记录，横线表示尚无已核验的 199 帧结果。","",
       "| 方案 | 左前 | 正前 | 右前 | 同步 | 跨视角 |","|---|---:|---:|---:|---|---|",*lines,"",
       "各摄像头分别推理，使用两个 121 帧窗口，正式采样每窗 50 步、种子 0。原始版在 raw099 切换。对重叠区有时序告警的组，校正版在同帧双窗中选取三路共同的切换点，表中标注变更的位置。使用当帧已编辑图作为源图和条件图，额外横移为零。三路共享世界时刻与编辑状态，保留各自曝光时刻与标定。","",
       f"已复用 {len(reused)} 路同摄完整双窗，另有 {len(shared)} 路共用同卡、同模型、同输入方法的冷重放检查。复用要求 199 帧原生 RGB、实例归属、相机与曝光一致，逐项核对两个窗口共 242 对模型输入。按各自的世界状态重新验收。","",
       f"扣除重复项后，正式 CUDA 采样合计 {formal/3600:.2f} 小时，短跑及冷重放合计 {smoke/3600:.2f} 小时。另有第二窗入口验证、中断和重放开销。表中数字基于未压缩结果逐帧核验及 H.264 双端解码，接缝帧间平均绝对差范围为 {min(seams):.2f}–{max(seams):.2f} 灰阶。[清单](checks/tri_delivery.json) · [汇总](checks/tri_summary.json)",""]
    if pairs:
        content+=["### 重叠视野","",
           "先在原生相机的重叠区域寻找投影和实例归属一致的局部匹配，再固定对应点计算输入及输出 RGB 平均通道绝对差。表中各项按时刻汇总，单位为 8 位灰阶。详细记录保留逐帧检查、报警位置、相机互换和时间错位对照。","",
           "| 相机对 | 有匹配时刻 | 35K | ReCam 输入 | ReCam 原始 | 交付版 | 交付版额外差异 P95 |","|---|---:|---:|---:|---:|---:|---:|",*pairs,""]
    content+=timing()
    content.append("<!-- tri-end -->")
    path=BASE/"README.md"
    md=path.read_text(encoding="utf8")
    require(md.count("<!-- tri-start -->")==md.count("<!-- tri-end -->")==1,"Report template")
    path.write_bytes((md.split("<!-- tri-start -->")[0]+"\n".join(content)+md.split("<!-- tri-end -->")[1]).encode())
    print(summary)


if __name__=="__main__":
    build(BASE,True)
    make()
