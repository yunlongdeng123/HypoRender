"""Generate the three-camera delivery matrix from decoded local review files."""
import json
from statistics import mean
from pathlib import Path
from schedule import CHECKS, CAM, require, MODEL, sha
from recam_report import NAMES
from gpu_page import build

CASES=dict(NAMES,delete_a3="a3 删除")
BASE=CHECKS.parent/"gpu"
META=BASE/"checks"


def read(p):
    return json.loads(p.read_bytes())


def verified_costs(speed,release):
    rows={}
    for r in speed["recam_windows"]:
        key=(r["case"],r["camera"],r["start"])
        require(key not in rows,"Repeated timing")
        rows[key]=r
    active=[]
    regular=[]
    for case,item in release["cases"].items():
        for cam,video in item["streams"].items():
            path=META/video["receipt"]
            stream=read(path)
            if stream.get("reuse") or not all(stream[k]==v for k,v in speed["hardware"].items()):
                continue
            require(stream["verified"] and stream["formal_steps"]==100 and
                    sha(path)==video["stream_sha256"],"Invalid formal receipt")
            for w in stream["windows"]:
                require(w["steps"]==50 and w["mode"]=="formal" and w["cuda_s"]>0,"Different sampler")
                key=(case,cam,w["start"])
                if w.get("execution",{}).get("mode")=="window_local_attention":
                    r=rows.get(key)
                    require(r and r["stream_sha256"]==video["stream_sha256"] and
                            all(w[k]==r[k] for k in ("execution","cuda_s","peak_bytes")) and
                            r["execution"]["hits"]==1470 and r["execution"]["vae_hits"]==1,
                            "Missing or stale GPU timing")
                    active.append(r)
                elif not w.get("execution"):
                    regular.append(w)
    return regular,active


def timing(release):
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
    regular,active=verified_costs(speed,release)
    if active and regular:
        a,b=[mean(w["cuda_s"] for w in group) for group in (regular,active)]
        p,q=[max(w["peak_bytes"] for w in group)/2**30 for group in (regular,active)]
        text += ["| 同卡正式 50 步 | 独立窗口 | 每窗去噪均时 | 预留显存峰值 |",
                 "|---|---:|---:|---:|",
                 f"| 常规执行 | {len(regular)} | {a:.2f} 秒 | {p:.2f} GiB |",
                 f"| 窗内缓存 | {len(active)} | {b:.2f} 秒 | {q:.2f} GiB |","",
                 f"按当前交付中同次开机的不同窗口统计，缓存组每窗少用 {a-b:.1f} 秒，"
                 f"平均耗时减少 {100*(1-b/a):.2f}%。每个缓存窗均记录到 1,470 次逐层命中和一次重复编码省略。"
                 "逐像素对照范围见上方短跑表。",""]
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
            prod=[r for r in logs if r["stage"]=="formal"]
            if len(prod)==2 and sum(r["count"] for r in prod)==251:
                baseline=read(META/"tri_cost01.json")
                b=baseline["qwen_mean_s"]
                total=sum(r["first_s"]+sum(r["warm_s"]) for r in prod)
                require(all(r["count"]==speed["qwen"][r["camera"]]["formal_predictions"]==1+len(r["warm_s"])
                    and abs(speed["qwen"][r["camera"]]["recorded_prediction_s"]-
                        r["first_s"]-sum(r["warm_s"]))<.01 for r in prod),"Qwen timing mismatch")
                text+=[f"Qwen 正式 251 张中有 249 次参考投影命中。含两路首张，预测均时 {total/251:.2f} 秒。"
                       f"与[先前 {baseline['qwen_samples']} 张探针](checks/tri_cost01.json)的 {b:.2f} 秒相比，"
                       f"均时减少 {100*(1-total/(251*b)):.2f}%。",""]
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
            if not a["accepted"]:
                issues.append([case,len(a["sync_failures"]),len(a["cross_view_failures"])])
            sample=META/(("tri_readout_" if case in corrected else "tri_observation_")+case+".json")
            if sample.is_file():
                obs=read(sample)
                require(obs["count"]==199 and obs["audit_sha256"]==sha(path) and obs["case"]==case and obs["offline_only"]
                       and len(bytes.fromhex(obs["frames_sha256"]))==32
                       and obs["audit_pass"]==a["accepted"],"Stale readout")
                if obs["audit_pass"] and a["sync_pass"] and a["cross_view_pass"]:
                    inspected.append(case)
                    accepted.append(case)
        status=f"[199](checks/{sample.name})" if case in inspected else "待验"
        t=80 if case=="delete_a3" else 58 if case.startswith(("left","right")) else 160
        view="triple" if len(streams)==3 or not streams else ("front" if "front" in streams else next(iter(streams)))
        stage="recam" if streams else "video"
        label=f"[{title}](index.html?case={case}&view={stage}&camera={view}&raw={t})"
        lines.append("| "+" | ".join([label,*cols,sync,vision,status])+" |")
    summary=dict(verified_review_files=True,checkpoint=MODEL,scenarios=len(CASES),accepted=accepted,
                 downstream_checked=inspected,issues=issues,camera_sequences=total,images=199*total,
                 exact_reuse=reused,matrix_gate=shared,unique_windows=2*(total-len(reused)),
                 corrected=corrected,corrected_cuts=corrected_cuts,registered=registered,raw_alerts=original_errors,
                 formal_cuda_seconds=round(formal,4),smoke_and_cold_replay_seconds=round(smoke,4),
                 delivery_sha256=sha(META/"tri_delivery.json"))
    (META/"tri_summary.json").write_bytes((json.dumps(summary,indent=1)+"\n").encode())
    content=["<!-- tri-start -->","## 三目 ReCam 验收","",
       f"**{len(accepted)} / 10 组通过同步与跨视角检查**，{len(inspected)} 组完成下游接口全段读回。已核验 {total} / 30 路，合计 {total*199:,} / 5,970 帧。每路为 832 × 480、10 Hz。表中数字链接至各路采样记录，横线表示尚无已核验的 199 帧结果。","",
       "| 方案 | 左前 | 正前 | 右前 | 同步 | 跨视角 | 读回时刻 |","|---|---:|---:|---:|---|---|---:|",*lines,"",
       "各摄像头分别推理，使用两个 121 帧窗口，正式采样每窗 50 步、种子 0。原始版在 raw099 切换。对重叠区有时序告警的组，校正版在同帧双窗中选取三路共同的切换点，表中标注变更的位置。使用当帧已编辑图作为源图和条件图，额外横移为零。三路共享世界时刻与编辑状态，保留各自曝光时刻与标定。","",
       f"已复用 {len(reused)} 路同摄完整双窗，另有 {len(shared)} 路共用同卡、同模型、同输入方法的冷重放检查。复用要求 199 帧原生 RGB、实例归属、相机与曝光一致，逐项核对两个窗口共 242 对模型输入。按各自的世界状态重新验收。","",
       f"扣除重复项后，正式 CUDA 采样合计 {formal/3600:.2f} 小时，短跑及冷重放合计 {smoke/3600:.2f} 小时。另有第二窗入口验证、中断和重放开销。表中数字基于未压缩结果逐帧核验及 H.264 双端解码，接缝帧间平均绝对差范围为 {min(seams):.2f}–{max(seams):.2f} 灰阶。[清单](checks/tri_delivery.json) · [汇总](checks/tri_summary.json)",""]
    if pairs:
        content+=["### 重叠视野","",
           "先在原生相机的重叠区域寻找投影和实例归属一致的局部匹配，再固定对应点计算输入及输出 RGB 平均通道绝对差。表中各项按时刻汇总，单位为 8 位灰阶。详细记录保留逐帧检查、报警位置、相机互换和时间错位对照。","",
           "| 相机对 | 有匹配时刻 | 35K | ReCam 输入 | ReCam 原始 | 交付版 | 交付版额外差异 P95 |","|---|---:|---:|---:|---:|---:|---:|",*pairs,""]
    if (META/"tri_a3_review.json").is_file():
        rev=read(META/"tri_a3_review.json")
        content+=["### a3 右前边界复核","",
            f"首版 ReCam 右前有 {rev['sync_alerts']} 处时间告警，同帧配准后仍有 {rev['post_alerts']} 处。"
            "停车后，固定参考合成范围延伸至墙边植被。收紧后，每帧在原车和删除引起变化的像素上保留原合成，"
            "其余位置仅允许在核心区外 12 像素内渐退。原始 135 张 Qwen 预测、正前及左前两路输入保持不变。","",
            f"在 raw124–198 的 208 × 120 输入上，帧间 RGB 差的均方根从 {rev['before_rms']:.2f} 降至 "
            f"{rev['after_rms']:.2f}，对应原生值为 {rev['native_rms']:.2f}。"
            f"首版右前两窗另计 {sum(rev['discarded_cuda_s'])/60:.2f} 分钟，原短跑与重放另计 {rev['smoke_s']/60:.2f} 分钟。"
            "[修复与归属记录](checks/tri_a3_review.json) · [首版合成](checks/tri_a3_first_summary.json)",""]
    content+=timing(release)
    content.append("<!-- tri-end -->")
    path=BASE/"README.md"
    md=path.read_text(encoding="utf8")
    require(md.count("<!-- tri-start -->")==md.count("<!-- tri-end -->")==1,"Report template")
    path.write_bytes((md.split("<!-- tri-start -->")[0]+"\n".join(content)+md.split("<!-- tri-end -->")[1]).encode())
    print(summary)


if __name__=="__main__":
    build(BASE,True)
    make()
