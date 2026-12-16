"""Refresh the 22-row local matrix from full_data.js and its released CPU/GPU receipts.

Run after full_progress.py. No imports from the remote runners, media reads or network calls.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

RESEARCH = Path(__file__).resolve().parents[3] / "deliverables/research"
MATRIX = RESEARCH / "scene065_closed_loop_matrix_20261214"
GPU = RESEARCH / "scene065_edit_20261213/progressive/gpu"
LINK = "../" + GPU.relative_to(RESEARCH).as_posix() + "/"
CHECKS = LINK + "checks/"
PAGE, CSV = MATRIX / "index.html", MATRIX / "operations.csv"
SOURCE = GPU / "full_data.js"
CAM = ("front_left", "front", "front_right")
BASE = "e716d7d941b33608115606bff5c7c2ac304568f50a4fa68872ec3c1d9c88b621"
EXTRA = ["实测层级", "本轮实测", "范围与待验", "三目原生全段复测", "既有三目 ReCam 工程检查", "补充证据路径", "快照时间 UTC+8"]
SCOPE = """原轨与恢复 状态提交 变速与停车 横移与回正 三目投影 删除与恢复 纵向控制 缓起与负例 独立控制 物理跟车
视觉闭环 车队控制 同步删除 平移与偏航 预约并线 遮挡恢复 后车物理 行人让行 联合推演 车距对照 感知对照 因果对照""".split()
PRIOR = {"R03": ["stop_back05", "stop_back10", "stop_forward05", "stop_forward10"],
         "R04": ["right025", "right05", "left05"], "R08": ["creep05", "creep10"], "R13": ["delete_a3"]}
CSS = """
.snap{margin:-7px 0 15px;color:var(--text);font-size:14px}
.snap strong,.test strong{color:var(--accent)}
.snap time,.test .counts{font-size:12px;color:var(--dim)}
.snap a,.test a{display:inline-block}
.req .measured td{padding:0;border-bottom:1px solid #344858}
.test{display:grid;grid-template-columns:22% 47% 31%;background:#10232b;font-size:13.5px}
.test>div{padding:11px 16px}.test .pending{color:var(--amber)}
.test .evidence{display:flex;gap:0 10px;flex-wrap:wrap;font-size:12.5px}
.test .counts{display:block}.test .sub{color:var(--dim);margin-right:7px;font-size:12px}
@media(max-width:1100px){.test>div{padding:10px}}
@media(max-width:900px){.test{display:block;padding:9px 15px}.test>div{padding:3px 0}.test .counts{display:inline-block;margin-right:12px}}
@media print{.test{background:white;font-size:8pt;display:grid;padding:0}.test>div{padding:5px}.test .sub,.test .counts,.snap time{font-size:8pt}}
"""


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def receipt(name, expected=None):
    check(re.fullmatch("[a-z0-9_]+", name), name)
    data = (GPU / "checks" / (name + ".json")).read_bytes()
    check(not expected or expected == digest(data), "Receipt changed " + name)
    return json.loads(data)


def as_csv(rows, fields):
    f = io.StringIO(newline="")
    out = csv.DictWriter(f, fields, quoting=csv.QUOTE_ALL, extrasaction="ignore")
    out.writeheader()
    out.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def queue(status):
    state = status["state"]
    result = {"review_only": "工程告警，仅供回放", "finished": "队列已结束", "incomplete": "部分任务待复核"}
    note = result.get(state["status"])
    if note is None:
        stage = state.get("stage", "")
        name = {"right10": "1 米", "right025": "0.25 米"}.get(state.get("case"), "")
        action = ("Qwen 生成中" if stage.startswith("turbo_") else "ReCam 采样中"
                  if stage.startswith("recam_") else "三目核验中" if "audit" in stage else "预检中")
        note = ("队列状态待复核" if not state["alive"] else name + " " + action
                if state["status"] == "executing" else "三目核验中" if state["status"] == "auditing" else "等待前序任务")
    rows = []
    for key, label in (("right10", "1 米"), ("right025", "0.25 米")):
        entry = status["groups"][key]
        qwen = sum(entry["cameras"][c]["predictions"] for c in CAM)
        streams = sum(bool(entry["cameras"][c]["video"]) for c in CAM)
        r = entry["readback"]
        info = f"Qwen {qwen}/225 张，ReCam {streams}/3 路"
        if r.get("frames") == 199:
            tag = "原版" if r["version"] == "raw" else "校正版"
            verified = (r["sync_pass"] and r["cross_view_pass"] and not r["review_only"]
                        and r["audit_sha256"] == entry["raw" if tag == "原版" else "aligned"] and streams == 3)
            info = f"{tag}三目工程核验通过" if verified else "工程告警，仅供回放"
        rows.append(f"{label} {info}")
    return note, "。".join(rows) + "。"


def evidence(data):
    status = data["status"]
    check(receipt("tri_full_status") == status, "Update full_data.js after the snapshot")
    grid = receipt("tri_full_grid", status["grid"]["summary"])
    check(grid["verified"] and grid["checkpoint"] == status["protocol"]["checkpoint"]
          and grid["frames"] == 199 and grid["branches"] == 51 and grid["query_count"] == 51*597
          and all(grid[k] == x for k,x in data["grid"].items()), "Incomplete native grid")
    for name, case in grid["cases"].items():
        for c in CAM:
            view = case["cameras"][c]
            check(view["frames"] == 199 and view["state_sha"] == case["states"], name + c)
    for names, end in [("fast2 fast4 slow2 slow4", 107), ("left05 right025 right05", 95),
                       ("ego_yaw4 ego_forward_yaw2 a3_forward a3_joint a3_left a3_yaw", 104),
                       ("steer060", 90), ("restore_a9", 100)]:
        for name in names.split():
            for view in grid["cases"][name]["cameras"].values():
                check(all(last is None or last <= end for _,_,last in view["changes"].values()), name)
    for key in data["existing"]:
        r = receipt("tri_readout_" + key)
        audit = receipt("tri_aligned_" + key, r["audit_sha256"])
        check(r["case"] == key == audit["case"] and r["count"] == audit["frames"] == 199
              and r["audit_pass"] and audit["accepted"] and audit["sync_pass"] and audit["cross_view_pass"], key)
    check("delete_a3" in data["existing"], "Missing revised a3")
    return grid


def report(task, data, grid, stage, progress):
    k = task["key"]
    done, gap = task["done"], task["gap"]
    status = "分项已测"
    refs = [("实测记录", task["src"])]
    native = ""
    count = sum(c["id"] == k for c in grid["cases"].values())
    if count:
        check(task["native"] == dict(done=count, total=count), k + " grid count")
        native = f"{count}/{count} 支"
        refs.append(("五层复测", "tri_full_grid"))
    if k == "R01":
        status = "同环境恢复一致"
        refs.append(("原轨比对", "tri_full_state_cpu"))
    if k == "R02":
        status = "顺序与重试一致"
        refs.extend([("异常测试", "tri_full_state_tests"), ("下游读回", "tri_full_state_readout")])
    if k == "R03":
        done = "提前或落后 2、4 米的四支从 raw108 起共 1,092 张原生图与基准一致。四档停车保持目标偏移。"
        gap = "ReCam 工程核验覆盖停车四档。变速四支的时序外观待验。"
    if k == "R04":
        done = "原三档平滑横移在 raw058 达峰，raw096 起 927 张原生图与基准一致。新增右移 1 米再回正，另保留全程右移 1 米原生对照。"
        gap = "新链路 · " + progress + "整段画质待验。"
        status = stage
        refs.extend([("0.25 米", "full_rig_right025"), ("固定 1 米", "full_rig_fixed10"),
                     ("灯杆", "tri_full_preview"), ("队列", "tri_full_status")])
        if all("raw" in data["groups"][c]["videos"] for c in ("right10","right025")):
            done += " 1 米与 0.25 米各完成 225 次 8 步 Qwen、三路 ReCam 各 199 帧。"
            gap = task["gap"]+" 视觉复核重点为左前灯杆和右前墙沿。"
            for c,label in (("right10","1 米"),("right025","0.25 米")):
                group=data["groups"][c]
                if group.get("selected") in group.get("reviews",{}):
                    r=group["reviews"][group["selected"]]
                    source=Path(r["file"]).stem
                    measured=receipt(source)
                    check(measured["images"]==597 and measured["verified"] and
                          measured["accepted"]==group["passed"], "Unbound R04 summary")
                    refs.append((label+" 核验",source))
    if k == "R05":
        done = "4° 偏航和前移 1 米加 2° 偏航从 raw105、0.6 米连续转向从 raw091 起恢复原生基准。两种投影算法最大差 3.3×10⁻¹¹ 像素。"
        gap = "已核对标志中心的投影计算。实拍地标、贴地效果和转向画质待验。"
    if k == "R06":
        done = "三目 597 张 a9 归属为零，物理框同步移除。正前 a20 最多新增 1,997 个归属像素。恢复支从 raw101 起五层摘要与基准一致。"
    if k == "R11":
        vision = data["vision"]
        missed = [r for r in vision if not r["screen"]]
        check(len(vision) == 6 and all(r["certified"] and r["contact"] is not None for r in vision)
              and len(missed) == 1 and missed[0]["branch"] == "brake" and missed[0]["delay"] == "0", k)
        fallback = receipt("tri_full_vision_fallback")
        replay = fallback["normal_action_replay"].values()
        test = fallback["image_test"]
        check(fallback["verified"] and not any(x["changed_actions"] for x in replay), "Changed actions")
        status = "后距筛查未过"
        done = ("原生三目 RGB，延迟 0、3、6 帧，各测原轨和制动。首版 6 组均接触，改进版 6 组无接触。"
                f"失图后目标速度反升由 {test['before']['episodes_with_increase']} 组降至 {test['after']['episodes_with_increase']} 组，"
                f"{sum(x['packets'] for x in replay):,} 次正常动作不变。")
        gap = f"零延迟制动组后距最低 {missed[0]['rear']:.3f} 米，低于 2 米。延迟 3 帧时 raw065 有一次目标失配。"
        refs.extend([("改进版", "tri_full_vision_guard"), ("失图复测", "tri_full_vision_fallback")])
        retest = data.get("vision_retest")
        if retest:
            check(receipt(retest["src"])["verified"] and retest["status"] and retest["done"], "R11 retest")
            status = retest["status"]
            for other in data.get("vision_versions",[])[:-1]:
                check(receipt(other["src"])["verified"], "R11 history")
                refs.append((f'{other["margin"]:.2f} 米', other["src"]))
                done += other["done"]
            done += retest["done"]
            gap = "前次复测 · " + gap + "本次 · " + retest["gap"]
            refs.append(("最新复测", retest["src"]))
    if k == "R13":
        status = "校正版工程已验"
        raw = receipt("tri_audit_delete_a3")
        final = receipt("tri_full_a3_final")
        check(final["audit_sha256"] == receipt("tri_readout_delete_a3")["audit_sha256"], "a3 audit")
        m = final["measures"]
        done = (f"正前、右前同步删除 199 对，分别修复 116、135 帧。三路 a3 归属为零，左前原生不变。"
                f"原版 {len(raw['cross_view_failures'])} 项跨视角告警，校正后 199 组读回通过。")
        gap = (f"右前 raw090 旧误线区域异常增亮由 {m['rejected']['white']:,} 降至 {m['aligned']['white']} 像素。"
               "工程车边缘模糊，标线、阴影与交接帧仍需复核。")
        refs.extend([("原版", "tri_audit_delete_a3"), ("校正版", "tri_aligned_delete_a3"), ("误线复查", "tri_full_a3_final")])
    if k == "R14":
        done = "a3 前移 2 米、左移 0.8 米、偏航 8° 及组合从 raw105 起共 1,128 张五层摘要与基准一致。组合运动的扫掠间隙下界约 0.250 米。"
    if k == "R15":
        done = "让行与受阻各 597 张原生图。让行组 raw023 跨线，raw043 起回正，最小前后净距 2.03、2.02 米。受阻组 raw020 放弃。"
        gap = "两组自车早停 1.30 米、a20 前移 2.20 米，让行组 a9 再前移 3.65 米。原车位静态暗痕待修。"
        refs.extend([("让行条件", "tri_full_actors"), ("暗痕", "tri_full_merge_probe")])
    if k == "R16":
        a7 = data["groups"].get("a7_delete")
        status = "ReCam 仅正前"
        if a7:
            result = a7["audit"]
            status = ("三目工程通过" if a7.get("passed",result["accepted"]) else "三目工程告警") if result["verified"] else "右前 ReCam 待验"
    if k in ("R17", "R18", "R19"):
        status = "物理层已测"
    if k == "R20":
        status = "车距对照一致"
        gap = "仅自车少走时右前原生图改变。此项只测原生观测。"
    if k == "R22":
        status = "离线提前分叉"
        refs.append(("离线配对", "tri_full_controls"))
    prior = ""
    if k in PRIOR:
        keys = [name for name in PRIOR[k] if name in data["existing"]]
        prior = f"{len(keys)}/{len(PRIOR[k])} 组"
        refs.extend(("读回 " + str(i+1) if len(keys)>1 else "读回", "tri_readout_"+key) for i,key in enumerate(keys))
    for _,name in refs:
        check((GPU / "checks" / (name + ".json")).is_file(), name)
    return dict(status=status, done=done, gap=gap, refs=refs, native=native, prior=prior)


def insert(page, anchor, text, style=False):
    start, end = ("/*full-matrix*/","/*end-matrix*/") if style else ("<!--full-matrix-->","<!--end-matrix-->")
    check(page.count(anchor) == 1, "Missing or repeated anchor " + anchor)
    return page.replace(anchor, start + text + end + anchor)


def render(raw_page, raw_csv, raw_data):
    reader = csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames[:24]
    rows = list(reader)
    check(reader.fieldnames[24:] in [[], EXTRA], "Unrecognized CSV update")
    # Reconstruct the input CSV used for the original measurements without altering its receipt.
    baseline = [dict(r, 验收状态="待验证", 实测记录路径="") for r in rows]
    check(digest(as_csv(baseline, fields)) == BASE, "Matrix requirements changed, review before refreshing")
    page = re.sub(r"<!--full-matrix-->.*?<!--end-matrix-->|/\*full-matrix\*/.*?/\*end-matrix\*/",
                  "", raw_page.decode("utf-8"), flags=re.S)
    data = json.loads(raw_data.decode("utf-8").split("window.R04=",1)[1].strip().rstrip(";"))
    grid = evidence(data)
    stamp = datetime.fromtimestamp(data["status"]["asof"], timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    stage, progress = queue(data["status"])
    shifts=[data["groups"][c] for c in ("right10","right025")]
    if all("raw" in r["videos"] and "selected" in r for r in shifts):
        stage=f"{sum(r['passed'] for r in shifts)}/2 组三目工程通过"
    check(len(rows) == len(data["tasks"]) == len(SCOPE), "Row count")
    page = insert(page, "@media(max-width:1100px){", CSS, style=True)
    info = (f'<div class="snap"><strong>实测快照</strong>　<time>{stamp} UTC+8</time>　'
            f'<a href="{LINK}full.html#runs">新横移 · {html.escape(stage)} ↗</a><br>'
            f'35K 原生复测 51 支 × 199 时刻 × 3 摄，共 {grid["query_count"]:,} 路查询，'
            f'{grid["distinct_camera_calls"]:,} 次独立渲染。'
            f'<a href="{LINK}index.html">既有 {len(data["existing"])} 组 ReCam</a> 已核对同步、跨视角和读回。'
            '画质与策略反馈分开验收。</div>')
    page = insert(page, '<div class="tools" role="search"', info)
    full = (GPU / "full.html").read_text(encoding="utf-8")
    for r,t,scope in zip(rows, data["tasks"], SCOPE):
        k = r["需求编号"]
        check((k,r["优先级"],r["需求名称"]) == (t["key"],t["level"],t["name"]), k)
        p = report(t, data, grid, stage, progress)
        links = [(label,CHECKS+name+".json") for label,name in p["refs"]]
        if k in ("R12","R15"):
            extra = {
                "R12": ("7.4、7.8、8.2 秒", "独立停车起步试验中，a20 在 7.0 秒加强制动，a9、自车、a0 的指令于 7.4、7.8、8.2 秒依次分叉。"),
                "R15": ("3.4 秒接受并线", "独立互动试验中，a3 在自车让行时于 3.4 秒接受并线，自车保速时在 4 秒后放弃。"),
            }
            signature, result = extra[k]
            if signature in full:
                p["done"] += result
                anchor = "traffic" + k[1:]
                links.append(("独立交通对照", LINK + "full.html" + ("#"+anchor if f'id="{anchor}"' in full else "")))
        r["验收状态"] = p["status"]
        r["实测记录路径"] = links[0][1]
        r.update(zip(EXTRA, [scope,p["done"],p["gap"],p["native"],p["prior"]," | ".join(url for _,url in links[1:]),stamp]))
        stats = "".join(f'<span class="counts">{label} {v}</span>' for label,v in
                        [("原生全段",p["native"]),("既有 ReCam",p["prior"])] if v)
        refs = "".join(f'<a href="{url}" target="_blank" rel="noopener">{label} ↗</a>' for label,url in links)
        text = (f'<tr class="measured"><td colspan="4"><div class="test"><div>'
                f'<strong>{scope}</strong> · {html.escape(p["status"])}{stats}</div>'
                f'<div><span class="sub">实测</span>{html.escape(p["done"])}<div class="evidence">{refs}</div></div>'
                f'<div><span class="pending">范围与待验　</span>{html.escape(p["gap"])}</div></div></td></tr>')
        page = insert(page, f'<tr class="extra" id="{k}d"', text)
    out = as_csv(rows, fields+EXTRA)
    check(page.count('<tr class="measured">') == 22 and
          list(csv.DictReader(io.StringIO(out.decode("utf-8-sig")))) == rows, "Round trip")
    return page.encode("utf-8"), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check for stale matrix data without writing")
    args = parser.parse_args()
    old = PAGE.read_bytes(), CSV.read_bytes()
    raw = SOURCE.read_bytes()
    result = render(*old, raw)
    check(result == render(*result, raw), "Non-repeatable output")
    check(old == (PAGE.read_bytes(),CSV.read_bytes()) and SOURCE.read_bytes() == raw, "Concurrent edit")
    if args.check:
        check(old == result, "Matrix snapshot needs refresh")
    else:
        for path,original,payload in zip((PAGE, CSV), old, result):
            if original == payload:
                continue
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                f.write(payload)
            try:
                check(path.read_bytes() == original, "Concurrent edit to " + path.name)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    print("22 rows, original baseline verified", *map(len, result))


if __name__ == "__main__":
    main()
