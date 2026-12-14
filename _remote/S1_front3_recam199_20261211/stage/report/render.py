"""Build both entry points from verified local media and the current queue snapshot."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
from PIL import Image

from common import ABC, CAMERAS, D, HERE, REPORT, SELECTED_SHA, checked_media_path, emit, read, sha256, write

STAGES = {"native", "native_recam_crop", "actual", "recam", "delete_native", "delete_qwen", "delete_recam",
          "delete_qwen_background", "delete_qwen_foreground"}
COMPONENT_BEGIN = "<!-- S1_RECAM199_BEGIN -->"
COMPONENT_END = "<!-- S1_RECAM199_END -->"
LOADER = """<!-- S1_RECAM199_BEGIN -->
<section id="s1-recam199" data-s1-recam199-viewer aria-label="三摄199时刻同步工作台"></section>
<link rel="stylesheet" href="../../research/S1_front3_recam199_20261211/workbench.css">
<script defer src="../../research/S1_front3_recam199_20261211/data.js"></script>
<script defer src="../../research/S1_front3_recam199_20261211/workbench.js"></script>
<!-- S1_RECAM199_END -->"""


def inject_abc(text: str) -> str:
    if COMPONENT_BEGIN in text:
        start = text.index(COMPONENT_BEGIN)
        end = text.index(COMPONENT_END, start) + len(COMPONENT_END)
        return text[:start] + LOADER + text[end:]
    # The existing local historical page is retained. On the target branch this
    # path initially did not exist, so publish.py creates a small new entry.
    at = text.index("</nav>") + len("</nav>") if "</nav>" in text else text.index("<main>") + len("<main>")
    text = text[:at] + "\n" + LOADER + "\n" + text[at:]
    if '<nav>' in text:
        text = text.replace('<nav>', '<nav><a href="#s1-recam199">本轮原机位199时刻</a>', 1)
    return text


def new_abc() -> str:
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三摄原机位199时刻 · A/B/C工作台入口</title><style>:root{{color-scheme:dark}}body{{margin:0;background:#09121b;color:#e4edf4;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}}main{{max-width:1560px;margin:auto;padding:clamp(12px,2.5vw,34px)}}h1{{font-size:clamp(25px,3vw,37px);line-height:1.3;margin:0 0 8px}}a{{color:#9ddacf}}p{{color:#a4b7c7}}</style></head><body><main><h1>三摄原机位 · 199时刻工作台</h1><p>保留 A9 的三摄视频与删除 A9 的正前视视频。</p>{LOADER}<p><a href="../../research/S1_front3_recam199_20261211/">本轮报告与证据</a>　<a href="../../research/S1_front3_vehicle_box_only_20261210/continuation/video_review.html">历史独立试验：右移1米／121帧</a></p><p>免责声明：图片可查看不等于画质及跨视角一致性验收通过。</p></main></body></html>'''


def validate_row(row: dict) -> bool:
    if row.get("stage") not in STAGES or row.get("camera") not in CAMERAS or not 0 <= row.get("raw", -1) < 199:
        raise ValueError(f"Invalid preview identity: {row}")
    path = checked_media_path(row["file"])
    if not path.is_file():
        return False
    blob = path.read_bytes()
    if sha256(blob) != row["sha256"]:
        return False
    with Image.open(io.BytesIO(blob)) as rgb:
        rgb.load()
        if rgb.size != (row["width"], row["height"]):
            raise ValueError(f"Decoded dimensions differ: {path}")
    return True


def render(state=None):
    REPORT.mkdir(parents=True, exist_ok=True)
    if state is None:
        state = read(HERE / "input_state.json", {"phase": None, "active": None, "jobs": {}, "power_policy": "KEEP_ON"})
    if state.get("selected_checkpoint_sha256"):
        assert state["selected_checkpoint_sha256"] == SELECTED_SHA
    rows = {}
    sources = []
    artifacts = []
    for name in ("native_preview", "recam_index", "qwen_index"):
        path = D / f"manifests/{name}.json"
        manifest = read(path)
        if not manifest:
            continue
        sources.append(dict(file=path.name, sha256=sha256(path.read_bytes())))
        for row in manifest.get("rows", []):
            if not validate_row(row):
                continue
            key = (row["stage"], row["camera"], row["raw"])
            if key in rows and rows[key]["sha256"] != row["sha256"]:
                raise ValueError(f"Ambiguous image identity: {key}")
            rows[key] = row
        for row in manifest.get("artifacts", []):
            media = checked_media_path(row["file"])
            if media.is_file() and sha256(media.read_bytes()) == row["sha256"]:
                artifacts.append(row)
    images, counts = {}, {}
    for (stage, camera, raw), row in sorted(rows.items()):
        images.setdefault(stage, {}).setdefault(camera, {})[str(raw)] = {
            key: row[key] for key in ("file", "sha256", "width", "height", "provenance") if key in row}
        counts[stage] = counts.get(stage, 0) + 1
    statuses = dict(state.get("report_stage_status", {}))
    jobs = state.get("jobs", {})
    for stage, job in (("delete_native", "qwen_layers_full"), ("delete_qwen", "qwen_all"), ("delete_recam", "recam_edit_front")):
        if job in jobs:
            statuses[stage] = jobs[job].get("status", "pending")
    keep_status = [jobs[key].get("status") for key in ("recam_keep_left", "recam_keep_front", "recam_keep_right") if key in jobs]
    if keep_status:
        statuses["recam"] = ("complete" if all(x == "complete" for x in keep_status) else
                               "running" if "running" in keep_status else "failed" if "failed" in keep_status else "queued")
    for stage, job in (("recam_smoke", "recam_smoke"), ("qwen_smoke", "qwen_smoke")):
        if job in jobs:
            statuses[stage] = jobs[job].get("status", "pending")
    contract = dict(raw_range=[0, 198], fps=10, cameras=list(CAMERAS), offset_m=0, selected_step=35000,
                    checkpoint_sha256=SELECTED_SHA, recam_windows=[[0,120],[78,198]],
                    donor_cut_raw=99, blend=False, front_edit="original C fixed-reference two-layer Qwen then ReCam",
                    side_edit="pending")
    data = dict(schema=1, contract=contract, state=state, counts=counts, images=images,
                preferred="recam" if counts.get("recam") == 597 else "native", job_status=statuses,
                artifacts=artifacts)
    recam = read(D / "manifests/recam_index.json", {})
    emit(REPORT / "manifest.json", dict(schema=1, contract=contract, sources=sources, rows=list(rows.values()),
                                        counts=counts, artifacts=artifacts, complete_routes=recam.get("complete_routes", [])))
    emit(REPORT / "state.json", state)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    write(REPORT / "data.js", ("window.S1Recam199Data=" + payload + ";window.dispatchEvent(new Event('s1-recam199-data'));\n").encode())
    for name in ("workbench.css", "workbench.js"):
        write(REPORT / name, (HERE / name).read_bytes())
    write(REPORT / "index.html", (HERE / "index.template.html").read_bytes())
    D.joinpath("media").mkdir(parents=True, exist_ok=True)
    link = REPORT / "media"
    if link.exists():
        assert link.resolve() == (D / "media").resolve(), f"Unexpected media directory: {link}"
    else:
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"New-Item -ItemType Junction -Path '{link}' -Target '{D / 'media'}' | Out-Null"], check=True)
    current = ABC / "index.html"
    write(current, inject_abc(current.read_text(encoding="utf-8-sig")).encode())
    emit(REPORT / "checks/local_manifest.json", dict(counts=counts, sources=sources,
         verified_images=len(rows), media_bytes=sum(checked_media_path(row["file"]).stat().st_size for row in rows.values()),
         media_root=str(D / "media"), queue_snapshot_separate_from_image_availability=True))
    print("Rendered verified media:", counts, flush=True)


if __name__ == "__main__":
    render()
