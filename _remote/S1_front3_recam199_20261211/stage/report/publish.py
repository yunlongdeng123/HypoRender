"""Fast-forward the user's named branch with a narrowly constructed tree."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import time

from branch_audit import ABC_PATH, DB, git, setup
from common import BRANCH, D, HERE, REPORT, WORK, checked_media_path, emit, read, sha256, write
from render import inject_abc, new_abc

RUN = "S1_front3_recam199_20261211"
STATUS_PATH = "docs/RESEARCH_STATUS.md"
EXPERIMENTS_PATH = "docs/EXPERIMENTS.md"
NAV_PATH = "docs/v9/README.md"


def blob_id(blob):
    return hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()


def head():
    line = git("ls-remote", "--heads", "origin", BRANCH).decode().splitlines()
    assert len(line) == 1
    return line[0].split()[0]


def text_at(commit, path, default=None):
    if not git("ls-tree", "--name-only", commit, path).strip():
        if default is None:
            raise FileNotFoundError(path)
        return default
    return git("show", f"{commit}:{path}").decode("utf-8-sig")


def docs(previous, manifest, state):
    counts = manifest["counts"]
    active_names = {"qwen_layers_full": "35K 全199时刻分层导出", "qwen_all": "前视固定参考Qwen双层199帧",
                    "recam_smoke": "ReCam真实GPU smoke", "qwen_smoke": "Qwen真实GPU smoke",
                    "recam_keep_front": "正前视ReCam", "recam_keep_left": "左前视ReCam",
                    "recam_keep_right": "右前视ReCam", "recam_edit_front": "前视删A9 ReCam"}
    active = active_names.get(state.get("active"), state.get("active") or "无活动工作器（以快照为准）")
    stamp = state.get("updated_at_sgt") or state.get("observed_at_sgt") or "快照时间未提供"
    queue = state.get("jobs", {})
    status_lines = [f"- `{key}`：`{value.get('status', 'unknown')}`。" for key, value in queue.items()]
    validated = read(REPORT / "checks/final_delivery_validation.json", {})
    final = (state.get("phase") == "gpu_routes_complete" and validated.get("passed") and
             validated.get("manifest_sha256") == sha256((REPORT / "manifest.json").read_bytes()))
    delivery = (
        "四条正式视频均为199帧、10Hz，已完成独立解码及每摄43帧重叠检查。正前视Qwen的398张模型输入由35K原生图层逐像素复算，398次双层调用及199帧合成的来源核验通过。"
        if final else "远端队列按真实GPU验收、三摄正式ReCam、前视固定参考Qwen、删车ReCam推进。本页标注当前已同步的正式帧。"
    )
    snapshot = f'''# 当前研究状态

更新：{stamp}（Asia/Singapore）。

当前阶段：scene-065 三摄原机位199时刻的ReCam视频处理及前视固定参考分层删A9；当前快照活动任务为{active}。用户指定发布分支为 `research/worldsim-v9-layered-diffusion-editing`。

本轮复用车辆框筛选版分层高斯场（S1）35K，权重SHA `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。raw000–198、10Hz、三摄原机位0米；ReCam两个121帧窗口覆盖0–120与78–198，以raw98/99固定切点取199帧。前视删A9使用原C固定外观参考的静态层与A20车辆层合成，再进入同机位ReCam；左右前视删车待开展。

本机已通过图片清单与解码核验：原生完整画幅{counts.get('native',0)}/597，ReCam同视场原生条件{counts.get('native_recam_crop',0)}/597，三摄ReCam新输出{counts.get('recam',0)}/597；前视原生删除{counts.get('delete_native',0)}/199、Qwen合成{counts.get('delete_qwen',0)}/199、最终ReCam{counts.get('delete_recam',0)}/199。逐帧入口与组件图见 [本轮报告](../deliverables/research/{RUN}/index.html)、[A/B/C工作台入口](../{ABC_PATH}#s1-recam199)。

执行状态与图片数量分别记录：

{chr(10).join(status_lines)}

{delivery} 实例保持开机，模型与原始实验数据保存在远端。

历史新视角结果继续见 [2026-12-09汇总](v9/LATEST_RESULTS.md)。本轮与既有前视右移1米／121帧试验单列，未新增场景训练。

task/run=`{RUN}`；human_verdict=null；failure_ledger_delta=none。

免责声明　原机位0米未列入ReCam公开的离散训练偏移。相机间一致性及三维、闭环效果仍待科学验收。
'''
    experiments = text_at(previous, EXPERIMENTS_PATH)
    begin, end = "<!-- S1_RECAM199_INDEX_BEGIN -->", "<!-- S1_RECAM199_INDEX_END -->"
    entry = f'''{begin}
## scene-065 三摄原机位199时刻（2026-12-11）

- `{RUN}`：[逐帧工作台、组件与媒体来源](../deliverables/research/{RUN}/index.html)，[同raw的A/B/C入口](../{ABC_PATH}#s1-recam199)。输入为车辆框版S1 35K、三摄原机位与同摄实拍参考；前视删A9沿用原C固定参考双层Qwen后接ReCam。当前阶段与执行范围见[RESEARCH_STATUS](RESEARCH_STATUS.md)。human_verdict=null；failure_ledger_delta=none。
{end}'''
    if begin in experiments:
        experiments = re.sub(re.escape(begin) + r".*?" + re.escape(end), lambda _: entry, experiments, flags=re.S)
    else:
        at = experiments.index("\n")
        experiments = experiments[:at+1] + "\n" + entry + "\n" + experiments[at+1:]
    navigation = text_at(previous, NAV_PATH)
    navrow = f"| 三摄原机位199时刻与前视分层编辑 | [逐帧工作台](../../deliverables/research/{RUN}/index.html) · [A/B/C入口](../../{ABC_PATH}#s1-recam199) |"
    if navrow not in navigation:
        navigation = navigation.replace("|---|---|", "|---|---|\n" + navrow, 1)
    return {STATUS_PATH:snapshot.encode(), EXPERIMENTS_PATH:experiments.encode(), NAV_PATH:navigation.encode()}


def source_files():
    stage = HERE.parent
    result = []
    for folder in (stage / "queue", stage / "qwen", stage / "recam", HERE):
        result.extend(path for path in sorted(folder.iterdir()) if path.is_file() and
                      path.suffix in {".py", ".json", ".js", ".css", ".html", ".md"} and
                      path.name != "input_state.json")
    return result


def gather(previous):
    manifest = read(REPORT / "manifest.json")
    state = read(REPORT / "state.json")
    browser = read(REPORT / "checks/browser.json")
    assert browser and browser["manifest_sha256"] == sha256((REPORT / "manifest.json").read_bytes()), "Run browser.py for current manifest"
    contents = {}
    media = {}
    for path in source_files():
        contents[path.relative_to(WORK).as_posix()] = path.read_bytes()
    for path in [*sorted(REPORT.glob("*.html")), *sorted(REPORT.glob("*.js")), *sorted(REPORT.glob("*.css")),
                 REPORT/"manifest.json",REPORT/"state.json", *sorted((REPORT/"checks").glob("*.json"))]:
        if not path.name.startswith(("git_", "publication_")):
            contents[path.relative_to(WORK).as_posix()] = path.read_bytes()
    for row in [*manifest["rows"], *manifest.get("artifacts", [])]:
        path = checked_media_path(row["file"])
        blob = path.read_bytes()
        assert sha256(blob) == row["sha256"]
        name = REPORT.relative_to(WORK).as_posix() + "/" + row["file"]
        contents[name] = blob
        media[name] = path
    target_abc = text_at(previous, ABC_PATH, "")
    contents[ABC_PATH] = (inject_abc(target_abc) if target_abc else new_abc()).encode()
    contents.update(docs(previous, manifest, state))
    archive = read(REPORT / "checks/historical_archive.json")
    if archive:
        for row in archive["published_files"]:
            path = WORK / row["path"]
            blob = path.read_bytes()
            assert sha256(blob) == row["sha256"]
            contents[row["path"]] = blob
            if path.suffix in {".webp", ".mp4"}:
                media[row["path"]] = path
    assert all(len(blob) < (32_000_000 if name.endswith(".mp4") else 8_000_000) for name, blob in contents.items())
    return contents, media, manifest


def verify_independent(commit, contents):
    directory = D / "publication/independent.git"
    if not (directory / "config").is_file():
        subprocess.run(["git", "init", "--bare", str(directory)], check=True, capture_output=True)
    def independent(*args):
        result = subprocess.run(["git", "-c", "http.proxy=http://127.0.0.1:10808", "-c", "http.version=HTTP/1.1",
                                 "--git-dir",str(directory),*args], capture_output=True, timeout=180)
        if result.returncode:raise RuntimeError(result.stderr.decode(errors="replace")[-1000:])
        return result.stdout
    independent("fetch", "--depth=1", "--filter=blob:none", "https://github.com/yunlongdeng123/Motion-Proj.git", BRANCH)
    assert independent("rev-parse", "FETCH_HEAD").decode().strip() == commit
    tree = independent("ls-tree", "-r", "-z", commit)
    entries = {item.split(b"\t",1)[1].decode():item.split(b"\t",1)[0].split()[2].decode()
               for item in tree.split(b"\0") if item}
    assert all(entries.get(name) == blob_id(blob) for name, blob in contents.items())
    refs = independent("ls-remote", "--heads", "https://github.com/yunlongdeng123/Motion-Proj.git", BRANCH)
    assert refs.split()[0].decode() == commit
    return dict(fresh_fetch_commit=commit, verified_tree_blobs=len(contents), independent_ref=True)


def publish(label):
    setup()
    previous = head()
    git("fetch", "--depth=1", "--filter=blob:none", "origin", BRANCH)
    assert git("rev-parse", "FETCH_HEAD").decode().strip() == previous, "Target advanced; rerun against latest tip"
    contents, media, manifest = gather(previous)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    snapshot = D / f"publication/snapshots/{stamp}_{label}"
    snapshot.mkdir(parents=True, exist_ok=True)
    physical = []
    names = sorted(contents)
    for name in names:
        if name in media:
            path = media[name]
        else:
            path = snapshot / name
            write(path, contents[name])
        physical.append(path)
    hashes = git("hash-object", "-w", "--stdin-paths", body="".join(str(path)+"\n" for path in physical).encode()).decode().splitlines()
    assert len(hashes) == len(names)
    assert all(actual == blob_id(contents[name]) for name, actual in zip(names, hashes))
    index = snapshot / "git.index"
    git("read-tree", previous, index=index)
    index_rows = "".join(f"100644 {oid}\t{name}\n" for name, oid in zip(names, hashes))
    git("update-index", "--index-info", body=index_rows.encode(), index=index)
    git("diff", "--cached", "--check", previous, index=index)
    staged = git("diff", "--cached", "--name-status", previous, index=index).decode()
    write(snapshot / "staged_diff.txt", staged.encode())
    changed = {line.split("\t", 1)[1] for line in staged.splitlines()}
    assert changed <= set(contents), "Unexpected target path changed"
    assert all(not line.startswith("D\t") for line in staged.splitlines())
    tree = git("write-tree", "--missing-ok", index=index).decode().strip()
    commit = git("commit-tree", tree, "-p", previous, "-m", f"feat(v9): add original-camera 199-frame review workbench ({label})").decode().strip()
    outgoing = git("rev-list", "--objects", "--missing=print", commit, "--not", previous).splitlines()
    assert not any(line.startswith(b"?") for line in outgoing), "Publication has missing outgoing objects"
    assert head() == previous, "Target advanced during staging; rerun without forcing"
    # The parent is a partial clone. Avoid probing unchanged promisor blobs as delta bases.
    git("-c", "pack.window=0", "-c", "pack.depth=0", "push", "--no-thin", "origin", commit + ":" + BRANCH, timeout=600)
    assert head() == commit
    verify = verify_independent(commit, contents)
    receipt = dict(commit=commit, parent=previous, branch=BRANCH, fast_forward=True, forced_update=False,
                   changed_files=len(changed), verified_files=len(contents), media_files=len(media),
                   media_bytes=sum(len(contents[name]) for name in media), counts=manifest["counts"],
                   snapshot=str(snapshot), verification=verify,
                   manifest_sha256=sha256((REPORT/"manifest.json").read_bytes()))
    emit(REPORT / f"checks/git_{label}.json", receipt)
    emit(D / "checks/git_latest.json", receipt)
    print(receipt, flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="launch", choices=("launch","history","progress","complete"))
    publish(parser.parse_args().label)
