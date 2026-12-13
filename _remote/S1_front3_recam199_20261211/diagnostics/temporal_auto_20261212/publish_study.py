"""独立发布正前视时序报告。默认只读离线检查，--check-base 仅核对旧依赖。

在报告目录中填写 publication.json（仅作输入，勿放密钥）。
必填 status 为当前状态 Markdown，summary 为单行实验索引。
选填 updated、failure_ledger_refs（数组）、failure_ledger_delta。
metrics 可列报告目录下额外的 JSON 文件名，videos 可列本轮媒体目录下的 MP4 文件名。
仅 --push 联网，使用目标分支最新提交为父节点，禁止强推。
"""
from __future__ import annotations

import argparse
import ast
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import posixpath
import re
import sys
import time
from urllib.parse import urlsplit

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage/report"))
from branch_audit import DB, git
from common import BRANCH, D, REPORT, SELECTED_SHA, WORK, checked_media_path, emit, read, sha256
from publish import blob_id, head, verify_independent

RUN = HERE.name
PILOT = "temporal_pilot_20261212"
AUDIT = "raw103_gpu_20261212/remote_cpu_audit.py"
ROOT = REPORT.relative_to(WORK).as_posix()
REPORT_DIR = REPORT / RUN
STATUS, INDEX, NAV = "docs/RESEARCH_STATUS.md", "docs/EXPERIMENTS.md", "docs/v9/README.md"
TRACKING = BRANCH.replace("refs/heads/", "refs/remotes/origin/")
URL = "https://github.com/yunlongdeng123/Motion-Proj.git"
PRIOR_LINK = "../raw103_diagnosis_20261212/gpu.html"
LEGACY_LINKS = {
    "../../S1_history_condition_diagnosis_20261204/index.html": "docs/v9/HISTORY_CONDITION_DIAGNOSIS.md",
    "../../S1_history_dual57_20261205/index.html": "docs/v9/HISTORY_LOCAL57.md",
}


def tree_at(commit):
    data = git("ls-tree", "-r", "-z", commit, "--", ROOT, HERE.parent.relative_to(WORK).as_posix(), "docs")
    return {row.split(b"\t", 1)[1].decode(): row.split(b"\t", 1)[0].split()[2].decode()
            for row in data.split(b"\0") if row.startswith((b"100644 blob ", b"100755 blob "))}


def read_small(path, limit=8_000_000):
    assert path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit, path
    return path.read_bytes()


def image_bytes(rel, size):
    data = read_small(checked_media_path("media/" + rel))
    with Image.open(io.BytesIO(data)) as im:
        assert im.size == size and im.format == Path(rel).suffix[1:].upper(), rel
        im.load()
    return data


def old_recam(i):
    window = "w000_120" if i <= 98 else "w078_198"
    return f"delete_recam/front/{window}/raw{i:03}.webp"


def baseline(tree):
    old = {}
    for raw in range(199):
        for rel in (f"qwen/delete_qwen/raw{raw:03}.png", f"qwen/delete_native/raw{raw:03}.png", old_recam(raw)):
            key = f"{ROOT}/media/{rel}"
            data = image_bytes(rel, (832, 480) if rel.endswith(".webp") else (480, 320))
            assert tree.get(key) == blob_id(data), f"旧媒体缺失或已变更 {key}"
            old[key] = data
    return old


def js_data(blob, variable):
    match = re.fullmatch(r"\s*window\." + variable + r"\s*=\s*(\{.*\})\s*;?\s*",
                         blob.decode("utf-8-sig"), re.S)
    assert match, f"预期 window.{variable} 赋值为 JSON 对象"
    return json.loads(match[1])


def dependencies(tree):
    # 旧探针页面与输入配置不改写。只在发布副本中修复目标分支不存在的导航。
    files = {}
    prefix = f"{ROOT}/{PILOT}"
    for name in ("index.html", "style.css", "review.js", "canonical.js", "matched.js", "tire_iou.js",
                 "data.js", "evidence.json", "canonical.json", "matched.json", "tire_iou.json"):
        files[f"{prefix}/{name}"] = read_small(REPORT / PILOT / name)
    page = files[f"{prefix}/index.html"].decode("utf-8-sig")
    if f"{ROOT}/raw103_diagnosis_20261212/gpu.html" not in tree:
        page = page.replace(PRIOR_LINK, "../index.html").replace("上次 ReCam 定位实验 ↗", "三摄工作台 ↗")
    for link, target in LEGACY_LINKS.items():
        if posixpath.normpath(posixpath.join(prefix, link)) not in tree:
            page = page.replace(link, posixpath.relpath(target, prefix))
    files[f"{prefix}/index.html"] = page.encode()
    for name, js, var in (("evidence", "data", "pilot"), ("canonical", "canonical", "canonical"),
                          ("matched", "matched", "matched"), ("tire_iou", "tire_iou", "tireIou")):
        obj = json.loads(files[f"{prefix}/{name}.json"])
        assert obj == js_data(files[f"{prefix}/{js}.js"], var), name
        if name == "evidence":
            assert obj["checkpoint"] == SELECTED_SHA
            previews = list(obj["files"])
            expected = dict(obj["sources"])
        elif name in ("canonical", "matched"):
            previews.extend(r["preview"] for r in obj["outputs"])
            expected["canonical.py" if name == "canonical" else "scale_control.py"] = obj["source_sha256"]
    for item in previews:
        name = item["name"]
        assert re.fullmatch(r"(?:hard|extended|soft_evaluation|canonical|matched)_[0-9]{3}\.png", name), name
        data = image_bytes(f"{PILOT}/{name}", (125, 98))
        assert len(data) == item["bytes"] and sha256(data) == item["sha256"], name
        files[f"{ROOT}/media/{PILOT}/{name}"] = data
    assert len(previews) == len({p["name"] for p in previews}) == 92
    audit = HERE.parent / AUDIT
    data = read_small(audit if audit.is_file() else D / "checks/raw103/remote_cpu_audit.py")
    assert sha256(data) == read(REPORT / "raw103_diagnosis_20261212/evidence.json")["audit_script_sha256"]
    files[audit.relative_to(WORK).as_posix()] = data
    for name, digest in expected.items():
        assert re.fullmatch(r"[a-z_]+\.py", name)
        path = HERE.parent / PILOT / name
        data = read_small(path)
        assert sha256(data) == digest, path
        files[path.relative_to(WORK).as_posix()] = data
    for path in sorted(HERE.glob("*.py")):
        files[path.relative_to(WORK).as_posix()] = read_small(path)
    return files


def extras(config, field, suffix):
    names = config.get(field, [])
    assert isinstance(names, list) and len(set(names)) == len(names)
    for name in names:
        assert re.fullmatch(r"[A-Za-z0-9_-]+\." + suffix, name) and name not in ("publication.json", "summary.json")
        yield name


def study(files, old):
    config = read(REPORT_DIR / "publication.json")
    assert isinstance(config, dict), f"请先填写 {REPORT_DIR / 'publication.json'}"
    for name in ("status", "summary"):
        assert isinstance(config[name], str) and config[name].strip()
    assert len(config["summary"].splitlines()) == 1
    prefix = f"{ROOT}/{RUN}"
    for name in ("index.html", "review.js", "style.css", "data.js", "summary.json", *extras(config, "metrics", "json")):
        data = read_small(REPORT_DIR / name)
        if name.endswith(".json"):
            json.loads(data)
        files[f"{prefix}/{name}"] = data
    for name in extras(config, "videos", "mp4"):
        path = checked_media_path(f"media/{RUN}/{name}")
        data = read_small(path, 32_000_000)
        assert data[4:8] == b"ftyp", path
        files[f"{ROOT}/media/{RUN}/{name}"] = data
    obj = js_data(files[f"{prefix}/data.js"], "autoStudy")
    assert obj["status"] == "complete", "仅发布已完成的时间轴"
    assert sorted(r["raw"] for r in obj["rows"]) == list(range(199))
    for row in obj["rows"]:
        i = row["raw"]
        assert row["oldReCam"] == "../media/" + old_recam(i), (i, row["oldReCam"])
        original = f"qwen/delete_qwen/raw{i:03}.png"
        for stage, size in (("qwen", (480, 320)), ("recam", (832, 480))):
            if stage == "qwen" and i < 57 and row[stage] == "../media/" + original:
                continue
            path = row[stage]
            stem = f"{RUN}/{stage}/raw{i:03}"
            assert path in (f"../media/{stem}.png", f"../media/{stem}.webp"), (i, stage, path)
            rel = path.removeprefix("../media/")
            data = image_bytes(rel, size)
            if stage == "qwen" and i < 57 and rel.endswith(".png"):
                with Image.open(io.BytesIO(data)) as a, Image.open(io.BytesIO(old[f"{ROOT}/media/{original}"])) as b:
                    assert a.convert("RGB").tobytes() == b.convert("RGB").tobytes(), i
            files[f"{ROOT}/media/{rel}"] = data
    return config, obj


def docs(previous, config, obj):
    def text(path):
        return git("show", f"{previous}:{path}").decode("utf-8-sig")

    updated = config.get("updated") or obj["updated"]
    refs, delta = config.get("failure_ledger_refs", []), config.get("failure_ledger_delta", "none")
    assert isinstance(refs, list) and isinstance(delta, str)
    path = f"{ROOT}/{RUN}/index.html"
    link = f"[正前视时序对照](../{path})"
    run = f"{REPORT.name}/{RUN}"
    status = (f"# 当前研究状态\n\n{updated} · {link} · [原三摄工作台](../{ROOT}/index.html)\n\n"
              + config["status"].strip() + "\n")
    start, end = "<!-- S1_TEMPORAL_AUTO_BEGIN -->", "<!-- S1_TEMPORAL_AUTO_END -->"
    block = (f"{start}\n## scene-065 正前视分层删车与时序约束\n\n"
             f"- {link} · {config['summary'].strip()}\n"
             f"- task/run=\x60{run}\x60 · human_verdict=null · failure_ledger_refs={json.dumps(refs, ensure_ascii=False)}"
             f" · failure_ledger_delta={delta}\n{end}")
    index = text(INDEX)
    if start in index:
        assert index.count(start) == index.count(end) == 1
        index = index[:index.index(start)] + block + index[index.index(end)+len(end):]
    else:
        title, rest = index.split("\n", 1)
        index = f"{title}\n\n{block}\n{rest}"
    nav = text(NAV)
    if path not in nav:
        separator = "|---|---|"
        assert separator in nav
        nav = nav.replace(separator, f"{separator}\n| 正前视时序约束 | [同帧对照](../../{path}) |", 1)
    return {STATUS: status.encode(), INDEX: index.encode(), NAV: nav.encode()}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src") and value:
                self.links.append(value)
            if key == "id":
                self.ids.add(value)


def validate(files, tree):
    normalized = []
    for key, data in files.items():
        if key.endswith(".html"):
            page = Links()
            page.feed(data.decode("utf-8-sig"))
            for link in page.links:
                url = urlsplit(link)
                if url.scheme in ("https", "http"):
                    continue
                assert not url.scheme and not url.netloc, link
                if not url.path:
                    assert url.fragment in page.ids, (key, link)
                else:
                    dest = posixpath.normpath(posixpath.join(posixpath.dirname(key), url.path))
                    assert dest in tree or dest in files, (key, link)
        if key.endswith((".py", ".js", ".css", ".html", ".json", ".md")):
            # 旧脚本字节指纹在上游校验。Git 副本清除历史尾空格，确认 Python 语法树不变。
            clean = b"\n".join(line.rstrip() for line in data.splitlines()).rstrip() + b"\n"
            if key.endswith(".py"):
                assert ast.dump(ast.parse(data)) == ast.dump(ast.parse(clean)), key
            if clean != data:
                files[key] = clean
                normalized.append(key)
    return normalized


def publish(previous, files, old, changed, normalized):
    snapshot = D / "publication/snapshots" / f"temporal_{time.time_ns()}"
    snapshot.mkdir(parents=True, exist_ok=False)
    index = snapshot / "git.index"
    commit = previous
    if changed:
        paths = []
        for number, key in enumerate(changed):
            path = snapshot / f"{number:04}"
            path.write_bytes(files[key])
            paths.append(str(path))
        hashes = git("hash-object", "-w", "--no-filters", "--stdin-paths",
                     body=("\n".join(paths) + "\n").encode()).decode().splitlines()
        assert hashes == [blob_id(files[k]) for k in changed]
        git("read-tree", previous, index=index)
        rows = "".join(f"100644 {digest}\t{key}\n" for digest, key in zip(hashes, changed))
        git("update-index", "--index-info", body=rows.encode(), index=index)
        git("diff", "--cached", "--check", previous, index=index)
        diff = git("diff", "--cached", "--no-renames", "--name-status", previous, index=index)
        (snapshot / "staged_diff.txt").write_bytes(diff)
        entries = [line.split("\t") for line in diff.decode().splitlines()]
        assert all(op in ("A", "M") for op, _ in entries)
        assert sorted(k for _, k in entries) == changed
        print(diff.decode(), flush=True)
        tree = git("write-tree", "--missing-ok", index=index).decode().strip()
        commit = git("commit-tree", tree, "-p", previous, "-m",
                     "feat(v9): validate temporal constraints on 199 front-camera edits").decode().strip()
        outgoing = git("rev-list", "--objects", "--missing=print", commit, "--not", previous).splitlines()
        assert not any(line.startswith(b"?") for line in outgoing)
        assert head() == previous, "分支已前进，须基于新分支头重建"
        git("-c", "pack.window=0", "-c", "pack.depth=0", "push", "--no-thin", "origin",
            commit + ":" + BRANCH, timeout=600)
    assert head() == commit
    proof = verify_independent(commit, {**files, **old})
    receipt = dict(commit=commit, parent=previous if changed else None, branch=BRANCH,
                   changed_files=changed, prior_media=len(old), normalized=normalized,
                   verification=proof, snapshot=str(snapshot))
    emit(snapshot / "receipt.json", receipt)
    emit(D / "checks" / f"git_{RUN}.json", receipt)
    print(commit, proof)


def main():
    if not __debug__:
        raise RuntimeError("必须启用 Python 断言")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-base", action="store_true")
    mode.add_argument("--push", action="store_true")
    args = parser.parse_args()
    assert (DB / "config").is_file()
    assert git("remote", "get-url", "--push", "--all", "origin").decode().splitlines() == [URL]
    if args.push:
        previous = head()
        git("fetch", "--depth=1", "--filter=blob:none", "origin", BRANCH)
        assert git("rev-parse", "FETCH_HEAD").decode().strip() == previous
    else:
        previous = git("rev-parse", TRACKING).decode().strip()
    tree = tree_at(previous)
    old = baseline(tree)
    files = dependencies(tree)
    if not args.check_base:
        config, obj = study(files, old)
        files.update(docs(previous, config, obj))
        entry = ROOT + "/index.html"
        base = git("show", previous + ":" + entry)
        nav = (REPORT / "index.html").read_bytes()
        link = re.compile('　<a href="temporal_auto_20261212/index.html[^"]*">[^<]+</a>'.encode())
        assert len(link.findall(nav)) == 1 and link.sub(b'', nav).splitlines() == link.sub(b'', base).splitlines()
        # 本机保留原工作台。Git 分支未归档 A/B/C 网页时，链接到该分支的原方法说明。
        if 'deliverables/editable_abc_20261128/evaluation_ABC/index.html' not in tree:
            nav = nav.replace(b'../../editable_abc_20261128/evaluation_ABC/index.html#s1-recam199',
                              b'../../../docs/v9/FIXED_REFERENCE_108_COMPLETE.md')
            nav = nav.replace('A/B/C 工作台入口'.encode(), '固定外观参考扩散说明'.encode())
        files[entry] = nav
    normalized = validate(files, tree)
    assert not old.keys() & files.keys()
    changed = sorted(k for k, data in files.items() if blob_id(data) != tree.get(k))
    print(dict(mode="push" if args.push else "offline", parent=previous, branch=BRANCH,
               old_media=len(old), checked=len(files), changed=len(changed),
               changed_bytes=sum(len(files[k]) for k in changed), normalized=len(normalized)), flush=True)
    if args.push:
        publish(previous, files, old, changed, normalized)


if __name__ == "__main__":
    main()
