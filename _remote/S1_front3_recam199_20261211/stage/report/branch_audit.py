"""Inspect the named target without merging the prior research branch."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from common import BRANCH, D, REPORT, emit, sha256, write

DB = D / "publication/repo.git"
OLD = "5d2b3c923ddc1be50a1cdd36a61328682af6f9ee"
OLD_BRANCH = "refs/heads/research/s1-front3-vehicle-box-only-20261210"
ABC_PATH = "deliverables/editable_abc_20261128/evaluation_ABC/index.html"


def git(*args, body=None, index=None, timeout=180):
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}
    if index:
        env["GIT_INDEX_FILE"] = str(index)
    result = subprocess.run(["git", "-c", "http.version=HTTP/1.1", "--git-dir", str(DB), *args],
                            input=body, capture_output=True, env=env, timeout=timeout)
    if result.returncode:
        detail = (result.stderr or result.stdout).decode(errors="replace")[-1400:]
        raise RuntimeError(f"git {args[0]} exited {result.returncode}: {detail}")
    return result.stdout


def setup():
    if not (DB / "config").is_file():
        DB.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--bare", str(DB)], check=True, capture_output=True)
        git("remote", "add", "origin", "https://github.com/yunlongdeng123/Motion-Proj.git")
        git("config", "http.proxy", "http://127.0.0.1:10808")
        git("config", "user.name", "loong")
        git("config", "user.email", "13662870885@163.com")
        git("config", "core.autocrlf", "false")
        git("config", "remote.origin.promisor", "true")
        git("config", "remote.origin.partialclonefilter", "blob:none")


def audit():
    setup()
    refs = git("ls-remote", "--heads", "origin", BRANCH, OLD_BRANCH).decode().splitlines()
    tips = {row.split()[1]: row.split()[0] for row in refs}
    assert BRANCH in tips and OLD_BRANCH in tips
    assert tips[OLD_BRANCH] == OLD, "Prior branch changed: inspect before referring to its historical receipt"
    git("fetch", "--depth=1", "--filter=blob:none", "origin", BRANCH)
    target = git("rev-parse", "FETCH_HEAD").decode().strip()
    assert target == tips[BRANCH], "Target advanced during audit; rerun"
    git("update-ref", "refs/audit/target", target)
    # Fetch only the requested historical commit's tree, with no media blobs.
    git("fetch", "--depth=1", "--filter=blob:none", "origin", OLD_BRANCH)
    git("update-ref", "refs/audit/prior-research", OLD)
    paths = git("diff-tree", "--no-commit-id", "--no-renames", "--name-status", "-r", target, OLD).decode().splitlines()
    # 'git show' may request this one UTF-8 file from the promisor remote.
    abc_exists = bool(git("ls-tree", "--name-only", target, ABC_PATH).strip())
    baseline = git("show", f"{target}:{ABC_PATH}") if abc_exists else b""
    if abc_exists:
        write(D / "publication/target_abc_index.html", baseline)
    agents = git("ls-tree", "--name-only", target, "AGENTS.md").decode().strip()
    if agents:
        write(D / "publication/target_AGENTS.md", git("show", f"{target}:AGENTS.md"))
    result = dict(branch=BRANCH, target_tip=target, prior_research_branch=OLD_BRANCH, prior_research_tip=OLD,
                  target_abc_exists=abc_exists,
                  target_abc_blob_sha=git("rev-parse", f"{target}:{ABC_PATH}").decode().strip() if abc_exists else None,
                  target_abc_sha256=sha256(baseline) if abc_exists else None, tree_difference_count=len(paths),
                  adoption="build new report and minimal ABC loader on latest target; no merge and no forced update",
                  changed_path_sample=paths[:20])
    emit(REPORT / "checks/branch_audit.json", result)
    print(result, flush=True)
    if agents:
        print((D / "publication/target_AGENTS.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    audit()
