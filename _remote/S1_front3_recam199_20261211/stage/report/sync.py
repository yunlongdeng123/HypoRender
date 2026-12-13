"""Read allowlisted preview manifests over SSH, stream only necessary media to D."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import time

from PIL import Image

from common import D, HERE, REMOTE, REPORT, checked_media_path, emit, read, sha256, write
from render import render
from verify_delivery import verify_delivery

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "wm-vgpu-1011"]
SOURCES = (("recam_index", "recam/release/index.json", "recam/release"),
           ("qwen_index", "qwen/delivery_manifest.json", ""))
EVIDENCE = {
    "media_runtime": "recam/checks/bundled_ffmpeg_v2.json",
    "recam_smoke": "recam/checks/smoke_passed.json",
    "qwen_35k_inputs": "qwen/input_audit_35k.json",
    "qwen_35k_inputs_final": "qwen/input_audit_35k_final.json",
    "qwen_handoff": "qwen/yield_receipt.json",
    "qwen_complete": "qwen/all_complete.json",
    "edit_gpu_entry": "recam/checks/edit_gpu_entry_passed.json",
}
ALLOWED_STAGES = {"native_recam_crop", "actual", "recam", "delete_native", "delete_qwen", "delete_recam",
                  "delete_qwen_background", "delete_qwen_foreground"}
SELECTED_RAW = {0, 1, 39, 54, 56, 57, 98, 99, 119, 198}


def remote_python(source: str, *, timeout=60):
    encoded = base64.b64encode(source.encode()).decode()
    command = f"python3 -c \"import base64;exec(base64.b64decode('{encoded}'))\""
    return subprocess.run([*SSH, command], capture_output=True, timeout=timeout)


def inspect_remote():
    source = '''import json,pathlib,subprocess,socket
result={'hostname':socket.gethostname(),'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
result['gpu_query']=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
result['gpu_processes']=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
print(json.dumps(result))'''
    result = remote_python(source)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1000:])
    emit(D / "checks/sync_initial_ssh_observation.json", json.loads(result.stdout))


def read_remote_manifest(relative):
    assert ".." not in PurePosixPath(relative).parts
    source = f'''from pathlib import Path
import sys
p=Path({(REMOTE + '/' + relative)!r})
if not p.is_file():sys.exit(3)
if p.stat().st_size>8_000_000:raise ValueError('Manifest exceeds 8 MB limit')
sys.stdout.buffer.write(p.read_bytes())'''
    result = remote_python(source)
    if result.returncode == 3:
        return None
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1000:])
    return json.loads(result.stdout)


def observation():
    source = "ROOT=" + repr(REMOTE) + "\nEVIDENCE=" + repr(EVIDENCE) + "\n" + '''
from pathlib import Path
import hashlib,json
root=Path(ROOT)
state=json.loads((root/'state.json').read_bytes())
for target,file in [('qwen_progress','qwen/state.json'),('recam_smoke_progress','recam/smoke_state.json'),
                    ('recam_release','recam/release/publisher_status.json')]:
    path=root/file
    if path.is_file():state[target]=json.loads(path.read_bytes())
if state['active'] and state['active'].startswith('recam_'):
    job=state['active']
    cameras={'recam_keep_front':'CAM_FRONT','recam_keep_left':'CAM_FRONT_LEFT','recam_keep_right':'CAM_FRONT_RIGHT',
             'recam_edit_front':'CAM_FRONT'}
    if job in cameras:
        route='delete_a9_qwen' if job=='recam_edit_front' else 'keep'
        camera=cameras[job]
        cursor=root/f'recam/{route}_{camera}_state.json'
        if cursor.is_file():
            value=json.loads(cursor.read_bytes());state['active_camera_window']=value
            candidates=list((root/'recam/runs'/route/camera).glob('*/progress.json'))
            if candidates:
                path=max(candidates,key=lambda p:p.stat().st_mtime)
                state['active_camera_window_progress']=json.loads(path.read_bytes())
proofs={}
for key,rel in EVIDENCE.items():
    path=root/rel
    if path.is_file():
        blob=path.read_bytes()
        proofs[key]=hashlib.sha256(blob).hexdigest()
        if key.startswith('qwen_35k_inputs'):
            proof=json.loads(blob)
            state['qwen_35k_audit']={k:v for k,v in proof.items() if k!='rows'}
print(json.dumps([state,proofs],ensure_ascii=True))
'''
    result = remote_python(source)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1400:])
    return json.loads(result.stdout)


def verify_evidence(proofs):
    for key, expected in proofs.items():
        target = REPORT / f"checks/{key}.json"
        if target.is_file() and sha256(target.read_bytes()) == expected:
            continue
        path = REMOTE + "/" + EVIDENCE[key]
        reply = remote_python(f"from pathlib import Path\nimport sys\np=Path({path!r})\nassert p.stat().st_size<4_000_000\nsys.stdout.buffer.write(p.read_bytes())")
        if reply.returncode or sha256(reply.stdout) != expected:
            raise ValueError(f"Remote evidence changed or failed in transit: {key}")
        json.loads(reply.stdout)
        write(target, reply.stdout)


def select_rows(manifest):
    rows = []
    for row in manifest.get("rows", []):
        stage = row.get("stage")
        if stage not in ALLOWED_STAGES:
            continue
        if stage in {"actual", "delete_qwen_background", "delete_qwen_foreground"} and row["raw"] not in SELECTED_RAW:
            continue
        checked_media_path(row["file"])
        if not isinstance(row.get("raw"), int) or not 0 <= row["raw"] < 199:
            raise ValueError("Invalid raw index")
        if row.get("camera") not in {"front_left", "front", "front_right"}:
            raise ValueError("Invalid camera")
        rows.append(row)
    return rows


def retrieve(rows, prefix):
    wanted = []
    for row in rows:
        target = checked_media_path(row["file"])
        if target.is_file() and sha256(target.read_bytes()) == row["sha256"]:
            continue
        source = row.get("remote_file") or str(PurePosixPath(prefix) / row["file"])
        path = PurePosixPath(source)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in {".webp", ".png", ".jpg", ".jpeg", ".mp4"}:
            raise ValueError(f"Invalid remote allowlist member: {source}")
        wanted.append(dict(file=row["file"], remote_file=source, sha256=row["sha256"], bytes=row.get("bytes")))
    if not wanted:
        return 0
    # The tar is a transport stream of individually declared light media files.
    # No source directory, model, training state, tensor, or tar file is copied.
    source = '''import hashlib,io,json,pathlib,sys,tarfile
root=pathlib.Path(ROOT).resolve()
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for item in ITEMS:
  path=(root/item['remote_file']).resolve()
  if root not in path.parents:raise ValueError('Remote file escaped run root')
  size=path.stat().st_size
  maximum=32_000_000 if path.suffix.lower()=='.mp4' else 2_000_000
  if size>maximum:raise ValueError('Media exceeds individual size limit')
  blob=path.read_bytes()
  if hashlib.sha256(blob).hexdigest()!=item['sha256']:raise ValueError('Remote media changed after manifest')
  info=tarfile.TarInfo(item['file']);info.size=len(blob)
  archive.addfile(info,io.BytesIO(blob))
'''
    source = "ROOT=" + repr(REMOTE) + "\nITEMS=" + repr(wanted) + "\n" + source
    encoded = base64.b64encode(source.encode()).decode()
    command = f"python3 -c \"import base64;exec(base64.b64decode('{encoded}'))\""
    # Keep command below Windows' command-line limit, even for 597 frames.
    if len(command) > 24000:
        middle = len(rows) // 2
        return retrieve(rows[:middle], prefix) + retrieve(rows[middle:], prefix)
    expected = {row["file"]: row for row in wanted}
    seen = set()
    with subprocess.Popen([*SSH, command], stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                for item in archive:
                    if not item.isfile() or item.name not in expected or item.name in seen:
                        raise ValueError("Unexpected archive member")
                    if item.size > (32_000_000 if item.name.endswith(".mp4") else 2_000_000):
                        raise ValueError("Oversized archive member")
                    blob = archive.extractfile(item).read()
                    row = expected[item.name]
                    if sha256(blob) != row["sha256"]:
                        raise ValueError(f"Media SHA mismatch: {item.name}")
                    if not item.name.endswith(".mp4"):
                        with Image.open(io.BytesIO(blob)) as image:
                            image.load()
                    write(checked_media_path(item.name), blob)
                    seen.add(item.name)
            error = process.stderr.read()
            if process.wait(timeout=60):
                raise RuntimeError(error.decode(errors="replace")[-1000:])
            if seen != set(expected):
                raise ValueError("Missing allowlisted media in transport stream")
        except BaseException:
            process.kill()
            raise
    return len(seen)


def synchronize():
    total = 0
    observations = {}
    state, proofs = observation()
    assert state["selected_step"] == 35000 and state["power_policy"] == "KEEP_ON"
    verify_evidence(proofs)
    for name, remote_path, prefix in SOURCES:
        manifest = read_remote_manifest(remote_path)
        if manifest is None:
            observations[name] = "manifest_pending"
            continue
        rows = select_rows(manifest)
        artifacts = [row for row in manifest.get("artifacts", [])
                     if row.get("kind") == "video" and row.get("frames") == 199]
        total += retrieve([*rows, *artifacts], prefix)
        retained = {**manifest, "rows": rows, "artifacts": artifacts}
        emit(D / f"manifests/{name}.json", retained)
        observations[name] = dict(accepted_images=len(rows), accepted_videos=len(artifacts),
                                  remote_manifest=remote_path,
                                  manifest_sha256=sha256(json.dumps(manifest, sort_keys=True).encode()))
    render(state)
    counts = read(REPORT / "manifest.json")["counts"]
    emit(D / "checks/sync_status.json", dict(observed_at_sgt=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
          downloaded_this_pass=total, sources=observations, verified_counts=counts, destination=str(D),
          transferred_weights=0, transferred_raw_tensors=0, power_actions=0))
    return total, counts, state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--publish-complete", action="store_true")
    args = parser.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    if args.watch:
        import msvcrt

        lock = (D / "delivery_sync.lock").open("a+b")
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    emit(D / "sync_process.json", dict(pid=os.getpid(), started_sgt=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
          mode="watch" if args.watch else "once", media_destination=str(D)))
    inspect_remote()
    while True:
        try:
            downloaded, counts, state = synchronize()
            print(time.strftime("%H:%M:%S"), "verified", counts, "downloaded", downloaded, flush=True)
            complete = (state["phase"] == "gpu_routes_complete" and counts.get("recam") == 597
                        and all(counts.get(key) == 199 for key in ("delete_native", "delete_qwen", "delete_recam")))
            if complete and args.publish_complete:
                verify_delivery()
                subprocess.run(["python", str(HERE / "browser.py")], check=True)
                subprocess.run(["python", str(HERE / "publish.py"), "--label", "complete"], check=True)
                emit(D / "checks/automatic_delivery_complete.json", dict(completed_sgt=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      counts=counts, browser_verified=True, branch_published=True, power_actions=0))
                return
        except Exception as error:
            print(time.strftime("%H:%M:%S"), type(error).__name__, str(error), flush=True)
            emit(D / "checks/sync_error.json", dict(error=type(error).__name__, detail=str(error),
                  at_sgt=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            if not args.watch:
                raise
        if not args.watch:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
