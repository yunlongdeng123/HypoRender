"""Exactly raw048..064, using the frozen static C input generator on CPU."""
import importlib.util
import json
import os
from pathlib import Path

import quick_composite as prev
from tri_observation import sha, read, require, MODEL, NATIVE, png

HERE=Path(__file__).resolve().parent
TOP=HERE/"quick_qwen_clip01"
JOB=TOP/"static"
RAW=tuple(range(48,65))
CALLS=tuple(i for i in RAW if i!=58)
FROZEN="28f2f3cb61f870b811cba5ed80625d78cd4bbbc9e578ea3d97fcb5e1efdf069a"
PREVIEW="1460b7fd72776d8c1738027d45dc532f4e909850daa5e084189a78da81077c64"
REUSE="b72c093cfcb259d037e1c6352d1f3e33d589a2ed53b9976c4c743fc28554031f"
RECEIPT="1cd6729fcf688f9462ac33975525356b4fc24f1ed8c0d421bdde215977361b97"


def audit():
    first=read(prev.TOP/"static/complete.json",prev.background.PIN)
    data=read(JOB/"complete.json")
    require(sha(prev.__file__)==PREVIEW and data["verified"] and data["checkpoint"]==MODEL
            and data["script_sha256"]==sha(HERE/"lateral_qwen_static.py")==FROZEN
            and sha(JOB/"reference.png")==data["reference_sha256"]
            and sha(JOB/"prompt.txt")==data["prompt_sha256"] and data["reference_raw"]==70
            and [r["raw"] for r in data["rows"]]==list(RAW)
            and all(first[k]==data[k] for k in first if k not in ("rows","reference")),
            "Probe changed method, camera, reference or schedule")
    for row in data["rows"]:
        i=row["raw"]
        path=JOB/f"raw{i:03d}.png"
        require(row["primary"]==row["path"]==str(path) and row["sha256"]==sha(path)
                and row["layers_sha256"]==sha(JOB/f"raw{i:03d}_layers.npz")
                and row["receipt_sha256"]==sha(prev.NATIVE_ROOT/f"raw{i:03d}/receipt.json")
                and row["a10_n"]==0,"Native input mismatch")
    a,=[r for r in first["rows"] if r["raw"]==58]
    b,=[r for r in data["rows"] if r["raw"]==58]
    require(all(a[k]==b[k] for k in ("sha256","raw_sha256","layers_sha256","native_sha256",
                                    "exposure","receipt_sha256","owner_n","a10_n")),
            "raw058 replay differs")
    _,call=prev.prediction(58,"static")
    require(call["prediction_sha256"]==REUSE and call["receipt_sha256"]==RECEIPT
            and call["primary_sha256"]==b["sha256"] and call["reference_sha256"]==data["reference_sha256"],
            "Frozen Qwen result changed")
    return dict(verified=True,raws=list(RAW),new_calls=list(CALLS),reuse=call,
                reuse_path=str(prev.TOP/"pair01/groups/C/static/raw058.png"),
                replayed_primary=b["sha256"],replayed_layers=b["layers_sha256"],
                original_sha256=prev.background.PIN,static_sha256=sha(JOB/"complete.json"),
                wrapper_sha256=sha(__file__))


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and sha(HERE/"lateral_qwen_static.py")==FROZEN,
            "CPU only, frozen static module")
    if not (JOB/"complete.json").exists():
        spec=importlib.util.spec_from_file_location("clip_static_generator",HERE/"lateral_qwen_static.py")
        engine=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        engine.JOB,engine.RAWS=JOB,RAW
        engine.prepare()
    evidence=audit()
    dest=JOB/"replay.json"
    if not dest.exists():
        with dest.open("x") as f:
            json.dump(evidence,f,allow_nan=False,indent=1)
    require(read(dest)==evidence,"Stale replay")
    print(evidence["static_sha256"],sha(dest),flush=True)


if __name__=="__main__":
    main()
