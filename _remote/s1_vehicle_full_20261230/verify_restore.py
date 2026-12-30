"""Read-only CPU check for two closed native states from trusted training runs.

verify_restore.py PARENT.pt restore_probe_complete.pt [--shared [--early-shadow]]
Use --shared only for the R-2000 to SH-2000 transition. --early-shadow is only
for the original accelerated smoke where receivers are active at step 2000.
No training imports, checkpoint writes, or CUDA calls are required.
"""
import argparse
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/"s1_h35_20261227/init/train_stage.py"
NATIVE=Path("/root/autodl-tmp/_wsjob/s1_vehicle_full_20261230/runtime/code/checkpoint.py")
STAGE_PIN="d8dd225252d373f185e2c87acb7d92bb67fc3d9e5c13c43b22741713e97b8a04"
NATIVE_PIN="930832aabeb6e3e275e2efb6e5909c214d6fa197893a14820db737e1bfb897fc"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()


def extract(path,pin,name,scope):
    source=path.read_bytes()
    require(hashlib.sha256(source).hexdigest()==pin,f"changed verifier {path}")
    fn,=[v for v in ast.parse(source).body if isinstance(v,ast.FunctionDef) and v.name==name]
    if name=="check_restore":
        # Keep the original walk. Inject the isolated, CPU-mapped load()
        # instead of importing checkpoint's scene and raster dependencies.
        target,=[v for v in fn.body if isinstance(v,ast.ImportFrom) and v.module=="checkpoint"]
        fn.body.remove(target)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
    return scope[name]


def closed(path):
    meta=json.loads(Path(str(path)+".json").read_bytes())
    require(meta["status"]=="COMPLETE_STATE_SAVED" and meta["bytes"]==path.stat().st_size
            and meta["sha256"]==sha(path),f"incomplete state {path}")
    return meta


def state_checks(state,meta,views):
    require(state["schema"]=="scratch_layers.complete.v1","unknown schema")
    require(all(state[k]==meta[k] for k in ("step","method","origin")),"sidecar mismatch")
    require(state["method"] in ("R","SH") and state["handoff"] is None and
            state["handoff_optimizer"] is None,"unexpected method")
    keys=("static dynamic environment pose_optimizer bank shadow shadow_optimizer "
          "receiver_cache road_cache rng_numpy rng_cuda rng_cpu rng_python runtime sgcm "
          "local birth_rejected unique_rows source_sha256 config_hash protocol_sha256 "
          "shadow_contract scale_index").split()
    require(set(keys)<=set(state),"incomplete state")
    for part in ("static","dynamic"):
        require({"confidence","error","birth","rejected_births"}<=set(state["local"][part])
                and {"uid","next_uid","generation"}<=set(state["unique_rows"][part]),"local state")
    s=state["sampler"]
    check={"schema_version","ids","stack","steps","python_rng","numpy_rng"}
    require(set(s)==check and s["schema_version"]==1 and
            s["steps"]==state["step"]==state["counters"]["optimizer_updates"],"wrong step")
    require(len(s["ids"])==len(set(s["ids"]))==views and s["ids"]==sorted(s["ids"]) and
            len(s["stack"])==len(set(s["stack"]))==(-s["steps"])%views and
            set(s["stack"])<=set(s["ids"]),"wrong camera stack")


def check_restore(before,after,exact=True,early_shadow=False,views=597):
    """Drop-in equivalent of train_stage.check_restore for closed states."""
    require(__debug__ and views>0,"run without -O")
    require(not early_shadow or not exact,"early shadow needs a shared transition")
    before,after=Path(before),Path(after)
    require(not before.samefile(after),"parent and probe must be independent files")
    meta={p:closed(p) for p in (before,after)}
    if not exact:
        require(meta[after]["origin"]["sha256"]==meta[before]["sha256"] and
                meta[after]["origin"].get("pretrained_C_parameters_used") is False,
                "invalid R to SH parent reference")
    import torch
    import numpy as np
    load=extract(NATIVE,NATIVE_PIN,"load",dict(torch=torch,gzip=gzip))

    def read(path):
        state=load(path)
        state_checks(state,meta[path],views)
        if early_shadow:
            require(state["counters"]["smoke"] is True,"formal run cannot ignore receiver caches")
        return state

    run=extract(TRAIN,STAGE_PIN,"check_restore",dict(load=read,np=np,sha=sha))
    report=run(before,after,exact,early_shadow)
    require(report["parent"]==meta[before]["sha256"] and report["probe"]==meta[after]["sha256"],
            "file changed during verification")
    return report


def verify(parent,probe,shared=False,early_shadow=False,views=597):
    return check_restore(parent,probe,not shared,early_shadow,views)


if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    os.nice(19-os.nice(0))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    sys.dont_write_bytecode=True
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("probe",type=Path)
    parser.add_argument("--shared",action="store_true")
    parser.add_argument("--early-shadow",action="store_true")
    parser.add_argument("--views",type=int,default=597)
    args=parser.parse_args()
    print(json.dumps(verify(**vars(args)),sort_keys=True))
