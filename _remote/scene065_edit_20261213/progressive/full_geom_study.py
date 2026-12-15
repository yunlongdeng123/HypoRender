"""Preflight and inspect static geometry transfers without changing sealed runs."""
import os
import sys
import time
from pathlib import Path

from full_geom_soft import render
from tri_run import HERE, MODEL, CAM, require, sha, read, immutable


def scan(case,stage):
    root=HERE/("full_"+case+"_01")
    record=root/"turbo"/(stage+".json")
    doc=read(record)
    require(doc["verified"] and doc["steps"]==8 and doc["checkpoint"]==MODEL and doc["case"]==case and
            doc["stage"]==stage and set(doc["cameras"])==set(CAM),"Turbo stage")
    summary={}
    for cam in CAM:
        stamp=doc["cameras"][cam]
        require(sha(stamp["path"])==stamp["sha256"],"Camera source")
        folder=root/"geometry02"/stage/cam
        proof=folder/"metrics.json"
        if not proof.exists():
            render(root,case,cam,stage,folder)
        report=read(proof)
        require(report["verified"] and report["case"]==case and report["camera"]==cam and
                report["source"]==stamp["sha256"] and report["code"]==sha(HERE/"full_geom_soft.py")
                and len(report["rows"])==(17 if stage=="clip" else 75),"Different geometry run")
        original={r["raw"]:r for r in read(stamp["path"])["rows"]}
        for k,t in report["rows"].items():
            require(sha(t["path"])==t["sha256"] and (t["reject"] or
                    t["rgb_sha256"]==original[int(k)]["source"]["rgb_sha256"]),"Untouched content changed")
        summary[cam]=dict(metrics_sha256=sha(proof),rejected=report["rejected"],after=report["after"],
            metrics=report["summary"],no_anchor=[int(k) for k,t in report["rows"].items()
            if t["reject"] and not t.get("anchors")])
    result=dict(verified=True,source_sha256=sha(record),driver=sha(__file__),case=case,stage=stage,
        checkpoint=MODEL,cameras=summary,recam=False,production=False,visual_acceptance=None,
        report="Identical source outside marked frames. Rejected frames use the native condition and "
               "only supported motion-compensated corrections from accepted neighbours. Offline only.")
    out=root/"geometry02"/stage/"summary.json"
    immutable(out,result)
    print(case,stage,sha(out),{k:r["rejected"] for k,r in summary.items()},flush=True)


def watch(job):
    queue=HERE/"logs"/job
    pending=[(k,s) for k in ("right10","right025") for s in ("clip","full")]
    while pending:
        state=read(queue/"status.json")
        for case,stage in pending.copy():
            if (HERE/("full_"+case+"_01")/"turbo"/(stage+".json")).exists():
                scan(case,stage)
                pending.remove((case,stage))
        if not pending:break
        require(state["status"] not in ("incomplete","review_only","finished") and
                (Path("/proc")/str(state["controller"])).is_dir(), "Producer stopped")
        time.sleep(45)


if __name__=="__main__":
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    op,name=sys.argv[1:]
    if op=="watch" and name.isidentifier():watch(name)
    else:
        require(op in ("right10","right025") and name in ("full","clip"),"Unknown case")
        scan(op,name)
