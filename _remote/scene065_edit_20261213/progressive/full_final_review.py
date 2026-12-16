"""Compare first pass and final three-view release against the same calibrated 35K target."""
from pathlib import Path
import os
import sys

from full_quarter_guard import private
from tri_run import HERE, MODEL, read, require, sha, immutable


def measure(case, version):
    probe=private("full_geometry_probe")
    probe.CASE=case
    parent=probe.ROOT=HERE/("full_"+case+"_01")
    root=HERE/("full_guard01" if case=="right10" else "full_guard025_01")
    tri=root/"tri"/version
    original=parent/"outputs"/case/"front_right.json"
    stream=parent/"tri/front_right/stream.json"
    report=read(tri/"readback.json")
    audit=read(tri/"audit.json")
    reference=read(parent/"tri/audit.json")
    require(sha(tri/"audit.json")==report["audit_sha256"] and report["verified"]
            and report["frames"]==199 and report["offline_only"]
            and audit["checkpoint"]==MODEL and audit["version"]==version
            and reference["states_sha256"]==audit["states_sha256"]
            and reference["timestamp_us"]==audit["timestamp_us"] and audit["case"]==case
            and sha(stream)==reference["streams"]["front_right"]
            and sha(original)==read(stream)["joined_sha256"],"Input binding")
    final=tri/"front_right/frames.json"
    require(audit["aligned"]["front_right"]==sha(final),"Wrong playback")
    results={}
    for name,path in (("original",original),("final",final)):
        rows=read(path)["rows"]
        require([i["raw"] for i in rows]==list(range(199)), "Frame order")
        dest=root/"inspection"/version/name
        dest.mkdir(exist_ok=True,parents=True)
        for i in probe.RAWS:
            src=Path(rows[i]["path"])
            link=dest/("raw%03d.png"%i)
            require(sha(src)==rows[i]["sha256"],"Bad frame")
            if not link.exists():
                os.link(src,link)
            require(os.path.samefile(src,link),"Unexpected candidate")
        data=probe.evaluate(dest)
        seq=data["streams"]["candidate"]
        motion={}
        for k in ("wall_y","roof_top_y","pole_x"):
            values=[(r["excess_step_px"][k],i) for i,r in seq.items() if "excess_step_px" in r
                    and r["excess_step_px"][k] is not None]
            motion[k]=dict(valid=len(values),peak_abs_px=max((abs(x) for x,_ in values),default=None),
                           signed_px={str(i):x for x,i in values})
        results[name]=dict(manifest=sha(path),motion=motion,reference_locked=[i for i,r in seq.items() if r["fixed_geometry"]],
                registered=sum(r["target"]["reliable"] for r in seq.values()),source=data["source_hashes"],
                landmarks={str(i):probe.anchors(r["landmarks"]) for i,r in seq.items()})
    require(results["original"]["source"]==results["final"]["source"],"Different reference")
    out=root/"inspection"/(version+".json")
    immutable(out,dict(case=case,checkpoint=MODEL,verified=True,raws=probe.RAWS,results=results,
             final_readback=sha(tri/"readback.json"),audit_sha256=sha(tri/"audit.json"),
             probe=sha(probe.__file__),review=sha(__file__),visual_acceptance=None))
    for k,r in results.items():
        print(k,r["reference_locked"],r["registered"],{j:[v["valid"],v["peak_abs_px"]]
              for j,v in r["motion"].items()})


if __name__=="__main__":
    case,version=sys.argv[1:]
    require(case in ("right10","right025") and version in ("joint01","join01")
            and os.environ.get("CUDA_VISIBLE_DEVICES")=="","Arguments")
    measure(case,version)
